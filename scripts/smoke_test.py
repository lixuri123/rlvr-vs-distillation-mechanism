"""Offline setup check: local model, public datasets, sampling, verification and conditional PPL.

This is an infrastructure smoke test, not a formal Pass@256 evaluation or training run.
"""
import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import time

import pyarrow.parquet as pq
import torch
from math_verify import LatexExtractionConfig, parse, verify
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOTrainer, SFTTrainer  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def parse_boxed(text):
    # Require explicit final-answer formatting for this smoke test.
    if r'\boxed{' not in text:
        return []
    return parse(text, extraction_config=[LatexExtractionConfig()], extraction_mode='first_match')


def verified_answer(gold, prediction):
    expected = parse_boxed(gold)
    actual = parse_boxed(prediction)
    return bool(expected and actual and verify(expected, actual))


def count_splits(root):
    counts = defaultdict(int)
    for path in sorted(root.rglob('*.parquet')):
        split = path.name.split('-')[0]
        counts[split] += pq.ParquetFile(path).metadata.num_rows
    return dict(counts)


def conditional_nll(model, prompt_ids, completion_ids):
    """Teacher-forced mean NLL of completion only, including emitted EOS if any."""
    if not completion_ids:
        return None, None
    ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt_ids)-1:-1].float()
        labels = ids[0, len(prompt_ids):]
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction='mean').item()
    return loss, math.exp(loss) if loss < 700 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', type=int, default=2)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/setup_smoke.json')
    args = parser.parse_args()
    if min(args.questions, args.samples, args.max_new_tokens) < 1:
        parser.error('positive question, sample and token counts required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; select an idle GPU before this test')
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    assert (torch.ones((16, 16), device='cuda', dtype=torch.bfloat16) @ torch.ones((16, 16), device='cuda', dtype=torch.bfloat16))[0, 0].item() == 16
    print('GPU:', torch.cuda.get_device_name(0), 'CUDA:', torch.version.cuda, flush=True)
    print('Imports: SFTTrainer / GRPOTrainer / Math-Verify OK', flush=True)
    assert verified_answer(r'\boxed{\frac{1}{2}}', r'\boxed{0.5}')
    assert not verified_answer(r'\boxed{1}', r'\boxed{2}')
    assert not verified_answer(r'\boxed{1}', 'unformatted 1')
    counts = {'MATH': count_splits(ROOT / 'datasets/MATH'), 'GSM8K': count_splits(ROOT / 'datasets/GSM8K')}
    assert counts['MATH'] == {'train': 7500, 'test': 5000}, counts
    assert counts['GSM8K'] == {'train': 7473, 'test': 1319}, counts
    print('Dataset counts:', counts, flush=True)

    model_dir = ROOT / 'models/Qwen2.5-Math-1.5B'
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                 dtype=torch.bfloat16).to('cuda').eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    # Use held-out, easy MATH examples for environment validation only.
    pool = pq.read_table(ROOT / 'datasets/MATH/prealgebra/test-00000-of-00001.parquet').to_pylist()
    candidates = [(i, row) for i, row in enumerate(pool) if row.get('level') == 'Level 1' and parse_boxed(row['solution'])]
    random.Random(args.seed).shuffle(candidates)
    if len(candidates) < args.questions:
        raise ValueError(f'only {len(candidates)} suitable smoke-test questions')
    results = []
    for index, row in candidates[:args.questions]:
        prompt = f"Problem: {row['problem']}\nSolution: Solve the problem and put the final answer in \\boxed{{}}.\n"
        encoded = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
        prompt_ids = encoded.input_ids[0].tolist()
        with torch.inference_mode():
            generated = model.generate(**encoded, do_sample=True, temperature=0.9, top_p=1.0, top_k=50,
                                       max_new_tokens=args.max_new_tokens, num_return_sequences=args.samples,
                                       pad_token_id=tokenizer.pad_token_id)
        samples = []
        for sequence in generated.tolist():
            completion_ids = sequence[len(prompt_ids):]
            # Drop padding after the first emitted EOS but retain that EOS for PPL.
            for j, tid in enumerate(completion_ids):
                if tid in eos_ids:
                    completion_ids = completion_ids[:j+1]
                    break
            completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
            is_correct = verified_answer(row['solution'], completion)
            nll, ppl = conditional_nll(model, prompt_ids, completion_ids)
            samples.append({'text': completion, 'completion_tokens': len(completion_ids),
                            'correct': is_correct, 'mean_nll': nll, 'perplexity': ppl,
                            'terminated_eos': bool(completion_ids and completion_ids[-1] in eos_ids)})
        correct = sum(s['correct'] for s in samples)
        print(f'MATH/prealgebra/test row {index}: {correct}/{args.samples} correct, PPL calculated', flush=True)
        results.append({'question_id': f'prealgebra/test/{index}', 'question': row['problem'],
                        'reference_solution': row['solution'], 'correct_count': correct, 'samples': samples})
    payload = {'purpose': 'environment smoke test, not a formal capability benchmark',
               'model': str(model_dir), 'gpu': torch.cuda.get_device_name(0),
               'versions': {p: version(p) for p in ('torch', 'transformers', 'trl', 'accelerate', 'datasets', 'math-verify')},
               'dataset_counts': counts, 'seed': args.seed,
               'sampling': {'temperature': 0.9, 'top_p': 1.0, 'top_k': 50,
                            'samples_per_question': args.samples, 'max_new_tokens': args.max_new_tokens},
               'elapsed_seconds': time.perf_counter()-start, 'questions': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print('Smoke test passed. Results:', args.output, flush=True)


if __name__ == '__main__':
    main()
