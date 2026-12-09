"""Reproducible offline MATH sampling and Pass@K baseline with resumable per-question outputs."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import time

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from binning import bin_label, pass_at_k, zero_upper_bound
from verify import GRADER_VERSION, grade, parse_final_answer

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def select_cohort(split, count, seed):
    """Balanced across five difficulty levels; subject composition is recorded, not claimed balanced."""
    by_level = defaultdict(list)
    for path in sorted((ROOT/'datasets/MATH').glob(f'*/{split}-*.parquet')):
        subject = path.parent.name
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            level = row.get('level')
            if level not in [f'Level {j}' for j in range(1, 6)]: continue
            by_level[level].append({'question_id': f'{subject}/{split}/{i}', 'subject': subject,
                                    'level': level, 'problem': row['problem'], 'solution': row['solution'],
                                    'problem_sha256': hashlib.sha256(row['problem'].encode()).hexdigest()})
    rng = random.Random(seed); cohort = []
    for i, level in enumerate(f'Level {j}' for j in range(1, 6)):
        group = by_level[level]; rng.shuffle(group); size = count//5 + int(i < count%5)
        if size > len(group): raise ValueError(f'insufficient {level} questions')
        cohort.extend(group[:size])
    rng.shuffle(cohort)
    return cohort


def make_summary(out, metadata, cohort, rows):
    n = metadata['config']['samples_per_question']
    ks = [k for k in [1,2,4,8,16,32,64,128,256] if k <= n]
    if n not in ks: ks.append(n)
    eligible = [r for r in rows if r['reference_status']=='ok' and len(r['samples'])==n]
    valid = [r for r in eligible if r['unresolved_count']==0]
    bins = Counter(bin_label(r['correct_count'],n) for r in valid)
    table = []
    for k in ks:
        estimates = [pass_at_k(n,r['correct_count'],k) for r in valid]
        low = [pass_at_k(n,r['correct_count'],k) for r in eligible]
        high = [pass_at_k(n,r['correct_count']+r['unresolved_count'],k) for r in eligible]
        table.append({'k':k,'pass_at_k':sum(estimates)/len(estimates) if estimates else None,
                      'questions_fully_graded':len(valid),
                      'unresolved_as_wrong':sum(low)/len(low) if low else None,
                      'unresolved_as_correct':sum(high)/len(high) if high else None})
    all_samples = [s for r in rows for s in r['samples']]
    zero_ids = {r['question_id'] for r in valid if r['correct_count']==0}
    zero = [q for q in cohort if q['question_id'] in zero_ids]
    stats = {'purpose':metadata['config']['purpose'], 'sample_count_per_question':n,
             'selected_questions':len(cohort),'completed_questions':len(rows),'fully_graded_questions':len(valid),
             'ungradable_reference_questions':sum(r['reference_status']!='ok' for r in rows),
             'questions_with_unresolved_samples':len(eligible)-len(valid),
             'generated_samples':len(all_samples),'correct_samples':sum(s['correct'] is True for s in all_samples),
             'grade_status_counts':dict(Counter(s['grade_status'] for s in all_samples)),
             'length_cutoffs':sum(s['finish_reason']=='length' for s in all_samples),
             'completion_tokens':sum(s['completion_tokens'] for s in all_samples),
             'question_levels':dict(Counter(q['level'] for q in cohort)),
             'question_subjects':dict(Counter(q['subject'] for q in cohort)),
             'bins':{bin_label(lo,n): bins.get(bin_label(lo,n),0) for lo in [0,1,5,17,65,129] if lo<=n},
             'pass_at_k':table,'zero_hit_questions':len(zero),'zero_hit_95pct_upper_p':zero_upper_bound(n),
             'zero_hit_interpretation':f'Observed 0 correct in {n} draws; not proof of inability.'}
    save(out/'summary.json',stats); save(out/'zero_candidates.json',zero)
    cols = ['question_id','subject','level','reference_status','correct_count','unresolved_count','samples','bin','length_cutoffs']
    with (out/'per_question.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in rows:
            info={k:r[k] for k in cols if k in r and k!='samples'}
            info['samples']=len(r['samples']);info['bin']=bin_label(r['correct_count'],n) if r in valid else 'unresolved'
            info['length_cutoffs']=sum(s['finish_reason']=='length' for s in r['samples']);w.writerow(info)
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/passk_pilot.json')
    parser.add_argument('--questions-file',type=Path,help='Use a saved cohort.json or zero_candidates.json; no reselection')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--samples',type=int)
    parser.add_argument('--sampling-seed',type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.samples is not None: cfg['samples_per_question']=args.samples
    if args.sampling_seed is not None: cfg['sampling_seed']=args.sampling_seed
    if args.output_dir: cfg['output_dir']=str(args.output_dir)
    n=cfg['samples_per_question']; batch=cfg['generation_batch_size']
    if not 1<=n<=256 or batch<1 or cfg['max_new_tokens']<1 or cfg['questions']<1: parser.error('invalid configuration')
    out=Path(cfg['output_dir']);out=out if out.is_absolute() else ROOT/out
    model_path=ROOT/cfg['model_path']
    cohort=json.loads(args.questions_file.read_text()) if args.questions_file else select_cohort(cfg['dataset_split'],cfg['questions'],cfg['selection_seed'])
    assert len({q['question_id'] for q in cohort})==len(cohort),'duplicate questions'
    if not cohort:
        print('No questions to sample');return
    cfg['questions']=len(cohort)
    cfg['cohort_source']=str(args.questions_file) if args.questions_file else 'level-stratified MATH '+cfg['dataset_split']
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable; choose one idle GPU')
    assets=json.loads((ROOT/'configs/assets_manifest.json').read_text())
    model_revision=next((x['revision'] for x in assets if (ROOT/x['destination']).resolve()==model_path.resolve()),None)
    data_revision=next(x['revision'] for x in assets if x['repo']=='EleutherAI/hendrycks_math')
    metadata={'config':cfg,'cohort_sha256':digest(cohort),'model_revision':model_revision,'dataset_revision':data_revision,
              'grader_version':GRADER_VERSION,'model_dtype':'bfloat16','gpu':torch.cuda.get_device_name(0),
              'versions':{p:version(p) for p in ('torch','transformers','math-verify','pyarrow')},
              'library_generation':'transformers generate, sampling only; no model update'}
    out.mkdir(parents=True,exist_ok=True)
    if (out/'run_config.json').exists():
        if not args.resume: raise FileExistsError(f'{out} already has a run; use --resume or a new directory')
        old=json.loads((out/'run_config.json').read_text());assert old==metadata,'resume config or version mismatch'
        assert json.loads((out/'cohort.json').read_text())==cohort,'resume cohort mismatch'
    else:
        save(out/'run_config.json',metadata);save(out/'cohort.json',cohort)
    rows=[]; pending=[]
    for q in cohort:
        file=out/'questions'/f"{q['question_id'].replace('/','_')}.json"
        if file.exists(): rows.append(json.loads(file.read_text()))
        else: pending.append((q,file))
    if not pending:
        make_summary(out,metadata,cohort,rows); print('All existing results summarized'); return
    start=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id=tokenizer.eos_token_id
    eos=model.generation_config.eos_token_id
    eos_ids={eos} if isinstance(eos,int) else set(eos or [tokenizer.eos_token_id])
    print(f'Running {len(pending)} of {len(cohort)} questions, {n} samples each, max {cfg["max_new_tokens"]} tokens',flush=True)
    for q,file in pending:
        q_start=time.perf_counter();gold=parse_final_answer(q['solution']);samples=[]
        prompt=cfg['prompt_template'].format(problem=q['problem']);enc=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to(model.device)
        prompt_ids=enc.input_ids[0].tolist()
        if gold.status=='ok':
            for offset in range(0,n,batch):
                this_batch=min(n-offset,batch)
                seed=int(hashlib.sha256(f'{cfg["sampling_seed"]}:{q["question_id"]}:{offset}'.encode()).hexdigest()[:15],16)
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                with torch.inference_mode():
                    generated=model.generate(**enc,do_sample=True,num_beams=1,temperature=cfg['temperature'],top_p=cfg['top_p'],top_k=cfg['top_k'],
                                              max_new_tokens=cfg['max_new_tokens'],num_return_sequences=this_batch,pad_token_id=tokenizer.pad_token_id,use_cache=True)
                for j,sequence in enumerate(generated.tolist()):
                    completion_ids=sequence[len(prompt_ids):];finish='length'
                    for pos,tid in enumerate(completion_ids):
                        if tid in eos_ids:
                            completion_ids=completion_ids[:pos+1];finish='eos';break
                    completion=tokenizer.decode(completion_ids,skip_special_tokens=True)
                    samples.append({'sample_index':offset+j,'generation_seed':seed,'batch_index':j,'text':completion,
                                    'completion_token_ids':completion_ids,'completion_tokens':len(completion_ids),'finish_reason':finish,
                                    **grade(gold,completion)})
        row={'question_id':q['question_id'],'subject':q['subject'],'level':q['level'],'prompt':prompt,'prompt_token_ids':prompt_ids,
             'reference_latex':gold.latex,'reference_status':gold.status,'reference_box_count':gold.box_count,
             'correct_count':sum(s['correct'] is True for s in samples),'unresolved_count':sum(s['correct'] is None for s in samples),
             'elapsed_seconds':time.perf_counter()-q_start,'samples':samples}
        save(file,row);rows.append(row)
        print(f'[{len(rows)}/{len(cohort)}] {q["question_id"]} {q["level"]}: {row["correct_count"]}/{n}, unresolved={row["unresolved_count"]}, cutoff={sum(s["finish_reason"]=="length" for s in samples)}, {row["elapsed_seconds"]:.1f}s',flush=True)
        make_summary(out,metadata,cohort,rows)
    stats=make_summary(out,metadata,cohort,rows);stats['session_elapsed_seconds']=time.perf_counter()-start;save(out/'summary.json',stats)
    print('Complete:',out,flush=True);print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
