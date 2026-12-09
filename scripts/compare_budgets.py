"""Compare independent pilot draws with matched-seed short/long token budgets."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_run(path):
    return {r['question_id']: r for p in sorted((path/'questions').glob('*.json'))
            if (r := json.loads(p.read_text()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', type=Path, default=ROOT/'results/passk_pilot_20x8_seed42')
    p.add_argument('--short', type=Path, default=ROOT/'results/passk_zero_repeat_512')
    p.add_argument('--long', type=Path, default=ROOT/'results/passk_zero_repeat_2048')
    p.add_argument('--output', type=Path, default=ROOT/'results/passk_zero_budget_comparison')
    a = p.parse_args(); pilot, short, long = map(read_run, (a.pilot, a.short, a.long))
    assert short and set(short)==set(long) and set(short)<=set(pilot), 'cohort mismatch'
    rows=[]
    for qid, s in short.items():
        orig=pilot[qid]; l=long[qid]
        assert s['prompt_token_ids']==l['prompt_token_ids'], 'prompt mismatch'
        assert len(s['samples'])==len(l['samples']), 'sample count mismatch'
        paired=[x['generation_seed']==y['generation_seed'] and x['sample_index']==y['sample_index']
                and x['completion_token_ids']==y['completion_token_ids'][:len(x['completion_token_ids'])]
                for x,y in zip(s['samples'],l['samples'])]
        cutoff=lambda r: sum(x['finish_reason']=='length' for x in r['samples'])
        rows.append({'question_id':qid,'level':s['level'],
                     'pilot_512_correct':orig['correct_count'],'repeat_512_correct':s['correct_count'],
                     'repeat_2048_correct':l['correct_count'],'pilot_512_cutoffs':cutoff(orig),
                     'repeat_512_cutoffs':cutoff(s),'repeat_2048_cutoffs':cutoff(l),
                     'matching_prefixes':sum(paired),'paired_samples':len(paired)})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    payload={'scope':'pilot; not a formal 256-draw zero bin',
             'paired_prefix_matches':sum(r['matching_prefixes'] for r in rows),
             'paired_samples':sum(r['paired_samples'] for r in rows),'rows':rows}
    with a.output.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    a.output.with_suffix('.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2))


if __name__=='__main__':main()
