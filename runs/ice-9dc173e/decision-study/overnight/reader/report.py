"""Publish the verified reader coverage and paired estimates as results arrive."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
LABELS = {'first_five':'First five','gpt_five':'GPT five','jev_map':'Jev joint mode','all_ten':'All ten','jev_marginal':'Jev marginal five','jev_entropy':'Jev entropy gate','reranker':'Cross-encoder five','gold_repair':'Gold repair'}


def main():
    s = json.loads((HERE/'summary.json').read_bytes())
    if 'decision' in s['sources']:
        runpy.run_path(str(HERE/'gate.py'))['main']()
    runpy.run_path(str(HERE/'citations.py'))['main']()
    lines=['# Gemma reader results', '',f"The frozen cohorts contain 60 MuSiQue and 60 QASPER questions each. Rebuilding the prompts and scoring the saved raw responses reproduced all {s['archived_unique']} distinct archived completions. The requested arms need {s['all_unique']} distinct prompts. Results currently cover {s['saved_unique']}, with {s['missing']} remaining.",'',
        'Inference uses `google/gemma-3-4b-it` at revision `093f9f388b31de276ce2de164bdc2081324b9767`, vLLM 0.10.1.1, bfloat16, temperature zero and the archived JSON answer schema. Prompts preserve original retrieval order. Cohorts and policies share a response only for identical input bytes and paragraph identities.','',
        '| Cohort | Dataset | Reader policy | Scored / 60 | Mean token F1 | Exact matches | Abstentions | Mean prompt tokens |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for key,result in s['results'].items():
        cohort,ds = key.split('/')
        for arm,label in LABELS.items():
            if arm not in result['arms']:
                continue
            v = result['arms'][arm]
            metrics = f"{v['f1']:.2%} | {60*v['exact_match']:.0f} | {60*v['insufficient']:.0f} | {v['prompt_tokens']:.1f}" if v['completed'] == 60 else 'pending | pending | pending | pending'
            lines.append(f"| {cohort} | {ds} | {label} | {v['completed']} | {metrics} |")
    lines += ['', 'The table below estimates Jev joint mode minus cross-encoder, marginal minus joint mode, entropy minus joint mode, joint mode minus all ten, and gold repair minus joint mode. The gold arm uses annotated evidence to repair Jev omissions. An identification range allows every unknown F1 to take any value from zero to one. Equal prompts cancel exactly. A paired interval requires every difference to be known. Nominal 95% intervals use 10,000 bootstrap draws grouped by paper or MuSiQue question component.', '',
        '| Cohort | Dataset | Difference in token F1 | Unresolved pairs | Delta (95% CI), points | Identification range, points |','| --- | --- | --- | ---: | ---: | ---: |']
    for key,result in s['results'].items():
        cohort,ds = key.split('/')
        for arm,ref in [('jev_map','reranker'),('jev_marginal','jev_map'),('jev_entropy','jev_map'),('jev_map','all_ten'),('gold_repair','jev_map')]:
            v = result['paired'].get(f'{arm}_minus_{ref}')
            if v is None:
                continue
            pending = v['n_unresolved_differences']
            if pending:
                lo,hi = v['f1_identification_bounds']; rng = f'{100*lo:+.2f} to {100*hi:+.2f}'; estimate = 'pending'
            else:
                lo,hi = v['ci95']; rng=''; estimate=f"{100*v['delta']:+.2f} ({100*lo:+.2f}, {100*hi:+.2f})"
            lines.append(f'| {cohort} | {ds} | {LABELS[arm]} minus {LABELS[ref]} | {pending} | {estimate} | {rng} |')
    lines.extend(['','The development and confirmation cohorts were previously evaluated. Their labels refer to the original study design. Restricting summaries to complete cohorts avoids bias from selectively reporting among reused prompts. The gold repair contrast measures changing the selected evidence on these specific questions.', '',
        '[Question outcomes](per_question.jsonl) · [Paired estimates](summary.json) · [Citation coverage](citations.md) · [Gate versus uniform random widening](gate.md) · [PACE collector log](collector.log)'])
    (HERE/'results.md').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__ == '__main__':
    main()
