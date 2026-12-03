"""Run supplemental Qwen requests via the core worker's existing endpoint."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import runpy
import sqlite3
import numpy as np

HERE = Path(__file__).resolve().parent
DESIGN = runpy.run_path(str(HERE/'design.py'))
freeze, sha, ac, persist = [DESIGN[k] for k in ('freeze','sha','ac','persist')]
CORE, POLICIES = DESIGN['CORE'], DESIGN['POLICIES']
METRICS = ('f1','citation_complete','exact_match','exact_and_citation_complete','insufficient','distinct_citations','prompt_tokens','completion_tokens')


def receipts(path, expected):
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        meta = dict(db.execute('SELECT key,value FROM info'))
        if meta['protocol'] != expected:
            raise ValueError(f'Checkpoint provenance differs: {path}')
        saved = {k:json.loads(v) for k,v in db.execute('SELECT prompt,value FROM completions')}
    if any(k != r['prompt_hash'] for k,r in saved.items()):
        raise ValueError('Stored hash differs')
    return saved


def assess(task, output, config, scorer):
    r = output['receipt']; choice = r['choices'][0]
    if r['model'] != config['weight_file'] or choice['finish_reason'] not in ('stop','length'):
        raise ValueError('Different reader or incomplete response')
    answer,invalid = ac.parse_output(choice['message']['content'])
    pred = '' if answer['insufficient'] else answer['answer']
    score = ac.score(pred,task['refs'],scorer)
    score.update(prediction=pred,invalid_json=invalid,insufficient=answer['insufficient'],prompt_tokens=r['usage']['prompt_tokens'],completion_tokens=r['usage']['completion_tokens'])
    if any(output['score'][k] != v for k,v in score.items()):
        raise ValueError('Saved answer score failed to reproduce from raw response')
    cited = set()
    for label in answer['citations']:
        match = re.fullmatch(r'P(\d+)|\[P(\d+)\]',label.strip()) if isinstance(label,str) else None
        n = int(match.group(1) or match.group(2)) if match else 0
        if 1 <= n <= len(task['source_indices']):
            cited.add(task['source_indices'][n-1])
    complete = bool(pred.strip()) and any(set(g)<=cited for g in task['gold_sets'])
    return dict(**score,citation_complete=complete,exact_and_citation_complete=bool(complete and score['exact_match']),distinct_citations=len(cited),
                raw_citations=answer['citations'],cited_source_indices=sorted(cited),prompt_hash=output['prompt_hash'])


def summarize(tasks, vanilla, fresh, config, scorer, status):
    rows=[]
    for i in range(0,len(tasks),2):
        pair = tasks[i:i+2]
        if any(t['vanilla_hash'] not in vanilla or t['prompt_hash'] not in fresh for t in pair):
            break
        t=pair[0]
        if t['qid']!=pair[1]['qid'] or {a['vanilla_arm'] for a in pair}!=set(POLICIES):
            raise ValueError('Broken paired schedule')
        arms = {}
        for t in pair:
            arms[t['vanilla_arm']] = assess(t,vanilla[t['vanilla_hash']],config,scorer)
            arms[t['arm']] = assess(t,fresh[t['prompt_hash']],config,scorer)
        rows.append(dict(block_index=t['block_index'],qid=t['qid'],hop_count=t['hop_count'],group=t['group'],arms=arms))
    n=len(rows)
    groups,membership=np.unique([r['group'] for r in rows],return_inverse=True)
    out=dict(status=status,planned_questions=60,complete_four_arm_prefix=n,unresolved_questions=60-n,groups=len(groups),hop_counts=dict(Counter(r['hop_count'] for r in rows)),
             fresh_physical_completions=len(fresh),fresh_physical_target=len({t['prompt_hash'] for t in tasks}),vanilla_physical_available=len({t['vanilla_hash'] for t in tasks}&vanilla.keys()),arms={},contrasts={},tradeoff={})
    weights=None
    if len(groups)>=2:
        rng=np.random.default_rng(20261130)
        draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
        weights=draws[:,membership].astype(float)
        weights/=weights.sum(axis=1)[:,None]
    if n:
        for a in rows[0]['arms']:
            out['arms'][a]={m:float(np.mean([r['arms'][a][m] for r in rows])) for m in METRICS}
        for metric in METRICS:
            d={a:np.array([float(r['arms'][a+'_hop'][metric])-float(r['arms'][a][metric]) for r in rows]) for a in POLICIES}
            d.update(average=(d['jev_map']+d['cross_encoder'])/2,interaction=d['jev_map']-d['cross_encoder'])
            for name,delta in d.items():
                out['contrasts'].setdefault(name,{})[metric]=dict(delta=float(delta.mean()),gains=int(sum(delta>1e-12)),losses=int(sum(delta< -1e-12)),ci95=np.quantile(weights@delta,[.025,.975]).tolist() if weights is not None else None)
        for a in POLICIES:
            cells=Counter()
            for r in rows:
                old,new=r['arms'][a],r['arms'][a+'_hop']
                f1=new['f1']-old['f1']; case='gain' if f1>1e-12 else 'loss' if f1< -1e-12 else 'tie'
                cit=int(new['citation_complete'])-int(old['citation_complete']); level='gain' if cit>0 else 'loss' if cit<0 else 'tie'
                cells['citations_'+level+'__f1_'+case]+=1
            out['tradeoff'][a]={'counts':dict(sorted(cells.items())),'fraction_citation_up_f1_down':cells['citations_gain__f1_loss']/n}
    persist(HERE/'per_question.jsonl',rows)
    persist(HERE/'summary.json',out)
    lines=['# Did a hop instruction help Qwen answer MuSiQue questions?', '',f"The analysis covers {n} of 60 planned confirmation questions with all four answers. The supplemental stage has {len(fresh)} of {out['fresh_physical_target']} distinct new Qwen completions. Its status is `{status}`.", '', 'The comparison crosses Jev or cross-encoder selection of five passages with the original reader prompt or the added instruction to use and cite each supporting step. The same local Qwen 2.5 1.5B reader produces all four answers. The original arms come from the core Qwen checkpoint.']
    if n:
        lines.extend(['', '| Policy | Mean F1 | Complete citations | Abstentions | Exact answers | Mean cited paragraphs | Mean prompt / output tokens |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for a,v in out['arms'].items():
            lines.append(f"| {a} | {v['f1']:.2%} | {round(n*v['citation_complete'])}/{n} | {round(n*v['insufficient'])}/{n} | {round(n*v['exact_match'])}/{n} | {v['distinct_citations']:.2f} | {v['prompt_tokens']:.1f} / {v['completion_tokens']:.1f} |")
        lines.extend(['','| Hop instruction minus vanilla | F1 change, points (95% CI) | Complete citation change, points (95% CI) | Abstention change, points (95% CI) |','| --- | ---: | ---: | ---: |'])
        for a in ('average','jev_map','cross_encoder','interaction'):
            cells=[]
            for m in ('f1','citation_complete','insufficient'):
                v=out['contrasts'][a][m]; ci=v['ci95']; cells.append(f"{100*v['delta']:+.2f}" + (f' ({100*ci[0]:+.2f}, {100*ci[1]:+.2f})' if ci else ''))
            lines.append(f"| {a} | "+' | '.join(cells)+' |')
        lines.extend(['', 'The primary effect averages the two within-selector F1 changes on each question. The interaction subtracts the cross-encoder instruction effect from the Jev instruction effect. Nominal intervals resample question components, preserving all four responses within each question.', '',
                      'The instruction increased citation completeness and reduced F1 on '+', '.join(f"{int(round(n*v['fraction_citation_up_f1_down']))}/{n} {a} questions" for a,v in out['tradeoff'].items())+'.'])
    lines.extend(['','[Frozen protocol](protocol.md) · [Question-level predictions and scores](per_question.jsonl) · [Paired contrasts and tradeoffs](summary.json)'])
    (HERE/'results.md').write_bytes(('\n'.join(lines)+'\n').encode())
    return n


def run(url,generate,config,scorer,remaining):
    tasks,expected,_=freeze()
    if config!=expected:
        raise ValueError('The live core model or experimental protocol differs')
    frozen_hash=sha(HERE/'frozen.json')
    vanilla=receipts(CORE/'checkpoint.sqlite3',sha(CORE/'protocol.json'))
    core_manifest=ac.read(CORE/'tasks.jsonl')
    core={t['prompt_hash'] for t in core_manifest if t['arm'] in ('first_five','jev_map','cross_encoder')}
    if not core<=vanilla.keys():
        raise ValueError('All core vanilla prompts must complete before the supplemental stage')
    dbpath=HERE/'checkpoint.sqlite3'
    with closing(sqlite3.connect(dbpath)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS info(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS completions(prompt TEXT PRIMARY KEY,value TEXT NOT NULL)')
        db.execute("INSERT OR IGNORE INTO info VALUES ('protocol',?)",(frozen_hash,))
        db.commit()
        fresh=receipts(dbpath,frozen_hash)
        if not fresh.keys()<={t['prompt_hash'] for t in tasks}:
            raise ValueError('Unknown supplemental receipt')
        for i,t in enumerate(tasks):
            h=t['prompt_hash']
            if h not in fresh:
                if remaining()<=0:
                    summarize(tasks,vanilla,fresh,config,scorer,'deadline')
                    return False
                # Only these inputs reach the generator. Annotation fields belong to the scorer.
                request={k:t[k] for k in ('prompt','prompt_hash','refs')}
                answer=generate(url,request,config,scorer)
                if answer['prompt_hash'] != h:
                    raise ValueError('Returned completion does not match request')
                assess(t,answer,config,scorer)
                db.execute('INSERT INTO completions VALUES (?,?)',(h,json.dumps(answer)))
                db.commit()
                fresh[h]=answer
            if i%2==1:
                summarize(tasks,vanilla,fresh,config,scorer,'running')
        if summarize(tasks,vanilla,fresh,config,scorer,'complete')!=60:
            raise ValueError('Missing question blocks after completion')
    return True


def replay():
    tasks,config,scorer=freeze()
    vanilla=receipts(CORE/'checkpoint.sqlite3',sha(CORE/'protocol.json'))
    fresh=receipts(HERE/'checkpoint.sqlite3',sha(HERE/'frozen.json'))
    if len(fresh)==len({t['prompt_hash'] for t in tasks}):
        status='complete'
    elif datetime.now(timezone.utc) >= datetime.fromisoformat(config['deadline_utc']):
        status='deadline'
    else:
        status='partial' if fresh else 'queued'
    return summarize(tasks,vanilla,fresh,config,scorer,status)

if __name__=='__main__':
    print(f'{replay()} complete question blocks')
