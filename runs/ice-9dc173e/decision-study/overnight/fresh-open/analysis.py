"""Score planned, paired evidence and Qwen answer contrasts on the fresh sample."""
from collections import Counter
from contextlib import closing
import json
import sqlite3
import numpy as np
from cohort import HERE,DS,read,write,digest
from requests_frozen import prepare


def cache(path):
    if not path.exists():return {}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        return {h:json.loads(value) for h,value in db.execute('SELECT prompt,value FROM completions')}

def interval(rows,diffs):
    groups,membership=np.unique([r['group'] for r in rows],return_inverse=True);d=np.asarray(diffs,dtype=float)
    out=dict(n=len(d),groups=len(groups),delta=float(d.mean()),wins=int(sum(d>1e-12)),losses=int(sum(d< -1e-12)),ci95=None)
    if len(groups)>=2:
        rng=np.random.default_rng(9137);draws=rng.integers(len(groups),size=(20000,len(groups)))
        vals=np.bincount(membership,weights=d)[draws].sum(axis=1)/np.bincount(membership)[draws].sum(axis=1)
        out['ci95']=np.quantile(vals,[.025,.975]).tolist()
    return out

def metrics(row,positions):
    chosen={row['context'][i]['idx'] for i in positions};gold=[set(g) for g in row['gold_sets']]
    assert gold and all(gold)
    return dict(complete=any(g<=chosen for g in gold),recall=max(len(g&chosen)/len(g) for g in gold))

def evidence():
    tasks,rows,original=prepare();saved=cache(HERE/'selector.sqlite3');basis={}
    for model in ('minilm','bge'):
        path=HERE/(model+'_scores.jsonl')
        if path.exists():basis[model]={(r['dataset'],r['qid']):r for r in read(path)}
    by_key={(t['dataset'],t['qid']):t for t in tasks};records=[]
    for k,row in rows.items():
        item=dict(dataset=k[0],qid=k[1],group=row['group'],hop=row.get('hop'),arms={'first_five':metrics(row,range(min(5,len(row['context'])))),'all_ten':metrics(row,range(len(row['context'])))})
        for model,v in basis.items():
            entry=v[k];assert entry['paragraph_ids']==[p['paragraph_id'] for p in row['context']]
            item['arms'][model]=metrics(row,entry['indices'])
        task=by_key.get(k);v=saved.get(task['body_sha256']) if task else None
        if v:
            assert v['body_sha256']==task['body_sha256'] and v['receipt']['model']==original['MODEL']
            raw=v['receipt']['choices'][0]['message']['content']
            try:labels=list(original['jev'].OPTIONS[json.loads(raw)['evidence_set']])
            except (KeyError,ValueError,TypeError):labels=[]
            positions=sorted(task['displayed_positions'][i-1] for i in labels) if labels else list(range(5))
            assert v['indices']==positions and v['fallback']==(not labels)
            item.update(fallback=v['fallback'],prompt_tokens=v['receipt']['usage']['prompt_tokens'],completion_tokens=v['receipt']['usage']['completion_tokens']);item['arms']['qwen']=metrics(row,positions)
        records.append(item)
    summary={};lines=['# Fresh open evidence selection', '', 'The source cohort excludes prior MuSiQue subquestion components and QASPER papers. Complete evidence requires selecting an entire annotated support set. Each QASPER question belongs to a distinct paper. The Qwen selector has frozen weights and a fixed five-of-ten action space. These scores evaluate the open Qwen policy.','', '| Dataset | Policy | Scored / frozen questions | Complete evidence | Mean max-set recall |','| --- | --- | ---: | ---: | ---: |']
    for ds in DS:
        rs=[r for r in records if r['dataset']==ds];arms={};contrasts={}
        for a in ('first_five','minilm','bge','qwen','all_ten'):
            available=[r for r in rs if a in r['arms']];n=len(available)
            if not n:continue
            arms[a]=dict(n=n,complete=sum(r['arms'][a]['complete'] for r in available),recall=float(np.mean([r['arms'][a]['recall'] for r in available])))
            lines.append(f"| {ds} | {a} | {n}/{len(rs)} | {arms[a]['complete']}/{n} | {arms[a]['recall']:.2%} |")
        for a,b in [('qwen','bge'),('qwen','minilm'),('qwen','first_five'),('bge','minilm')]:
            matched=[r for r in rs if a in r['arms'] and b in r['arms']]
            if matched:contrasts[a+'_minus_'+b]={m:interval(matched,[float(r['arms'][a][m])-float(r['arms'][b][m]) for r in matched]) for m in ('complete','recall')}
        measured=[r for r in rs if 'qwen' in r['arms']]
        summary[ds]=dict(frozen=len(rs),groups=len({r['group'] for r in rs}),qwen_observed=len(measured),qwen_inapplicable=sum((r['dataset'],r['qid']) not in by_key for r in rs),qwen_applicable=sum((r['dataset'],r['qid']) in by_key for r in rs),qwen_pending=sum((r['dataset'],r['qid']) in by_key for r in rs)-len(measured),qwen_fallback=sum(r['fallback'] for r in measured),
            qwen_observed_hops=dict(Counter(r['hop'] for r in measured if r['hop'])),arms=arms,contrasts=contrasts)
    hop_breakdown={}
    for h in (2,3,4):
        local=[r for r in records if r['dataset']=='musique' and r['hop']==h]
        hop_breakdown[h]={a:{'observed':sum(a in r['arms'] for r in local),'complete':sum(r['arms'][a]['complete'] for r in local if a in r['arms'])} for a in ('first_five','minilm','bge','qwen','all_ten')}
    summary['musique']['hop_breakdown']=hop_breakdown
    lines+=['','| Dataset | Matched contrast | Questions | Complete support change, points (95% CI) | Gained / lost |','| --- | --- | ---: | ---: | ---: |']
    for ds,s in summary.items():
        for name,p in s['contrasts'].items():
            v=p['complete'];ci=v['ci95'];interval_text=f"{100*v['delta']:+.2f}"+(f' ({100*ci[0]:+.2f}, {100*ci[1]:+.2f})' if ci else '')
            lines.append(f"| {ds} | {name} | {v['n']} | {interval_text} | {v['wins']} / {v['losses']} |")
    lines+=['','MuSiQue contains 20 two-hop, 20 three-hop and all seven eligible four-hop questions. The 13-question shortfall reflects prior-group exclusions. One frozen QASPER paper has seven source paragraphs. Both independent rerankers can score it, while the fixed five-of-ten Qwen action space applies to the other 59. The all-ten row uses all seven available paragraphs on that paper. Dataset means weight the observed questions equally. Qwen rows cover only actual completions; paired contrasts use the same questions for both arms. Nominal 95% intervals use 20,000 cluster-bootstrap samples with no multiplicity adjustment.','', '[Protocol](protocol.md) · [Question-level evidence](evidence-per-question.jsonl) · [Paired statistics](evidence-summary.json) · [Dense retrieval validation](retrieval-validation.json) · [Descriptive hop breakdown plan](hop-breakdown-protocol.md)']
    write(HERE/'evidence-per-question.jsonl',records);write(HERE/'evidence-summary.json',summary);(HERE/'results.md').write_bytes(('\n'.join(lines)+'\n').encode());return summary


def answers(tasks,db,config,scorer,ac,state):
    grouped={}
    for task in tasks:grouped.setdefault((task['dataset'],task['qid']),[]).append(task)
    rows=[]
    for k,block in grouped.items():
        assert len(block)==3
        if any(t['prompt_hash'] not in db for t in block):break
        r=dict(dataset=k[0],qid=k[1],group=block[0]['group'],hop=block[0].get('hop'),arms={})
        for t in block:
            obj=db[t['prompt_hash']];rec=obj['receipt'];assert rec['model']==config['weight_file'] and obj['prompt_hash']==t['prompt_hash']
            raw=rec['choices'][0];assert raw['finish_reason'] in ('stop','length')
            parsed,invalid=ac.parse_output(raw['message']['content']);prediction='' if parsed['insufficient'] else parsed['answer']
            v=dict(**ac.score(prediction,t['refs'],scorer),prediction=prediction,insufficient=parsed['insufficient'],invalid_json=invalid,prompt_tokens=rec['usage']['prompt_tokens'],completion_tokens=rec['usage']['completion_tokens']);assert all(v[x]==obj['score'][x] for x in v)
            r['arms'][t['arm']]=dict(**v,prompt_hash=t['prompt_hash'],indices=t['indices'])
        rows.append(r)
    summary=dict(status=state,completed_question_blocks=len(rows),physical_receipts=len(db),planned_question_blocks=len(grouped),datasets={});lines=['# Fresh Qwen reader comparison','',f'The matched three-arm analysis covers {len(rows)}/{len(grouped)} question blocks. Completion status is {state}.','', '| Dataset | Reader passages | Questions | F1 | Exact matches | Abstentions | Mean prompt / output tokens |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for ds in DS:
        subset=[r for r in rows if r['dataset']==ds];n=len(subset);stat=dict(n=n,remaining=sum(k[0]==ds for k in grouped)-n,hops=dict(Counter(r['hop'] for r in subset if r['hop'])),arms={},paired={});summary['datasets'][ds]=stat
        if not n:continue
        for a in ('qwen','bge','student'):
            v={m:float(np.mean([r['arms'][a][m] for r in subset])) for m in ('exact_match','f1','insufficient','prompt_tokens','completion_tokens')};stat['arms'][a]=v;lines.append(f"| {ds} | {a} | {n} | {v['f1']:.2%} | {round(n*v['exact_match'])} | {round(n*v['insufficient'])} | {v['prompt_tokens']:.1f} / {v['completion_tokens']:.1f} |")
        for a,b in [('qwen','bge'),('qwen','student'),('student','bge')]:
            stat['paired'][a+'_minus_'+b]={m:interval(subset,[float(r['arms'][a][m])-float(r['arms'][b][m]) for r in subset]) for m in ('f1','exact_match','insufficient')}
    lines+=['','The Qwen selector and reader share weights. BGE and the development-trained frozen student each use a separate passage-selection model. Each question supplies the same retrieval-ordered five-passage budget in all arms.','', '[Frozen reader protocol](reader-protocol.md) · [Paired F1, exact-match and abstention differences](answer-summary.json) · [Question-level predictions](answer-per-question.jsonl)']
    prefix_path=HERE/'reader-prefix.json'
    if prefix_path.is_file():
        prefix=json.loads(prefix_path.read_bytes())
        summary.update(eligible_question_blocks=prefix['eligible_questions'],selector_receipts=prefix['selected_questions'],
                       missing_selector=prefix['eligible_questions']-prefix['selected_questions'],
                       unresolved_reader_with_selection=prefix['selected_questions']-len(rows))
        for ds,eligible in prefix['eligible_datasets'].items():
            subset=summary['datasets'][ds]
            subset['eligible']=eligible
            subset['missing_selector']=eligible-prefix['selected_datasets'].get(ds,0)
            subset['unresolved_all_eligible']=eligible-subset['n']
        lines.insert(3,f"Of {prefix['eligible_questions']} eligible questions, {prefix['selected_questions']} had verified selector responses and {len(rows)} had all three reader arms. Unresolved requests contribute no score.")
    write(HERE/'answer-summary.json',summary);write(HERE/'answer-per-question.jsonl',rows);(HERE/'reader-results.md').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':evidence()
