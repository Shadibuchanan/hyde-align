"""Independently check exclusion components, pool integrity and selector blinding."""
from collections import defaultdict
import json
from cohort import HERE,STUDY,DS,read,write,manifest,digest
from requests_frozen import prepare


def main():
    plan=json.loads((HERE/'frozen.json').read_bytes());old=json.loads((STUDY/'confirmation-inputs/frozen.json').read_bytes());report={}
    for ds in DS:
        allids=set(manifest(ds)['selected_ids']);path=STUDY/'validation'/plan[ds]['source']['filename']
        if ds=='musique':group={r['id']:{s['id'] for s in r['question_decomposition']} for r in read(path) if r['id'] in allids}
        else:group={qa['question_id']:{p} for p,r in json.loads(path.read_bytes()).items() for qa in r['qas'] if qa['question_id'] in allids}
        old_units=set(old[ds]['excluded_units']);older=set(old[ds]['train_ids'])
        for folder in ('validation','confirmation-inputs'):
            for r in read(STUDY/folder/(ds+'.jsonl')):older.add(r['question_id']);old_units.update(group[r['question_id']])
        graph=defaultdict(set)
        for q,units in group.items():
            for u in units:graph[u].add(q)
        seen=set();bad=set()
        for q in sorted(group):
            if q in seen:continue
            cluster=set();todo=[q];touches=False
            while todo:
                x=todo.pop()
                if x in seen:continue
                seen.add(x);cluster.add(x);touches|=bool(group[x]&old_units)
                for u in group[x]:todo.extend(graph[u]-seen)
            if touches:bad.update(cluster)
        fresh=set(plan[ds]['selected_ids']);eligible=allids-bad-older
        assert fresh<=eligible and len(eligible)==plan[ds]['eligible_questions']
        if ds=='qasper': assert len(set.union(*(group[q] for q in fresh)))==len(fresh)==60
        else:assert [sum(q.startswith(str(h)+'hop') for q in fresh) for h in (2,3,4)]==[20,20,7]
        export=read(HERE/(ds+'.jsonl'));assert [r['question_id'] for r in export]==plan[ds]['selected_ids'];assert all(len(r['context'])==len({p['idx'] for p in r['context']})==min(10,r['candidate_count']) for r in export)
        assert all(r['context']==sorted(r['context'],key=lambda p:(-p['score'],p['idx'])) for r in export)
        report[ds]=dict(selected=len(fresh),eligible=len(eligible),transitive_group_overlap=len(fresh&bad),prior_id_overlap=len(fresh&older),ten_candidate_questions=sum(len(r['context'])==10 for r in export),short=[r['question_id'] for r in export if len(r['context'])<10])
    tasks,rows,_=prepare()
    for t in tasks:
        body=t['body'];state=json.loads(body['messages'][1]['content']);r=rows[t['dataset'],t['qid']]
        assert set(state)=={'question','paragraphs'} and state['question']==r['question']
        assert sorted(t['displayed_positions'])==list(range(10)) and len(body['response_format']['json_schema']['schema']['properties']['evidence_set']['enum'])==252
        for j,(i,s) in enumerate(zip(t['displayed_positions'],state['paragraphs']),1):
            p=r['context'][i];assert s==dict(label=j,title=p['title'],text=p['text'])
    report['verified_blinded_requests']=len(tasks);report['request_freeze_sha256']=digest(HERE/'requests-frozen.json');write(HERE/'audit.json',report);print(report)

if __name__=='__main__':main()
