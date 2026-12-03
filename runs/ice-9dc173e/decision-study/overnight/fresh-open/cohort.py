"""Draw a fresh transfer cohort using only frozen identity and exclusion metadata."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import os
import tempfile
import time

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
PIN='9dc173e6c73febdfb0e7d18483685bfad68041a2'
SALT='open-selector-transfer-v1/'
DS=('musique','qasper')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(path, value):
    raw=(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in value) if path.suffix=='.jsonl' else json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode()
    # Windows readers can briefly hold the old file without delete sharing.
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as handle:
        tmp=Path(handle.name)
        handle.write(raw)
    try:
        for attempt in range(36):
            try:
                os.replace(tmp,path)
                return
            except PermissionError:
                if attempt==35:raise
                time.sleep(min(.25,.015*(attempt+1)))
    finally:
        if tmp.exists():tmp.unlink()

def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]

def manifest(ds):
    raw=subprocess.check_output(['git','show',f'{PIN}:results/heldout-{ds}-500/manifest.json'],cwd=HERE)
    ref=json.loads((STUDY/'validation/frozen.json').read_bytes())[ds]
    if hashlib.sha256(raw).hexdigest()!=ref['manifest_sha256']:
        raise ValueError('500-question manifest differs')
    return json.loads(raw)

def freeze():
    confirmation_anchor=json.loads((STUDY/'confirmation/results/reader/provenance.json').read_bytes())['input_sha256']['frozen']
    dev_anchor=json.loads((STUDY/'dev-reader/7431973/provenance.json').read_bytes())['input_sha256']['frozen_slice']
    if digest(STUDY/'confirmation-inputs/frozen.json')!=confirmation_anchor or digest(STUDY/'validation/frozen.json')!=dev_anchor:
        raise ValueError('Prior question freeze differs from the archived reader provenance')
    old=json.loads((STUDY/'confirmation-inputs/frozen.json').read_bytes())
    dev=json.loads((STUDY/'validation/frozen.json').read_bytes())
    result={'commit':PIN,'salt':SALT,'protocol_sha256':digest(HERE/'protocol.md'),'previous_freeze_sha256':{f:digest(STUDY/f/'frozen.json') for f in ('validation','confirmation-inputs')}}
    for ds in DS:
        m=manifest(ds); p=m['source']; raw=STUDY/'validation'/p['filename']
        if digest(raw)!=p['sha256'] or len(set(m['selected_ids']))!=500:
            raise ValueError('Source digest or manifest ID count differs')
        wanted=set(m['selected_ids'])
        if ds=='musique':
            units={r['id']:{u['id'] for u in r['question_decomposition']} for r in read(raw) if r['id'] in wanted}
        else:
            units={qa['question_id']:{paper} for paper,obj in json.loads(raw.read_bytes()).items() for qa in obj['qas'] if qa['question_id'] in wanted}
        if set(units)!=wanted:
            raise ValueError('Unknown manifest IDs')
        seen_ids=set(old[ds]['train_ids']); excluded=set(old[ds]['excluded_units']); files={}
        for name,frozen in [('validation',dev),('confirmation-inputs',old)]:
            path=STUDY/name/(ds+'.jsonl'); files[name]=digest(path)
            if files[name] != json.loads((STUDY/name/(ds+'-audit.json')).read_bytes())['sha256_output']:
                raise ValueError('Previous export hash differs')
            prior=read(path)
            if [r['question_id'] for r in prior]!=frozen[ds]['selected_ids']:
                raise ValueError('Previous export has wrong IDs')
            for r in prior:
                q=r['question_id']; seen_ids.add(q)
                group=set(r['subquestion_ids']) if ds=='musique' else {r['paper_id']}
                if group!=units[q]: raise ValueError('Archived group metadata differs')
                excluded.update(group)
        eligible=[q for q in wanted if q not in seen_ids and units[q].isdisjoint(excluded)]
        priority=lambda q:(hashlib.sha256((SALT+ds+'/'+q).encode()).digest(),q)
        # Compute transitive exclusion as a sensitivity check on the whole 500 manifest.
        extended=set(excluded)
        while True:
            count=len(extended)
            for u in units.values():
                if extended & u: extended.update(u)
            if count==len(extended):break
        strict=[q for q in eligible if units[q].isdisjoint(extended)]
        direct_count=len(eligible)
        eligible=sorted(strict,key=priority)
        if ds=='musique':
            chosen=[q for h in (2,3,4) for q in [i for i in eligible if int(i[0])==h][:20]]
            available={str(h):sum(int(q[0])==h for q in eligible) for h in (2,3,4)}
        else:
            chosen=[]; papers=set()
            for q in eligible:
                paper=next(iter(units[q]))
                if paper not in papers:
                    chosen.append(q);papers.add(paper)
                    if len(chosen)==60:break
            available={'distinct_papers':len(set.union(*[units[q] for q in eligible])) if eligible else 0}
        assert all(units[q].isdisjoint(extended) for q in chosen) and not set(chosen)&seen_ids
        result[ds]=dict(selected_ids=chosen,selected_units={q:sorted(units[q]) for q in chosen},eligibility=available,eligible_questions=len(eligible),
            transitive_closure_sensitivity_eligible_by_hop=dict(Counter(q[:4] if ds=='musique' else 'qasper' for q in strict)),
            eligible_direct_only=direct_count,excluded_units_transitive=len(extended),excluded_prior_ids=len(seen_ids),excluded_prior_units=len(excluded),prior_exports_sha256=files,source=p,manifest_sha256=dev[ds]['manifest_sha256'],
            content_hashes={q:m['selected_content_sha256'][q] for q in chosen})
    if (HERE/'frozen.json').exists():
        if json.loads((HERE/'frozen.json').read_bytes())!=result: raise ValueError('Fresh frozen cohort changed')
    else:write(HERE/'frozen.json',result)
    return result

if __name__=='__main__':
    r=freeze();print({ds:(len(r[ds]['selected_ids']),r[ds]['eligibility'],r[ds]['transitive_closure_sensitivity_eligible_by_hop']) for ds in DS})
