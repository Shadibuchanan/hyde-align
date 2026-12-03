"""Freeze ordered paired MuSiQue prompts against the exact Qwen core manifest."""
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'second-reader'
sys.path.insert(0,str(CORE))
from experiment import plan, persist, ac, sha

SALT = 'hop-reader-confirmation-musique-v1/'
INSTRUCTION = 'To answer, use and cite the paragraphs supporting each necessary step, including intermediate links.'
POLICIES = ('jev_map','cross_encoder')


def freeze():
    original,config,scorer = plan()
    source_path = HERE.parents[1]/'confirmation-inputs/musique.jsonl'
    source = {r['question_id']:r for r in ac.read(source_path)}
    eligible = {(t['qid'],t['arm']):t for t in original if t['cohort']=='confirmation' and t['dataset']=='musique' and t['arm'] in POLICIES}
    if len(eligible)!=120 or len(source)!=60:
        raise ValueError('Expected both vanilla policies for all 60 questions')
    by_hop = defaultdict(list)
    for q,r in source.items():
        by_hop[int(r['hop'])].append(q)
    for qids in by_hop.values():
        qids.sort(key=lambda q:ac.sha(SALT+q))
    sizes = {h:len(qids) for h,qids in by_hop.items()}
    seen = Counter()
    tasks = []
    for step in range(60):
        hop = max((h for h in by_hop if seen[h] < sizes[h]),key=lambda h:((step+1)*sizes[h]-60*seen[h],-h))
        q = by_hop[hop][seen[hop]]
        seen[hop] += 1
        for arm in (POLICIES if step%2==0 else reversed(POLICIES)):
            base = eligible[q,arm]
            r = source[q]
            title,rest = base['prompt'].split('\n\n',1)
            if title != scorer['PROMPTS']['musique'].split('\n\n',1)[0] or ac.sha(base['prompt']) != base['prompt_hash']:
                raise ValueError('Original instruction differs')
            p = title+' '+INSTRUCTION+'\n\n'+rest
            tasks.append(dict(**{k:v for k,v in base.items() if k not in ('arm','prompt','prompt_hash')},
                arm=arm+'_hop', vanilla_arm=arm, block_index=step, hop_count=hop, vanilla_hash=base['prompt_hash'],
                prompt=p, prompt_hash=ac.sha(p), source_indices=[r['context'][i]['idx'] for i in base['indices']],gold_sets=r['gold_sets']))
    physical = {}
    for t in tasks:
        signature = (t['qid'],t['indices'],t['refs'],t['vanilla_hash'])
        if physical.setdefault(t['prompt_hash'],signature)!=signature:
            raise ValueError('Identical prompt has conflicting metadata')
    protocol = dict(core_protocol_sha256=sha(CORE/'protocol.json'), core_task_sha256=sha(CORE/'tasks.jsonl'), source_sha256=sha(source_path),
        written_protocol_sha256=sha(HERE/'protocol.md'),instruction=INSTRUCTION,schedule_salt=SALT,logical_arms=120,unique_new_prompts=len(physical),
        questions=60,hop_counts={str(h):n for h,n in sorted(sizes.items())},prompt_manifest_sha256=ac.digest(tasks),
        vanilla_hashes=len({t['vanilla_hash'] for t in tasks}),deadline_utc=config['deadline_utc'])
    if (HERE/'frozen.json').exists():
        if json.loads((HERE/'frozen.json').read_bytes())!=protocol or ac.read(HERE/'tasks.jsonl')!=tasks:
            raise ValueError('Supplemental reader freeze differs')
    else:
        persist(HERE/'tasks.jsonl',tasks)
        persist(HERE/'frozen.json',protocol)
    return tasks,config,scorer

if __name__ == '__main__':
    tasks,_,_ = freeze()
    print(len(tasks),len({t['prompt_hash'] for t in tasks}))
