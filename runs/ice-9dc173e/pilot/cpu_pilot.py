import json, os, time
from pathlib import Path
import torch, transformers
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
from hyde_align.hyde import GEMMA, GEMMA_REVISION, TEMPLATES
from hyde_align.utils import load_selected

torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
model=Gemma3ForConditionalGeneration.from_pretrained(GEMMA, revision=GEMMA_REVISION, torch_dtype=torch.bfloat16, attn_implementation='eager', local_files_only=True).eval()
tok=AutoTokenizer.from_pretrained(GEMMA, revision=GEMMA_REVISION, local_files_only=True)
tok.padding_side='left'
work=[]
for dataset,src,manifest in [('musique','data/musique_ans_v1.0_train.jsonl','results/milestone-100/manifest.json'),('qasper','data/qasper-train-v0.3.json','results/qasper-100/manifest.json')]:
    rows=load_selected(dataset,src,manifest)[:3]
    dest=Path(f'runs/pilot-{dataset}-hyde')
    dest.mkdir(exist_ok=True)
    settings=dict(benchmark=dataset,model=GEMMA,revision=GEMMA_REVISION,engine='transformers-cpu',transformers=transformers.__version__,torch=torch.__version__,dtype='bfloat16',temperature=0.7,top_p=1,top_k=0,seeds=[42,43,44],max_tokens=256,template=TEMPLATES[dataset],subset='frozen-prefix-3',selected_ids=[row['id'] for row in rows])
    (dest/'hyde_config.json').write_text(json.dumps(settings,indent=2))
    for row in rows:
        question,prefix=TEMPLATES[dataset].format(row['question']).rsplit('\n',1)
        prompt=tok.apply_chat_template([{'role':'user','content':question},{'role':'assistant','content':prefix}], tokenize=False, continue_final_message=True)
        work.append((dest,row,prompt,[]))
inputs=tok([x[2] for x in work],add_special_tokens=False,padding=True,return_tensors='pt')
for seed in [42,43,44]:
    torch.manual_seed(seed)
    with torch.inference_mode():
        result=model.generate(**inputs,do_sample=True,temperature=0.7,top_p=1.0,top_k=0,max_new_tokens=256,disable_compile=True)
    for entry, ids in zip(work,result[:,inputs.input_ids.shape[1]:]):
        words=tok.decode(ids,skip_special_tokens=True).strip()
        if not words: raise ValueError('empty passage')
        entry[3].append(words)
    print('completed seed',seed,flush=True)
for dest in {x[0] for x in work}:
    with (dest/'hyde.jsonl').open('x') as f:
        for folder,row,_,passages in work:
            if folder==dest: print(json.dumps(dict(question_id=row['id'],question=row['question'],passages=passages)),file=f)
