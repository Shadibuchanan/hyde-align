import json, os, time, hashlib
from pathlib import Path
import torch, transformers
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
from hyde_align.hyde import GEMMA, GEMMA_REVISION, TEMPLATES
from hyde_align.utils import check_config, load_selected, read_jsonl

torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
available = Path('/proc/cpuinfo').read_text()
dtype = torch.bfloat16 if 'amx_bf16' in available else torch.float32
model = Gemma3ForConditionalGeneration.from_pretrained(GEMMA, revision=GEMMA_REVISION, torch_dtype=dtype, attn_implementation='sdpa',local_files_only=True).eval()
tok = AutoTokenizer.from_pretrained(GEMMA, revision=GEMMA_REVISION,local_files_only=True)
tok.padding_side = 'left'
for dataset,src,manifest in [('musique','data/musique_ans_v1.0_train.jsonl','results/milestone-100/manifest.json'),('qasper','data/qasper-train-v0.3.json','results/qasper-100/manifest.json')]:
    folder=Path(f'runs/cpu-full-{dataset}-hyde')
    folder.mkdir(exist_ok=True)
    all_rows=load_selected(dataset,src,manifest)
    batch_size=16
    check_config(folder/'hyde_config.json',dict(benchmark=dataset,model=GEMMA,revision=GEMMA_REVISION,engine='transformers-cpu',transformers=transformers.__version__,torch=torch.__version__,dtype=str(dtype),temperature=0.7,top_p=1.0,top_k=0,seeds=[42,43,44],batch_size=batch_size,max_tokens=256,template=TEMPLATES[dataset],manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest()))
    for start in range(0,len(all_rows),batch_size):
        if Path(f'runs/hyde-{dataset}/summary.json').exists(): break
        piece=folder/f'batch-{start:03}.json'
        if piece.exists(): continue
        batch=all_rows[start:start+batch_size]; prompts=[]; outputs=[[] for _ in batch]
        for row in batch:
            q,prefix=TEMPLATES[dataset].format(row['question']).rsplit('\n',1)
            prompts.append(tok.apply_chat_template([{'role':'user','content':q},{'role':'assistant','content':prefix}],tokenize=False,continue_final_message=True))
        inputs=tok(prompts,add_special_tokens=False,padding=True,return_tensors='pt')
        for seed in (42,43,44):
            torch.manual_seed(seed)
            with torch.inference_mode():
                seq=model.generate(**inputs,do_sample=True,temperature=0.7,top_p=1.0,top_k=0,max_new_tokens=256,disable_compile=True)
            for i,text in enumerate(tok.batch_decode(seq[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)):
                if not text.strip(): raise ValueError('Empty generated passage')
                outputs[i].append(text.strip())
            print(dataset,start,seed,time.time(),flush=True)
        tmp=piece.with_suffix('.tmp')
        tmp.write_text(json.dumps([dict(question_id=r['id'],question=r['question'],passages=p) for r,p in zip(batch,outputs)]))
        tmp.replace(piece)
    else:
        saved=[r for f in sorted(folder.glob('batch-*.json')) for r in json.loads(f.read_text())]
        assert [r['question_id'] for r in saved]==[r['id'] for r in all_rows] and len(saved)==100
        (folder/'hyde.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in saved))
        (folder/'summary.json').write_text(json.dumps(dict(questions=100,passages=300)))
