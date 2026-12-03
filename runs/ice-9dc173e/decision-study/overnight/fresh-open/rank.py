"""Evaluate frozen MiniLM and BGE rerankers on the fresh, verified ten-passage pools."""
import argparse
from contextlib import closing
import datetime as dt
import json
import os
from pathlib import Path
import sqlite3
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from cohort import HERE, DS, STUDY, digest, read, write

MODELS={'minilm':('rerank','cross-encoder/ms-marco-MiniLM-L6-v2','233902d25c440f23af6f7d6e94d2946bac0bee0a','5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a','d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'),
'bge':('bge','BAAI/bge-reranker-base','2cfc18c9415c912f9d8155881c133215df768a70','15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b','9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e')}
END=dt.datetime.fromisoformat('2026-12-01T16:04:00+00:00')

def left():return (END-dt.datetime.now(dt.timezone.utc)).total_seconds()

def run(model):
    while left()>0 and (not (HERE/'retrieval-provenance.json').exists() or model=='bge' and not (HERE.parent/'bge/summary.json').exists()):
        time.sleep(min(left(),20))
    if left()<=0:return
    directory,name,revision,weights_hash,tok_hash=MODELS[model];folder=HERE.parent/directory;inputs=folder/'model'
    assert digest(inputs/'model.onnx')==weights_hash and digest(inputs/'tokenizer.json')==tok_hash
    full=Tokenizer.from_file(str(inputs/'tokenizer.json'));full.no_truncation();full.no_padding()
    tok=Tokenizer.from_file(str(inputs/'tokenizer.json'));tok.enable_truncation(max_length=512,strategy='longest_first')
    padding='<pad>' if model=='bge' else '[PAD]';tok.enable_padding(pad_id=tok.token_to_id(padding),pad_token=padding)
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    if model=='bge':opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session=ort.InferenceSession(str(inputs/'model.onnx'),opt,providers=['CPUExecutionProvider'])
    def predict(row):
        ctx=row['context'];n=len(ctx);pairs=[(row['question'],((p['title'] or '')+'\n'+p['text']).strip()) for p in ctx]
        lengths=[len(t.ids) for t in full.encode_batch(pairs)]
        order=sorted(range(n),key=lambda i:lengths[i]) if model=='bge' else list(range(n)); step=2 if model=='bge' else n;scores=[None]*n
        for i in range(0,n,step):
            pos=order[i:i+step];encoded=tok.encode_batch([pairs[j] for j in pos]);attrs={'input_ids':'ids','attention_mask':'attention_mask'}
            if model=='minilm':attrs['token_type_ids']='type_ids'
            features={key:np.asarray([getattr(e,attr) for e in encoded],dtype=np.int64) for key,attr in attrs.items()}
            logits=session.run(None,features)[0];assert logits.shape==(len(pos),1) and np.isfinite(logits).all()
            for j,s in zip(pos,logits[:,0]):scores[j]=float(s)
        return scores
    prior=read(folder/'scores.jsonl')[0];archived=next(r for r in read(STUDY/('validation' if prior['cohort']=='dev' else 'confirmation-inputs')/(prior['dataset']+'.jsonl')) if r['question_id']==prior['qid'])
    compared=predict(archived);np.testing.assert_allclose(compared,prior['logits'],rtol=0,atol=.002)
    retrieval=json.loads((HERE/'retrieval-provenance.json').read_bytes());rows=[]
    for ds in DS:
        path=HERE/(ds+'.jsonl');assert digest(path)==retrieval['exports'][ds]['sha256'];rows.extend((ds,r) for r in read(path))
    frozen=dict(model=name,revision=revision,weight_sha256=weights_hash,tokenizer_sha256=tok_hash,runtime=ort.__version__,retrieval_sha256=digest(HERE/'retrieval-provenance.json'),source_sha256=digest(Path(__file__)),control_maximum_logit_error=float(max(abs(a-b) for a,b in zip(compared,prior['logits']))))
    fp=HERE/(model+'-provenance.json')
    if fp.exists():assert json.loads(fp.read_bytes())==frozen
    else:write(fp,frozen)
    out=[]
    with closing(sqlite3.connect(HERE/(model+'-checkpoint.sqlite3'))) as db:
        db.execute('CREATE TABLE IF NOT EXISTS contexts(ds TEXT,q TEXT,trace TEXT,PRIMARY KEY(ds,q))')
        for ds,r in rows:
            if left()<=0:break
            q=r['question_id'];hit=db.execute('SELECT trace FROM contexts WHERE ds=? AND q=?',(ds,q)).fetchone()
            if hit:trace=json.loads(hit[0])
            else:
                scores=predict(r); indices=sorted(sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:5]);ids=[p['paragraph_id'] for p in r['context']]
                trace=dict(cohort='fresh',dataset=ds,qid=q,paragraph_ids=ids,logits=scores,indices=indices,selected_ids=[ids[i] for i in indices]);db.execute('INSERT INTO contexts VALUES (?,?,?)',(ds,q,json.dumps(trace)));db.commit()
            out.append(trace)
            if len(out)%10==0: print(f'{model} {len(out)}/{len(rows)}',flush=True)
    if len(out)==len(rows):write(HERE/(model+'_scores.jsonl'),out)
    print(f'{len(out)} of {len(rows)} rows complete',flush=True)

if __name__=='__main__':
    os.environ['TOKENIZERS_PARALLELISM']='false';p=argparse.ArgumentParser();p.add_argument('model',choices=MODELS);run(p.parse_args().model)
