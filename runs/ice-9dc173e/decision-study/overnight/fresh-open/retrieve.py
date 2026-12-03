"""Export fresh pools with the pinned dense retriever and a checked ONNX encoder."""
import hashlib
import json
import os
from pathlib import Path
import sys
import types
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from assets import fetch, REV, MODEL
from cohort import DS, HERE, STUDY, digest, freeze, read, write

class Encoder:
    max_seq_length=256
    metadata={'implementation':'Official ONNX MiniLM transformer, masked mean pool in float32'}
    def __init__(self):
        self.tokenizer=Tokenizer.from_file(str(HERE/'model/tokenizer.json'))
        self.tokenizer.no_truncation(); self.tokenizer.no_padding()
        self.cls,self.sep=(self.tokenizer.token_to_id(s) for s in ('[CLS]','[SEP]'))
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(HERE/'model/model.onnx'),options,providers=['CPUExecutionProvider'])
    def tokenize(self,text):
        out=self.tokenizer.encode(text,add_special_tokens=False)
        return out.ids,out.offsets
    def add_special_tokens(self,ids):return [self.cls,*ids,self.sep]
    def encode_token_ids(self,sequences):
        outputs=[]
        for start in range(0,len(sequences),16):
            batch=sequences[start:start+16];w=max(map(len,batch))
            ids=np.zeros((len(batch),w),dtype=np.int64);mask=np.zeros_like(ids)
            for i,s in enumerate(batch):
                ids[i,:len(s)]=s; mask[i,:len(s)]=1
            hidden=self.session.run(None,dict(input_ids=ids,attention_mask=mask,token_type_ids=np.zeros_like(ids)))[0]
            support=mask[...,None].astype(np.float32)
            pooled=(hidden*support).sum(axis=1)/support.sum(axis=1)
            outputs.append(pooled/np.linalg.norm(pooled,axis=1,keepdims=True))
        return np.concatenate(outputs)


def components(rows):
    adjacency={}
    for q,r in rows.items():
        for item in r['question_decomposition']: adjacency.setdefault(item['id'],set()).add(q)
    ids={}
    for root in sorted(rows):
        if root in ids:continue
        waiting=[root];ids[root]=root
        while waiting:
            q=waiting.pop()
            for item in rows[q]['question_decomposition']:
                for neighbor in adjacency[item['id']]:
                    if neighbor not in ids:ids[neighbor]=root;waiting.append(neighbor)
    return ids


def main():
    os.environ['TOKENIZERS_PARALLELISM']='false'
    fetch();plan=freeze()
    # Import the exact historical modules without invoking unrelated experiment entry points.
    package=types.ModuleType('hyde_align');package.__path__=[str(HERE/'pinned/src/hyde_align')];sys.modules['hyde_align']=package
    from hyde_align import data,qasper
    from hyde_align.dense import DenseRetriever
    rank=DenseRetriever(Encoder())
    loaders={'musique':data,'qasper':qasper};sources={}
    for ds in DS:
        path=STUDY/'validation'/plan[ds]['source']['filename']
        sources[ds]={r['id']:r for r in loaders[ds].load_records(path)[0]}
    def context(ds,q):
        r=sources[ds][q]; query=loaders[ds].inference_view(r); pool={p['idx']:p for p in r['paragraphs']};cand={p.idx:p for p in query.candidates}
        assert len(cand)==len(pool)
        ranked=rank(query);rank.windows.clear()
        top=[]
        for i,score in sorted(ranked,key=lambda item:(-item[1],item[0]))[:10]:
            p=cand[i];pid=p.paragraph_id
            if ds=='musique':
                assert pid==f'musique:train:{q}:p{i}';pid=f'musique:dev:{q}:p{i}'
            top.append(dict(idx=i,paragraph_id=pid,title=pool[i]['title'],text=p.text,score=score))
        return top
    checks=[]
    for folder in ('validation','confirmation-inputs'):
        for ds in DS:
            archive=sorted(read(STUDY/folder/(ds+'.jsonl')),key=lambda r:hashlib.sha256(('fresh-open-verify-v1/'+r['question_id']).encode()).digest())
            for old in archive[:3]:
                q=old['question_id'];new=context(ds,q);prev=old['context']
                if any([{k:p[k] for k in ('idx','paragraph_id','text','title')} for p in top]!=[{k:p[k] for k in ('idx','paragraph_id','text','title')} for p in prev] for top in [new]):
                    raise ValueError(f'Rank or paragraph identity differs {folder}/{ds}/{q}')
                err=max(abs(a['score']-b['score']) for a,b in zip(new,prev))
                if err>1e-4:raise ValueError(f'Cosine scores shifted {q}: {err}')
                checks.append(dict(folder=folder,dataset=ds,qid=q,max_abs_cosine_error=err,matching_positions=10))
    write(HERE/'retrieval-validation.json',checks)
    meta={'model':MODEL,'revision':REV,'runtime':ort.__version__,'encoder':Encoder.metadata,'validation_sha256':digest(HERE/'retrieval-validation.json'),'model_sha256':digest(HERE/'model/model.onnx'),'tokenizer_sha256':digest(HERE/'model/tokenizer.json'),'source_sha256':digest(Path(__file__)),'frozen_sha256':digest(HERE/'frozen.json'),'exports':{}}
    for ds in DS:
        selected=plan[ds]['selected_ids']; subset={q:sources[ds][q] for q in selected}
        groups=components(subset) if ds=='musique' else {q:r['paper_id'] for q,r in subset.items()}
        output=[]
        for q,r in subset.items():
            assert data.digest(r)==plan[ds]['content_hashes'][q]
            row=dict(question_id=q,question=r['question'],context=context(ds,q),group=groups[q],candidate_count=len(r['paragraphs']))
            if ds=='musique':
                row.update(gold_sets=[sorted(p['idx'] for p in r['paragraphs'] if p['is_supporting'])],references=[r['answer'],*r['answer_aliases']],hop=len(r['question_decomposition']),subquestion_ids=[u['id'] for u in r['question_decomposition']])
            else: row.update(gold_sets=r['gold_sets'],references=r['answers'],paper_id=r['paper_id'],answer_type=r['answer_type'])
            output.append(row)
        export=HERE/(ds+'.jsonl');write(export,output)
        meta['exports'][ds]=dict(questions=len(output),groups=len(set(groups.values())),sha256=digest(export),short=[r['question_id'] for r in output if len(r['context'])<10])
        print(ds,meta['exports'][ds],flush=True)
    write(HERE/'retrieval-provenance.json',meta)

if __name__=='__main__':main()
