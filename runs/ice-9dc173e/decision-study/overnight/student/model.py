"""Imitate a distribution of five-of-ten choices with a small conditional softmax."""
import hashlib
import itertools
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
SETS = tuple(itertools.combinations(range(10),5))
COMBOS = np.array(SETS)
SET_ID = {subset:i for i,subset in enumerate(SETS)}
NAMES = ("dense","reranker","body_overlap","title_overlap","log_length","rank",
         "query_coverage","title_links","mean_shared_terms","max_shared_terms","unique_titles","linked_passages")
STOP = set("a an the for with to from of in on by about after before which what where when why who whom whose how is are was were be been had has have does did do and or but it their his her its this that they as at than into".split())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text):
    return re.findall(r"[^\W_]+",(text or "").casefold(),flags=re.UNICODE)


def features(question, paragraphs, logits):
    assert len(paragraphs)==len(logits)==10
    query = set(words(question)) - STOP
    bodies = [words(p["text"]) for p in paragraphs]
    titles = [words(p["title"]) for p in paragraphs]
    termsets = [set(tokens)-STOP for tokens in bodies]
    additive = np.array([[p["score"], score, len(query & terms)/max(1,len(query)),
                          len(query & set(title))/max(1,len(query)),np.log1p(len(body)),(9-rank)/9]
                         for rank,(p,score,terms,title,body) in enumerate(zip(paragraphs,logits,termsets,titles,bodies))])
    docs = [terms-query for terms in termsets]
    freq = Counter(term for doc in docs for term in doc)
    weights = {term:1+np.log(11/(1+n)) for term,n in freq.items()}
    body_strings = [" "+" ".join(body)+" " for body in bodies]
    labels = [" ".join(t) for t in titles]
    links = np.zeros((10,10),dtype=bool)
    sim = np.zeros((10,10))
    for i,j in itertools.permutations(range(10),2):
        links[i,j] = bool(set(titles[i])-STOP) and (" "+labels[i]+" " in body_strings[j])
        if i<j:
            denom=sum(weights[t] for t in sorted(docs[i] | docs[j]))
            sim[i,j]=sim[j,i]=sum(weights[t] for t in sorted(docs[i] & docs[j]))/denom if denom else 0.
    joint=[]
    for subset in SETS:
        pairs=list(itertools.combinations(subset,2))
        sims=[sim[i,j] for i,j in pairs]
        related={x for i,j in pairs if links[i,j] or links[j,i] for x in (i,j)}
        coverage=len(query & set.union(*(termsets[i] for i in subset)))/max(len(query),1)
        joint.append([coverage,sum(int(links[i,j])+int(links[j,i]) for i,j in pairs)/20,
                      np.mean(sims),max(sims),len({labels[i] for i in subset if labels[i]})/5,len(related)/5])
    matrix = np.column_stack((additive[COMBOS].sum(axis=1),joint))
    assert matrix.shape == (252,len(NAMES)) and np.isfinite(matrix).all()
    return matrix


def prep(dataset, source, trace_rows):
    scores = {r["qid"]:r for r in trace_rows if r["dataset"]==dataset}
    rows=records(source/(dataset+".jsonl"))
    assert scores.keys()=={r["question_id"] for r in rows}
    output={}
    for row in rows:
        qid=row["question_id"]
        score=scores[qid]
        assert score["paragraph_ids"]==[p["paragraph_id"] for p in row["context"]]
        output[qid]=features(row["question"],row["context"],score["logits"])
    return output


def teachers(ds, ranked_ids):
    source=STUDY/"jev/heldout"
    choices={r["question_id"]:r for r in records(source/"decisions.jsonl") if r["dataset"]==ds}
    targets={}
    with closing(sqlite3.connect((source/"receipts.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        for q,h,raw in db.execute("select question_id,prompt_hash,receipt from receipts where dataset=?",(ds,)):
            saved=choices[q]
            assert h==saved["prompt_hash"] and not saved["used_bypass"]
            response=json.loads(raw)["response"]
            assert response["model"]=="jev-1.14.0"
            transport=[ranked_ids[q].index(p) for p in saved["display_order"]]
            y=np.zeros(len(SETS))
            probs=response["answers"]["evidence_set"]["probabilities"]
            assert len(probs)==len(SETS) and set(transport)==set(range(10))
            for key,p in probs.items():
                subset=tuple(sorted(transport[int(i)-1] for i in key.split()))
                y[SET_ID[subset]]=p
            chosen=tuple(sorted(ranked_ids[q].index(i) for i in saved["selected_ids"]))
            assert np.isclose(y.sum(),1) and np.all(y>=0) and y[SET_ID[chosen]]==max(y)
            targets[q]=y
    return targets


def fit(x,y):
    center=x.mean(axis=(0,1))
    scale=x.std(axis=(0,1))
    scale[scale<1e-10]=1
    x=(x-center)/scale
    def loss(w):
        pred=x@w
        norm=logsumexp(pred,axis=1,keepdims=True)
        probs=np.exp(pred-norm)
        ce=np.mean(norm[:,0]-(y*pred).sum(axis=1))
        grad=np.einsum("ns,nsf->f",probs-y,x)/len(x)
        return ce+.025*(w@w),grad+.05*w
    opt=minimize(loss,np.zeros(x.shape[2]),jac=True,method="L-BFGS-B",options={"gtol":1e-8,"ftol":1e-12,"maxiter":500})
    assert opt.success and np.max(np.abs(opt.jac))<1e-4
    return dict(weights=opt.x.tolist(),center=center.tolist(),scale=scale.tolist(),loss=float(opt.fun),
                iterations=int(opt.nit),max_abs_gradient=float(np.max(np.abs(opt.jac))))


def select(matrix, model):
    length=len(model["weights"])
    scores=((matrix[:,:length]-model["center"])/model["scale"])@model["weights"]
    return list(SETS[int(scores.argmax())])


def train():
    traces=[r for r in records(HERE.parent/"rerank/scores.jsonl") if r["cohort"]=="dev"]
    models={}
    for ds in ("musique","qasper"):
        matrices=prep(ds,STUDY/"validation",traces)
        maps={r["qid"]:r["paragraph_ids"] for r in traces if r["dataset"]==ds}
        y=teachers(ds,maps)
        order=sorted(y,key=lambda q:hashlib.sha256(("student-shuffle-v1/"+q).encode()).hexdigest())
        assert len(matrices)==len(order)==60 and set(order)==matrices.keys()
        x=np.array([matrices[q] for q in order])
        targets=np.array([y[q] for q in order])
        models[ds]={"full":fit(x,targets),"additive":fit(x[:,:,:6],targets),"shuffled":fit(x,np.roll(targets,1,axis=0))}
    payload=dict(models=models,features=NAMES,training_receipts_sha256=digest(STUDY/"jev/heldout/receipts.sqlite3"),
                 protocol_sha256=digest(HERE/"protocol.md"),code_sha256=digest(Path(__file__)))
    path=HERE/"weights.json"
    body=json.dumps(payload,indent=2,sort_keys=True)+"\n"
    if path.exists():
        assert path.read_text(encoding="utf-8")==body,"Frozen weights differ"
    else:
        path.write_text(body,encoding="utf-8")
    print("Frozen weights",digest(path))


if __name__=="__main__":
    train()
