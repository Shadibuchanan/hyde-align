"""Verify the official dense encoder and restore the original ranking code."""
import hashlib
import json
import shutil
import subprocess
from urllib.request import urlopen
from cohort import HERE, STUDY, PIN, digest

REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODEL='sentence-transformers/all-MiniLM-L6-v2'
FILES={'onnx/model.onnx':(90405214,'6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452'),
       'tokenizer.json':(466247,'cb202bfe2e3c98645018a6d12f182a434c9d3e02')}

def verify(path,n,key):
    if path.stat().st_size!=n:return False
    if len(key)==64:return digest(path)==key
    return hashlib.sha1(b'blob '+str(n).encode()+bytes(1)+path.read_bytes()).hexdigest()==key

def fetch():
    d=HERE/'model'
    d.mkdir(exist_ok=True)
    for name,(n,key) in FILES.items():
        target=d/name.split('/')[-1]
        if target.exists() and verify(target,n,key):continue
        tmp=target.with_suffix('.download')
        with urlopen(f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}',timeout=120) as source,tmp.open('wb') as dest:
            shutil.copyfileobj(source,dest)
        if not verify(tmp,n,key):raise ValueError(f'Wrong pinned artifact {name}')
        tmp.replace(target)
    pins=json.loads((STUDY/'validation/frozen.json').read_bytes())['sha256_source_code']
    for name in ('__init__','data','qasper','retrieval','dense'):
        p=f'src/hyde_align/{name}.py'
        blob=subprocess.check_output(['git','show',f'{PIN}:{p}'],cwd=HERE)
        if hashlib.sha256(blob).hexdigest()!=pins[p]:raise ValueError(f'Wrong source {p}')
        dst=HERE/'pinned'/p
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(blob)

if __name__=='__main__':
    fetch()
    print('Verified pinned MiniLM model and tokenizer and original ranking source.')
