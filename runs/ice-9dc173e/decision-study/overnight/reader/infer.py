"""Execute one frozen, content-verified reader batch on the allocated GPU."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'confirmation'))
from answers import generate
from policy import ac, TRAIN, require


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batch', choices=('dev-all-ten','selectors'))
    parser.add_argument('--url')
    args = parser.parse_args()
    folder = HERE / 'batches' / args.batch
    path = folder/'tasks.jsonl'
    rows = ac.read(path)
    configs = json.loads((folder/'configs.json').read_bytes())
    tasks = {TRAIN['request_key'](r):r for r in rows}
    require(rows and len(tasks) == len(rows), 'Empty or duplicate task batch')
    require(all(ac.sha(r['prompt']) == r['prompt_sha256'] for r in rows), 'Changed prompt contents')
    require(all((c['model'],c['revision'],c['vllm_version'],c['temperature'],c['max_tokens']) == ('google/gemma-3-4b-it',TRAIN['PIN'],'0.10.1.1',0,256) for c in configs.values()), 'Changed reader config')
    if args.url:
        generate(tasks,configs,{'batch':ac.sha(path.read_bytes()),'configs':ac.sha((folder/'configs.json').read_bytes())},folder/'outputs',args.url)
    print(f'{len(rows)} verified prompts',flush=True)

if __name__ == '__main__':
    main()
