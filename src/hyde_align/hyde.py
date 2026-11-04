import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from .utils import check_config, get, latency, load_selected, post, read_jsonl
GEMMA = 'google/gemma-3-4b-it'
GEMMA_REVISION = '093f9f388b31de276ce2de164bdc2081324b9767'
TEMPLATES = {'musique': 'Please write a passage to answer the question.\nQuestion: {}\nPassage:', 'qasper': 'Please write a scientific paper passage to answer the question.\nQuestion: {}\nPassage:'}

def main(argv=None):
    cli = argparse.ArgumentParser(description='Make HyDE passages with vLLM and cache them so they can be reused.')
    cli.add_argument('--benchmark', required=True, choices=['musique', 'qasper'])
    cli.add_argument('--input', required=True, type=Path)
    cli.add_argument('--manifest', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--url', default='http://127.0.0.1:8000')
    cli.add_argument('--model', default=GEMMA)
    cli.add_argument('--revision', default=GEMMA_REVISION)
    cli.add_argument('--passages', type=int, default=3)
    cli.add_argument('--temperature', type=float, default=0.7)
    cli.add_argument('--max-tokens', type=int, default=256)
    cli.add_argument('--seed', type=int, default=42)
    options = cli.parse_args(argv)
    generation_settings = {'benchmark': options.benchmark, 'model': options.model, 'revision': options.revision, 'vllm_version': get(options.url + '/version')['version'], 'template': TEMPLATES[options.benchmark], 'passages': options.passages, 'temperature': options.temperature, 'top_p': 1.0, 'top_k': -1, 'max_tokens': options.max_tokens, 'seed': options.seed, 'manifest_sha256': hashlib.sha256(options.manifest.read_bytes()).hexdigest()}
    options.output.mkdir(parents=True, exist_ok=True)
    check_config(options.output / 'hyde_config.json', generation_settings)
    cache_file = options.output / 'hyde.jsonl'
    existing_ids = {record['question_id'] for record in read_jsonl(cache_file)}
    with cache_file.open('a', encoding='utf-8') as writer:
        for record in load_selected(options.benchmark, options.input, options.manifest):
            if record['id'] in existing_ids:
                continue
            clock_start = perf_counter()
            completion = post(options.url + '/v1/chat/completions', {'model': options.model, 'messages': [{'role': 'user', 'content': TEMPLATES[options.benchmark].format(record['question'])}], 'n': options.passages, 'temperature': options.temperature, 'top_p': 1.0, 'top_k': -1, 'max_tokens': options.max_tokens, 'seed': options.seed})
            generations = sorted(completion['choices'], key=lambda choice: choice['index'])
            writer.write(json.dumps({'question_id': record['id'], 'question': record['question'], 'passages': [choice['message']['content'].strip() for choice in generations], 'finish_reasons': [choice['finish_reason'] for choice in generations], 'prompt_tokens': completion['usage']['prompt_tokens'], 'completion_tokens': completion['usage']['completion_tokens'], 'seconds': perf_counter() - clock_start}, ensure_ascii=False) + '\n')
            writer.flush()
    saved_rows = read_jsonl(cache_file)
    report = {'questions': len(saved_rows), 'passages': sum((len(record['passages']) for record in saved_rows)), 'stopped_at_max_tokens': sum((reason == 'length' for record in saved_rows for reason in record['finish_reasons'])), 'duplicate_passages': sum((len(record['passages']) - len(set(record['passages'])) for record in saved_rows)), 'prompt_tokens': sum((record['prompt_tokens'] for record in saved_rows)), 'completion_tokens': sum((record['completion_tokens'] for record in saved_rows)), **latency((record['seconds'] for record in saved_rows))}
    (options.output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
