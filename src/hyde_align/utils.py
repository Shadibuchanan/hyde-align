import json
import math
import statistics
import urllib.request
from pathlib import Path
from . import data, qasper

def post(url, body, headers=None, timeout=600):
    headers = {'Content-Type': 'application/json', 'User-Agent': 'hyde-align', **(headers or {})}
    http_request = urllib.request.Request(url, json.dumps(body).encode('utf-8'), headers)
    with urllib.request.urlopen(http_request, timeout=timeout) as http_response:
        return json.loads(http_response.read())

def get(url, headers=None):
    http_request = urllib.request.Request(url, headers={'User-Agent': 'hyde-align', **(headers or {})})
    with urllib.request.urlopen(http_request, timeout=60) as http_response:
        return json.loads(http_response.read())

def load_selected(benchmark, input_path, manifest_path):
    frozen_manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    available_records, _ = qasper.load_records(input_path) if benchmark == 'qasper' else data.load_records(input_path)
    record_index = {row['id']: row for row in available_records}
    return [record_index[question_id] for question_id in frozen_manifest['selected_ids']]

def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def check_config(path, config):
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != config:
        raise SystemExit(f'{path} already has results from different settings; use another output folder')
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')

def latency(seconds):
    seconds = sorted(seconds)
    return {'calls': len(seconds), 'total_seconds': sum(seconds), 'median_seconds': statistics.median(seconds), 'p95_seconds': seconds[math.ceil(0.95 * len(seconds)) - 1]}
