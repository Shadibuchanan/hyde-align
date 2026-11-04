import argparse
import hashlib
import json
from pathlib import Path
from . import data, qasper

def main(argv=None):
    cli = argparse.ArgumentParser(description='Save a fixed question list for evaluation without running retrieval.')
    cli.add_argument('--benchmark', required=True, choices=['musique', 'qasper'])
    cli.add_argument('--input', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path, help='new folder where manifest.json and audit.json will go')
    cli.add_argument('--seed', type=int, default=42)
    cli.add_argument('--size', type=int, default=500)
    options = cli.parse_args(argv)
    if options.benchmark == 'qasper':
        questions, screening = qasper.load_records(options.input)
        frozen_ids = qasper.freeze_manifest(questions, qasper.source_identity(options.input), options.seed, options.size)
    else:
        questions, screening = data.load_records(options.input)
        source_details = {'release': 'MuSiQue-Ans v1.0', 'split': options.input.stem.split('_')[-1], 'filename': options.input.name, 'download_url': f'https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/763b65f844118a148e92bb88e7de5cb191b4c5dc/{options.input.name}', 'source_kind': 'unofficial_original_format_mirror', 'sha256': hashlib.sha256(options.input.read_bytes()).hexdigest()}
        portion = options.size // 3
        frozen_ids = data.freeze_manifest(questions, source_details, options.seed, {2: options.size - 2 * portion, 3: portion, 4: portion})
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / 'manifest.json').write_text(json.dumps(frozen_ids, indent=2), encoding='utf-8')
    (options.output / 'audit.json').write_text(json.dumps(screening, indent=2), encoding='utf-8')
    print(options.output, len(frozen_ids['selected_ids']))
if __name__ == '__main__':
    main()
