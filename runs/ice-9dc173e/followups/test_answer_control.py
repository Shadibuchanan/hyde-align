import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('answer_control', Path(__file__).with_name('answer_control.py'))
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)


def write(path, value, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r) for r in value) + '\n' if lines else json.dumps(value), encoding='utf-8')


def fixture(root, dataset='musique'):
    code, _ = control.canonical(root)
    config = dict(benchmark=dataset, run_config_sha256='raw-config', model='google/gemma-3-4b-it',
                  revision='093f9f388b31de276ce2de164bdc2081324b9767', vllm_version='0.10.1.1',
                  prompt=code['PROMPTS'][dataset], schema=code['SCHEMA'], temperature=0,
                  max_tokens=256, max_paragraphs=10, token_budget=4096)
    raw_dir = root / 'runs' / (dataset + '-comparison-7417094')
    filtered_dir = root / 'runs' / ('full-' + dataset + '-filtered-fixture')
    answer_dir = root / 'runs' / (dataset + '-answers')
    raw, filtered, candidates, gold, answers, questions = [], [], [], [], [], []
    for number in range(2):
        qid = 'q' + str(number)
        question = 'Which number ' + str(number) + '?'
        bucket = {i: dict(question_id=qid, idx=i, paragraph_id=qid + ':p' + str(i),
                          text='evidence ' + str(i), title='section', text_sha256=control.sha('evidence ' + str(i))) for i in range(2)}
        ranking = [dict(idx=i, paragraph_id=bucket[i]['paragraph_id']) for i in range(2)]
        base = dict(question_id=qid, method='hyde', config_sha256='raw-config', manifest_sha256='manifest', input_sha256='input')
        raw.append(dict(base, ranking=ranking))
        filtered.append(dict(base, ranking=list(reversed(ranking)) if number == 0 else ranking))
        gold.append(dict(base, gold_support_idxs=[0, 1], **({'gold_sets': [[1], [0]]} if dataset == 'qasper' else {})))
        context, tokens = control.pack(ranking, bucket, config, lambda text: 1)
        answers.append(dict(question_id=qid, question=question, context=context, context_tokens=tokens,
                            answer='wrong', prediction='wrong', insufficient=False, references=['right'],
                            f1=0.0, exact_match=0.0, raw_output='{"answer":"wrong","citations":[],"insufficient":false}',
                            finish_reason='stop', citations=[], invalid_citations=[], prompt_tokens=7, completion_tokens=3, seconds=1))
        candidates.extend(bucket.values())
        questions.append(dict(question_id=qid, question=question))
    write(root / 'runs' / ('full-' + dataset + '-comparison.json'), dict(raw_run='runs/full-raw-missing', filtered_run=str(filtered_dir.relative_to(root))))
    write(answer_dir / 'answer_config.json', config)
    write(answer_dir / 'hyde.jsonl', answers, True)
    for name, rows in [('questions', questions), ('rankings', raw), ('per_question', gold), ('candidates', candidates)]:
        write(raw_dir / (name + '.jsonl'), rows, True)
    write(filtered_dir / 'rankings.jsonl', filtered, True)
    write(filtered_dir / 'per_question.jsonl', gold, True)
    return config


class AnswerControlTests(unittest.TestCase):
    def test_live_flow_reuses_unchanged_repeats_changed_preserves_invalid_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            calls = []
            def fake_api(url, payload=None):
                if url.endswith('/version'):
                    return {'version': '0.10.1.1'}
                if url.endswith('/v1/models'):
                    return {'data': [{'id': 'google/gemma-3-4b-it', 'created': len(calls)}]}
                if url.endswith('/tokenize'):
                    return {'count': 1}
                calls.append(payload)
                raw = '{"answer":"right","citations":["P1"],"insufficient":false}' if len(calls) == 2 else '{"answer":'
                return {'choices': [{'message': {'content': raw}, 'finish_reason': 'stop' if len(calls) == 2 else 'length'}],
                        'usage': {'prompt_tokens': 8, 'completion_tokens': 256}}
            args = ['--root', str(root), '--output', str(root / 'output'), '--datasets', 'musique']
            with patch.object(control, 'api', side_effect=fake_api), contextlib.redirect_stdout(io.StringIO()):
                control.main(args)
                self.assertEqual(len(calls), 4)
                destination = root / 'output/musique/answers.jsonl'
                with destination.open('a') as writer:
                    writer.write('{"interrupted":')
                control.main(args)
                self.assertEqual(len(calls), 4)
            rows = control.read(destination)
            self.assertEqual(len(rows), 6)
            by = {(r['question_id'], r['arm']): r for r in rows}
            self.assertTrue(by['q0', 'raw']['invalid_json'])
            self.assertEqual(by['q0', 'raw']['finish_reason'], 'length')
            self.assertEqual(by['q0', 'raw']['raw_output'], '{"answer":')
            self.assertTrue(by['q0', 'raw']['insufficient'])
            self.assertEqual(by['q1', 'filtered']['origin'], 'saved_raw_exact_context')
            report = json.loads((root / 'output/musique/summary.json').read_text())
            self.assertEqual(report['paired']['filtered_vs_raw']['em_gains'], ['q0'])
            self.assertEqual(report['paired']['filtered_vs_raw']['changed_contexts'], 1)
            self.assertEqual(report['arms']['gold']['stopped_at_max_tokens'], 2)
            self.assertTrue(report['complete'])
            self.assertTrue(all('references' not in payload['messages'][0]['content'] for payload in calls))

    def test_qasper_gold_first_annotation_and_candidate_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, 'qasper')
            code, _ = control.canonical(root)
            _, _, _, plans, _ = control.load_dataset(root, 'qasper', code)
            self.assertEqual(plans[0]['gold_selected_idxs'], [1])
            self.assertEqual(plans[0]['gold_sets'], [[1], [0]])
            path = root / 'runs/qasper-comparison-7417094/candidates.jsonl'
            rows = control.read(path)
            rows[0]['text'] = 'tampered'
            write(path, rows, True)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                control.load_dataset(root, 'qasper', code)

    def test_packing_stops_at_first_overflow_and_scoring_is_canonical(self):
        code, _ = control.canonical(Path('.'))
        config = dict(max_paragraphs=10, token_budget=3)
        candidates = {i: dict(paragraph_id=str(i), title='', text=str(i)) for i in range(3)}
        ranking = [dict(idx=i, paragraph_id=str(i)) for i in range(3)]
        counts = iter([2, 2, 1])
        context, total = control.pack(ranking, candidates, config, lambda text: next(counts))
        self.assertEqual([p['paragraph_id'] for p in context], ['0'])
        self.assertEqual(total, 2)
        self.assertEqual(control.score('The cat!', ['cat', 'a dog'], code), dict(f1=1.0, exact_match=1.0))


if __name__ == '__main__':
    unittest.main()
