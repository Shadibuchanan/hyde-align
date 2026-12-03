import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

spec = importlib.util.spec_from_file_location('openai_stage_a', Path(__file__).with_name('openai_stage_a.py'))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


def response(scores=None):
    return {'model': stage.MODEL, 'choices': [{'finish_reason': 'stop', 'message': {
        'content': json.dumps(scores or dict.fromkeys(stage.CHECKS, 1)), 'refusal': None}}],
        'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120}}


class StageAFixtures(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.output = self.root / 'output'
        self.rows = [{'question_id': 'q1', 'question': 'Who won in 2020?',
                      'passages': ['good', 'violation', 'borderline', 'address-only', '']},
                     {'question_id': 'q2', 'question': 'Other?', 'passages': ['violation']}]
        stage.atomic_write(self.source / 'hyde.jsonl', self.rows, jsonl=True)
        stage.atomic_write(self.source / 'hyde_config.json', {'benchmark': 'musique', 'seed': 42})
        self.argv = ['--hyde', str(self.source), '--output', str(self.output), '--workers', '2']

    def fake_open(self, request, timeout):
        data = json.loads(request.data)
        self.assertEqual(data['model'], stage.MODEL)
        self.assertTrue(data['response_format']['json_schema']['strict'])
        pair = json.loads(data['messages'][1]['content'])
        self.assertEqual(set(pair), {'question', 'passage'})
        scores = dict.fromkeys(stage.CHECKS, 1)
        if pair['passage'] == 'violation':
            scores['restrictions'] = 0.3
        elif pair['passage'] == 'borderline':
            scores['conditions'] = 0.5
        elif pair['passage'] == 'address-only':
            scores['addresses'] = 0
            scores['entities'] = 0.7
        return io.BytesIO(stage.encoded(response(scores)))

    def execute(self, side_effect=None):
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'fixture-only-key'}), \
             patch.object(stage.urllib.request, 'urlopen', side_effect=side_effect or self.fake_open) as mocked, \
             contextlib.redirect_stdout(io.StringIO()):
            stage.main(self.argv)
        return mocked

    def test_decisions_usage_fallback_and_resume(self):
        self.assertEqual(self.execute().call_count, 5)
        filtered = stage.read_jsonl(self.output / 'hyde.jsonl')
        self.assertEqual(filtered[0]['passages'], ['good', 'borderline', 'address-only'])
        self.assertEqual(filtered[1]['passages'], [])
        outcomes = stage.read_jsonl(self.output / 'decisions.jsonl')
        self.assertEqual([row['decision'] for row in outcomes],
                         ['kept', 'dropped', 'kept_uncertain', 'kept', 'skipped_empty', 'dropped'])
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertTrue(summary['complete'])
        self.assertEqual(summary['input_tokens'], 500)
        self.assertEqual(summary['output_tokens'], 100)
        self.assertEqual(summary['questions_using_question_fallback'], 1)
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(stage.urllib.request, 'urlopen', side_effect=AssertionError('No network on resume')) as mocked, contextlib.redirect_stdout(io.StringIO()):
                stage.main(self.argv)
            self.assertEqual(mocked.call_count, 0)
        for path in self.output.iterdir():
            self.assertNotIn('fixture-only-key', path.read_text())

    def test_changed_source_and_corrupt_cache_fail(self):
        self.execute()
        history = self.output / 'judgments.jsonl'
        cache = stage.read_jsonl(history)
        cache[0]['response']['usage']['prompt_tokens'] = 999
        stage.atomic_write(history, cache, jsonl=True)
        with self.assertRaises(SystemExit):
            self.execute()
        self.rows[0]['question'] = 'Changed?'
        stage.atomic_write(self.source / 'hyde.jsonl', self.rows, jsonl=True)
        with self.assertRaises(SystemExit):
            self.execute()

    def test_permanent_api_error_stops_and_resume_completes(self):
        def permanent(request, timeout):
            raise urllib.error.HTTPError(stage.URL, 401, 'Unauthorized', {}, None)
        with self.assertRaises(SystemExit):
            self.execute(permanent)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertFalse(summary['complete'])
        self.assertFalse((self.output / 'hyde.jsonl').exists())
        self.assertLessEqual(len(summary['errors']), 2)
        self.execute()
        self.assertTrue(json.loads((self.output / 'summary.json').read_text())['complete'])

    def test_partial_success_is_cached_and_not_repeated(self):
        def partial(request, timeout):
            if json.loads(json.loads(request.data)['messages'][1]['content'])['passage'] == 'violation':
                raise urllib.error.HTTPError(stage.URL, 403, 'Forbidden', {}, None)
            return self.fake_open(request, timeout)
        with self.assertRaises(SystemExit):
            self.execute(partial)
        saved = len(stage.read_jsonl(self.output / 'judgments.jsonl'))
        self.assertGreaterEqual(saved, 1)
        self.assertEqual(self.execute().call_count, 5 - saved)

    def test_retry_and_invalid_structured_responses(self):
        job = {'question_id': 'x', 'passage_index': 0, 'question': '?', 'passage': 'p'}
        with patch.object(stage.urllib.request, 'urlopen', side_effect=[
            urllib.error.HTTPError(stage.URL, 429, 'Rate limited', {}, None),
            io.BytesIO(stage.encoded(response()))]), patch.object(stage.time, 'sleep'):
            self.assertEqual(stage.judge(job, 'fixture-key', 2)['attempts'], 2)
        malformed = []
        for value in [True, -0.1, 1.1, float('nan')]:
            scores = dict.fromkeys(stage.CHECKS, 1)
            scores['entities'] = value
            malformed.append(response(scores))
        truncated = response()
        truncated['choices'][0]['finish_reason'] = 'length'
        malformed.append(truncated)
        refusal = response()
        refusal['choices'][0]['message']['refusal'] = 'Cannot evaluate'
        malformed.append(refusal)
        extra = dict.fromkeys(stage.CHECKS, 1)
        extra['extra'] = 1
        malformed.append(response(extra))
        for value in malformed:
            with self.subTest(value=value), self.assertRaises(ValueError):
                stage.parse_response(value)

    def test_cli_dry_run_and_missing_key(self):
        environment = {key: value for key, value in os.environ.items() if key != 'OPENAI_API_KEY'}
        command = [os.sys.executable, str(Path(stage.__file__)), *self.argv]
        dry = subprocess.run(command + ['--dry-run'], env=environment, capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertEqual(json.loads(dry.stdout)['api_calls'], 0)
        self.assertFalse(self.output.exists())
        missing = subprocess.run(command, env=environment, capture_output=True, text=True)
        self.assertEqual(missing.returncode, 1)
        self.assertIn('OPENAI_API_KEY', missing.stderr)
        self.assertFalse((self.output / '.stage_a.lock').exists())

    def test_duplicate_cache_partial_line_and_writer_lock_fail(self):
        self.execute()
        history = self.output / 'judgments.jsonl'
        original = history.read_bytes()
        history.write_bytes(original + original.splitlines()[0] + b'\n')
        with self.assertRaises(SystemExit):
            self.execute()
        history.write_bytes(original + b'{"question_id":')
        with self.assertRaises(SystemExit):
            self.execute()
        history.write_bytes(original)
        (self.output / '.stage_a.lock').touch()
        with self.assertRaises(SystemExit):
            self.execute()

    def test_all_empty_passages_need_no_api(self):
        stage.atomic_write(self.source / 'hyde.jsonl', [{'question_id': 1, 'question': '?', 'passages': ['', '  ']}], jsonl=True)
        with patch.dict(os.environ, {}, clear=True), patch.object(stage.urllib.request, 'urlopen', side_effect=AssertionError('Unexpected request')), contextlib.redirect_stdout(io.StringIO()):
            stage.main(self.argv)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertTrue(summary['complete'])
        self.assertEqual(summary['questions_using_question_fallback'], 1)


if __name__ == '__main__':
    unittest.main()
