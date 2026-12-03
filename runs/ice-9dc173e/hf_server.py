"""GPU-only, run-local replacement for the four milestone generation endpoints."""

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
import json
import math
from pathlib import Path
import threading
import time

MODEL = 'google/gemma-3-4b-it'
REVISION = '093f9f388b31de276ce2de164bdc2081324b9767'
ENGINE = 'transformers/4.55.4+xgrammar/0.1.21'
MAX_BODY = 2 * 1024 * 1024


@dataclass(frozen=True)
class GenerationRequest:
    messages: list
    max_tokens: int
    temperature: float
    seed: int
    continue_final_message: bool
    add_generation_prompt: bool
    schema: dict | None

    @classmethod
    def parse(cls, body):
        allowed = {'model', 'messages', 'max_tokens', 'temperature', 'seed', 'top_p',
                   'top_k', 'continue_final_message', 'add_generation_prompt', 'response_format'}
        if set(body) - allowed:
            raise ValueError(f'Unsupported request fields: {sorted(set(body) - allowed)}')
        if body.get('model', MODEL) != MODEL:
            raise ValueError('Only the pinned Gemma model is available')
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a nonempty list')
        for message in messages:
            if (not isinstance(message, dict) or set(message) != {'role', 'content'}
                    or message['role'] not in {'user', 'assistant', 'system'}
                    or not isinstance(message['content'], str)):
                raise ValueError('Only text role/content messages are supported')
        maximum = body.get('max_tokens', 256)
        seed = body.get('seed', 42)
        temperature = body.get('temperature', 1.0)
        if type(maximum) is not int or maximum <= 0:
            raise ValueError('max_tokens must be a positive integer')
        if type(seed) is not int or not 0 <= seed < 2 ** 32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        if (type(temperature) not in (int, float) or not math.isfinite(temperature)
                or temperature < 0):
            raise ValueError('temperature must be finite and nonnegative')
        if body.get('top_p', 1.0) != 1.0 or body.get('top_k', -1) not in (-1, 0):
            raise ValueError('Only untruncated top_p=1 and top_k=-1/0 are supported')
        continuation = body.get('continue_final_message', False)
        prompt = body.get('add_generation_prompt', not continuation)
        if type(continuation) is not bool or type(prompt) is not bool:
            raise ValueError('Chat template flags must be booleans')
        if continuation and (prompt or messages[-1]['role'] != 'assistant'):
            raise ValueError('Continuation requires a final assistant and no generation prompt')
        response_format = body.get('response_format')
        schema = None
        if response_format is not None:
            if not isinstance(response_format, dict) or response_format.get('type') != 'json_schema':
                raise ValueError('Only json_schema response_format is supported')
            schema = response_format.get('json_schema', {}).get('schema')
            if not isinstance(schema, dict) or continuation:
                raise ValueError('JSON schema must be an object, without assistant continuation')
        return cls(messages, maximum, float(temperature), seed, continuation, prompt, schema)


def completion_usage(tokens, eos_ids, max_tokens):
    """Count sampled EOS as a completion token; never count padding beyond it."""
    for index, token in enumerate(tokens):
        if token in eos_ids:
            if index != len(tokens) - 1:
                raise RuntimeError('Single-sequence output contains tokens after EOS')
            return index + 1, 'stop'
    if len(tokens) != max_tokens:
        raise RuntimeError('Generation ended without EOS before max_tokens')
    return len(tokens), 'length'


def check_context(prompt_tokens, max_tokens, limit):
    if prompt_tokens + max_tokens > limit:
        raise ValueError(f'Context limit {limit} exceeded by {prompt_tokens} prompt + '
                         f'{max_tokens} requested completion tokens; no truncation was applied')


class Engine:
    def __init__(self, max_model_len):
        import torch
        import transformers
        import xgrammar as xgr
        from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
        from xgrammar.contrib.hf import LogitsProcessor

        if transformers.__version__ != '4.55.4' or version('xgrammar') != '0.1.21':
            raise RuntimeError('Requires transformers==4.55.4 and xgrammar==0.1.21')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A CUDA GPU supporting bfloat16 is required')
        self.torch = torch
        self.processor = LogitsProcessor
        self.lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
            device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
        if any(parameter.device.type != 'cuda' for parameter in self.model.parameters()):
            raise RuntimeError('Model parameters must all reside on CUDA')
        self.max_model_len = min(max_model_len, self.model.config.text_config.max_position_embeddings)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
        info = xgr.TokenizerInfo.from_huggingface(
            self.tokenizer, vocab_size=self.model.config.text_config.vocab_size,
            stop_token_ids=self.eos_ids)
        self.compiler = xgr.GrammarCompiler(info, max_threads=2, cache_limit_bytes=64 * 1024 ** 2)
        self.metadata = {
            'version': ENGINE, 'engine': 'huggingface-transformers',
            'transformers_version': transformers.__version__, 'xgrammar_version': version('xgrammar'),
            'torch_version': torch.__version__, 'model': MODEL, 'revision': REVISION,
            'dtype': 'bfloat16', 'device': 'cuda:0', 'gpu': torch.cuda.get_device_name(0),
            'attention': 'sdpa', 'max_model_len': self.max_model_len,
            'eos_token_ids': self.eos_ids, 'concurrency': 1,
            'input_overflow': 'reject_without_truncation', 'grammar_any_whitespace': False,
            'completion_token_count_includes_eos': True,
            'defaults': {'max_tokens': 256, 'temperature': 1.0, 'seed': 42},
            'sampling': {'top_p': 1.0, 'top_k': 0, 'repetition_penalty': 1.0,
                         'num_beams': 1, 'num_return_sequences': 1},
        }

    def tokenize(self, body):
        if set(body) - {'model', 'prompt', 'add_special_tokens'}:
            raise ValueError('Unsupported tokenize field')
        if body.get('model', MODEL) != MODEL or not isinstance(body.get('prompt'), str):
            raise ValueError('Expected pinned model and a text prompt')
        special = body.get('add_special_tokens', True)
        if type(special) is not bool:
            raise ValueError('add_special_tokens must be boolean')
        with self.lock:
            tokens = self.tokenizer.encode(body['prompt'], add_special_tokens=special)
        return {'count': len(tokens)}

    def complete(self, body):
        from transformers import GenerationConfig

        request = GenerationRequest.parse(body)
        with self.lock:
            inputs = self.tokenizer.apply_chat_template(
                request.messages, tokenize=True, return_dict=True, return_tensors='pt',
                continue_final_message=request.continue_final_message,
                add_generation_prompt=request.add_generation_prompt)
            prompt_tokens = inputs['input_ids'].shape[-1]
            check_context(prompt_tokens, request.max_tokens, self.max_model_len)
            processors = []
            if request.schema is not None:
                grammar = self.compiler.compile_json_schema(request.schema, any_whitespace=False)
                processors.append(self.processor(grammar))
            inputs = {name: value.to('cuda:0') for name, value in inputs.items()}
            settings = dict(max_new_tokens=request.max_tokens,
                            do_sample=request.temperature > 0, top_k=0, top_p=1.0,
                            repetition_penalty=1.0, num_beams=1, num_return_sequences=1,
                            eos_token_id=self.eos_ids, pad_token_id=self.tokenizer.pad_token_id,
                            use_cache=True)
            if request.temperature > 0:
                settings['temperature'] = request.temperature
            self.torch.manual_seed(request.seed)
            self.torch.cuda.manual_seed_all(request.seed)
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=GenerationConfig(**settings),
                                             logits_processor=processors)
            tokens = output[0, prompt_tokens:].tolist()
            count, finish = completion_usage(tokens, self.eos_ids, request.max_tokens)
            content = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return {
            'id': f'hf-{time.time_ns()}', 'object': 'chat.completion', 'model': MODEL,
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                         'finish_reason': finish}],
            'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': count,
                      'total_tokens': prompt_tokens + count},
            'generation_metadata': {**self.metadata, 'seed': request.seed,
                                    'temperature': request.temperature,
                                    'max_tokens': request.max_tokens,
                                    'continue_final_message': request.continue_final_message,
                                    'add_generation_prompt': request.add_generation_prompt,
                                    'json_schema': request.schema},
        }


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, address, engine):
        self.engine = engine
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(address, Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(600)
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, value):
        payload = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == '/health':
            self.reply(200, {'status': 'ok', 'engine': ENGINE})
        elif self.path == '/version':
            self.reply(200, self.server.engine.metadata)
        else:
            self.reply(404, {'error': 'Unknown endpoint'})

    def do_POST(self):
        if self.path not in ('/tokenize', '/v1/chat/completions'):
            self.reply(404, {'error': 'Unknown endpoint'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BODY:
                raise ValueError(f'Content-Length must be between 1 and {MAX_BODY}')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('Request body must be a JSON object')
            operation = self.server.engine.tokenize if self.path == '/tokenize' else self.server.engine.complete
            self.reply(200, operation(body))
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            self.reply(400, {'error': str(error)})
        except Exception as error:
            import traceback
            traceback.print_exc()
            self.reply(500, {'error': f'{type(error).__name__}: {error}'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--metadata', type=Path)
    options = parser.parse_args()
    if options.max_model_len <= 0:
        parser.error('--max-model-len must be positive')
    engine = Engine(options.max_model_len)
    if options.metadata:
        options.metadata.write_text(json.dumps(engine.metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(engine.metadata), flush=True)
    with Server(('127.0.0.1', options.port), engine) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
