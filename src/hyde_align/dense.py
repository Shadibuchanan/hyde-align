"""Exact paragraph cosine retrieval, with token-ID inputs to the encoder."""

import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import digest

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def _validate_embedding_matrix(matrix, expected_rows):
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows or matrix.shape[1] == 0:
        raise ValueError("invalid encoder output shape")
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite encoder output")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm window")
    return norms


class SentenceTransformerEncoder:
    """The model boundary: tokenize once and forward exact prepared IDs without truncation."""

    max_seq_length = 256

    def __init__(self, *, model_id, model_revision, model_path=None, model_cache=None, device="cpu", batch_size=32):
        if not re.fullmatch(r"[0-9a-f]{40}", model_revision):
            raise ValueError("model_revision must be a pinned 40-character commit SHA")
        if model_id != MODEL_ID:
            raise ValueError(f"this protocol requires {MODEL_ID}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model_id, self.revision = model_id, model_revision
        self.model_path, self.model_cache = model_path, model_cache
        self.device, self.batch_size = device, batch_size
        self.model = None
        self.metadata = {"implementation": "SentenceTransformer forward on exact token IDs",
                         "requested_device": device, "batch_size": batch_size, "dtype": "float32",
                         "attention": "eager", "allow_tf32": False, "matmul_precision": "highest",
                         "packages": {name: version(name) for name in ("torch", "sentence-transformers", "transformers", "tokenizers", "huggingface-hub", "numpy")}}
        self.runtime = {}

    def ensure_loaded(self):
        if self.model is not None:
            return
        started = perf_counter()
        import torch
        from sentence_transformers import SentenceTransformer

        source = self.model_id
        if self.model_path is not None:
            root = Path(self.model_path).resolve()
            manifest = json.loads((root / "download-manifest.json").read_text(encoding="utf-8"))
            if manifest["model"] != self.model_id or manifest["revision"] != self.revision:
                raise ValueError("local model manifest does not match pinned model/revision")
            required = {"model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
                        "config.json", "modules.json", "sentence_bert_config.json", "config_sentence_transformers.json", "1_Pooling/config.json"}
            if not required.issubset({file["name"] for file in manifest["files"]}):
                raise ValueError("local model manifest lacks required model/tokenizer files")
            for file in manifest["files"]:
                path = (root / file["name"]).resolve()
                if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
                    raise ValueError(f"local model checksum mismatch: {file['name']}")
            source = str(root)
            self.runtime["local_manifest_sha256"] = digest(manifest)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = SentenceTransformer(source, revision=self.revision, device=self.device,
                                         cache_folder=str(self.model_cache) if self.model_cache else None,
                                         local_files_only=self.model_path is not None, trust_remote_code=False,
                                         model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "eager"})
        self.model.eval()
        self.tokenizer = self.model.tokenizer
        if self.model.max_seq_length != self.max_seq_length:
            raise ValueError(f"unexpected encoder sequence limit: {self.model.max_seq_length}")
        self.runtime.update({"model_loading_seconds": perf_counter() - started,
                             "resolved_model_revision": self.revision, "resolved_tokenizer_revision": self.revision,
                             "model_source": source, "device": str(self.model.device),
                             "device_name": torch.cuda.get_device_name(self.model.device) if self.model.device.type == "cuda" else "cpu",
                             "dtype": str(next(self.model.parameters()).dtype), "cuda_version": torch.version.cuda,
                             "torch_num_threads": torch.get_num_threads(), "max_seq_length": self.model.max_seq_length,
                             "special_tokens": self.tokenizer.num_special_tokens_to_add(pair=False),
                             "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()})

    def tokenize(self, text):
        encoded = self.tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        return encoded["input_ids"], encoded["offset_mapping"]

    def add_special_tokens(self, ids):
        return self.tokenizer.build_inputs_with_special_tokens(ids)

    def encode_token_ids(self, sequences):
        import torch

        embeddings = []
        with torch.inference_mode():
            for start in range(0, len(sequences), self.batch_size):
                batch = sequences[start:start + self.batch_size]
                features = self.tokenizer.pad({"input_ids": batch, "attention_mask": [[1] * len(ids) for ids in batch]},
                                              padding=True, return_tensors="pt")
                features = {name: tensor.to(self.model.device) for name, tensor in features.items()}
                embeddings.append(self.model(features)["sentence_embedding"].float().cpu().numpy())
        return np.concatenate(embeddings)


class DenseRetriever:
    def __init__(self, encoder, *, model_id=MODEL_ID, model_revision=MODEL_REVISION, embedding_cache=None):
        self.encoder = encoder
        self.configuration = {"model_id": model_id, "model_revision": model_revision,
                              "tokenizer_revision": model_revision, "content_window_tokens": 220,
                              "window_overlap": 0, "pooling": "normalize(mean(normalize(window vectors)))",
                              "scoring": "exact cosine with float32 vectors", "max_seq_length": encoder.max_seq_length,
                              "encoder": dict(encoder.metadata), "cache_schema": 1}
        self.runtime = {"cache_hits": 0, "encoded_windows": 0,
                        "timings_seconds": {"tokenization": 0.0, "cache_io": 0.0, "encoding": 0.0, "ranking": 0.0}}
        self.metadata = {**self.configuration, "runtime": self.runtime, "windows_artifact": "dense_windows.jsonl"}
        self.cache = Path(embedding_cache) if embedding_cache is not None else None
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.windows = []

    def __call__(self, query):
        texts = [(None, query.question), *((candidate.paragraph_id, candidate.text) for candidate in query.candidates)]
        vectors = self._vectors(query, texts)
        scores = vectors[1:] @ vectors[0]
        return [(candidate.idx, float(score)) for candidate, score in zip(query.candidates, scores)]

    def _vectors(self, query, texts):
        if hasattr(self.encoder, "ensure_loaded"):
            self.encoder.ensure_loaded()
            self.metadata["encoder_runtime"] = self.encoder.runtime
        tokenization_start = perf_counter()
        sequences, groups, keys = [], [], []
        for paragraph_id, text in texts:
            text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
            ids, offsets = self.encoder.tokenize(text)
            if not ids:
                raise ValueError("no content tokens")
            group = []
            step = len(ids) if paragraph_id is None else 220
            for start in range(0, len(ids), step):
                end = min(start + step, len(ids))
                sequence = self.encoder.add_special_tokens(ids[start:end])
                if len(sequence) > self.encoder.max_seq_length:
                    kind = "query" if paragraph_id is None else "window"
                    raise ValueError(f"{kind} exceeds encoder limit: {len(sequence)} > {self.encoder.max_seq_length}")
                group.append(len(sequences))
                sequences.append(sequence)
                keys.append(digest({"configuration": self.configuration, "text_sha256": text_sha256,
                                    "token_start": start, "token_end": end, "input_ids": sequence}))
                self.windows.append({"question_id": query.question_id, "paragraph_id": paragraph_id,
                                     "text_sha256": text_sha256,
                                     "token_start": start, "token_end": end, "content_token_count": len(ids),
                                     "content_token_ids": ids[start:end], "source_offsets": offsets[start:end],
                                     "encoded_length": len(sequence)})
            groups.append(group)
        self.runtime["timings_seconds"]["tokenization"] += perf_counter() - tokenization_start
        cache_start = perf_counter()
        vectors_by_key = {}
        for key in dict.fromkeys(keys):
            path = self.cache / f"{key}.npy" if self.cache is not None else None
            if path is not None and path.exists():
                vectors_by_key[key] = np.load(path, allow_pickle=False)
        self.runtime["cache_hits"] += sum(key in vectors_by_key for key in keys)
        self.runtime["timings_seconds"]["cache_io"] += perf_counter() - cache_start
        missing = dict((key, sequence) for key, sequence in zip(keys, sequences) if key not in vectors_by_key)
        if missing:
            encoding_start = perf_counter()
            encoded = np.asarray(self.encoder.encode_token_ids(list(missing.values())), dtype=np.float32)
            self.runtime["timings_seconds"]["encoding"] += perf_counter() - encoding_start
            _validate_embedding_matrix(encoded, len(missing))
            self.runtime["encoded_windows"] += len(missing)
            vectors_by_key.update(zip(missing, encoded))
            cache_start = perf_counter()
            if self.cache is not None:
                for key in missing:
                    np.save(self.cache / f"{key}.npy", vectors_by_key[key], allow_pickle=False)
            self.runtime["timings_seconds"]["cache_io"] += perf_counter() - cache_start
        ranking_start = perf_counter()
        windows = np.asarray([vectors_by_key[key] for key in keys], dtype=np.float32)
        window_norms = _validate_embedding_matrix(windows, len(sequences))
        windows /= window_norms
        vectors = np.asarray([windows[group].mean(axis=0) for group in groups])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("zero-norm paragraph or query")
        vectors /= norms
        self.runtime["timings_seconds"]["ranking"] += perf_counter() - ranking_start
        return vectors


class HydeRetriever(DenseRetriever):
    def __init__(self, encoder, hyde_path, **kwargs):
        super().__init__(encoder, **kwargs)
        path = Path(hyde_path)
        self.passages = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.passages[row["question_id"]] = row["passages"]
        self.configuration["hyde"] = {
            "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "generation": json.loads(path.with_name("hyde_config.json").read_text(encoding="utf-8")),
            "query_vector": "average the passage vectors and normalize them, without including the question"}
        self.metadata = {**self.configuration, "runtime": self.runtime, "windows_artifact": "hyde_windows.jsonl"}

    def __call__(self, query):
        passages = [p for p in self.passages[query.question_id] if p.strip()] or [query.question]
        texts = [(f"hyde:{query.question_id}:h{i}", p) for i, p in enumerate(passages)]
        texts += [(candidate.paragraph_id, candidate.text) for candidate in query.candidates]
        vectors = self._vectors(query, texts)
        target = vectors[:len(passages)].mean(axis=0)
        target /= np.linalg.norm(target)
        scores = vectors[len(passages):] @ target
        return [(candidate.idx, float(score)) for candidate, score in zip(query.candidates, scores)]
