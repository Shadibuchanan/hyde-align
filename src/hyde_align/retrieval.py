"""Inference-only representations and question-local BM25 retrieval."""

from dataclasses import dataclass
from importlib.metadata import version
import re

from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class Candidate:
    idx: int
    paragraph_id: str
    text: str


@dataclass(frozen=True)
class RetrievalInput:
    question_id: str
    question: str
    candidates: tuple[Candidate, ...]


def bm25(query: RetrievalInput) -> list[tuple[int, float]]:
    tokenize = lambda text: re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    corpus = [tokenize(candidate.text) for candidate in query.candidates]
    if not any(corpus):
        return [(candidate.idx, 0.0) for candidate in sorted(query.candidates, key=lambda candidate: candidate.idx)]
    model = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)
    scores = model.get_scores(tokenize(query.question))
    return sorted(((candidate.idx, float(score)) for candidate, score in zip(query.candidates, scores)),
                  key=lambda item: (-item[1], item[0]))


bm25.metadata = {
    "library": "rank-bm25", "version": version("rank-bm25"), "algorithm": "BM25Okapi",
    "k1": 1.5, "b": 0.75, "epsilon": 0.25,
    "idf": "ln(N-df+0.5)-ln(df+0.5); negative IDFs replaced with epsilon * mean raw IDF",
    "tokenizer": "Python Unicode regex [^\\W_]+ after str.lower; punctuation and underscores separate tokens",
    "stemming": False, "stopword_removal": False, "include_titles": False,
    "statistics_scope": "one question's supplied candidate paragraphs", "device": "cpu",
    "zero_token_corpus": "all candidates receive zero scores",
}
