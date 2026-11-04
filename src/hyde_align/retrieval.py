"""Inference-only representations and question-local BM25 retrieval."""

from collections import Counter
from dataclasses import dataclass
import math
import re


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
    k1, b, epsilon = 1.5, 0.75, 0.25
    tokenize = lambda text: re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    corpus = [Counter(tokenize(candidate.text)) for candidate in query.candidates]
    if not any(corpus):
        return [(candidate.idx, 0.0) for candidate in sorted(query.candidates, key=lambda candidate: candidate.idx)]
    document_counts = Counter(word for counts in corpus for word in counts)
    idf, total = {}, 0
    for word, count in document_counts.items():
        idf[word] = math.log(len(corpus) - count + 0.5) - math.log(count + 0.5)
        total += idf[word]
    floor = epsilon * (total / len(idf))
    idf = {word: floor if value < 0 else value for word, value in idf.items()}
    lengths = [sum(counts.values()) for counts in corpus]
    average_length = sum(lengths) / len(lengths)
    words = tokenize(query.question)
    scores = []
    for counts, length in zip(corpus, lengths):
        score = 0.0
        for word in words:
            score += idf.get(word, 0) * (counts[word] * (k1 + 1) / (counts[word] + k1 * (1 - b + b * length / average_length)))
        scores.append(score)
    return sorted(((candidate.idx, float(score)) for candidate, score in zip(query.candidates, scores)),
                  key=lambda item: (-item[1], item[0]))


bm25.metadata = {
    "algorithm": "BM25Okapi",
    "k1": 1.5, "b": 0.75, "epsilon": 0.25,
    "idf": "ln(N-df+0.5)-ln(df+0.5); negative IDFs replaced with epsilon * mean raw IDF",
    "tokenizer": "Python Unicode regex [^\\W_]+ after str.lower; punctuation and underscores separate tokens",
    "stemming": False, "stopword_removal": False, "include_titles": False,
    "statistics_scope": "one question's supplied candidate paragraphs", "device": "cpu",
    "zero_token_corpus": "all candidates receive zero scores",
}
