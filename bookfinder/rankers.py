"""Retrieval models: BM25, TF-IDF (cosine), pseudo-relevance-feedback query
expansion, and adding weight to book popularity"""
import math
from collections import Counter, defaultdict

from .data import Book
from .text import tokenize


class InvertedIndex:
    """term -> list of (doc_id, term_frequency), plus collection statistics."""

    def __init__(self, books: list[Book]):
        self.books = books
        self.N = len(books)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = []
        self.doc_tf: list[Counter] = []
        for d, book in enumerate(books):
            tf = Counter(book.tokens)
            self.doc_tf.append(tf)
            self.doc_len.append(len(book.tokens))
            for term, c in tf.items():
                self.postings[term].append((d, c))
        self.avgdl = sum(self.doc_len) / max(self.N, 1)
        self.df = {t: len(p) for t, p in self.postings.items()}


class BM25:
    name = "bm25"

    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75):
        self.ix, self.k1, self.b = index, k1, b

    def idf(self, term):
        df = self.ix.df.get(term, 0)
        return math.log(1 + (self.ix.N - df + 0.5) / (df + 0.5))

    def score(self, query: dict[str, float]) -> dict[int, float]:
        scores = defaultdict(float)
        for term, qw in query.items():
            idf = self.idf(term)
            for d, tf in self.ix.postings.get(term, []):
                norm = self.k1 * (1 - self.b + self.b * self.ix.doc_len[d] / self.ix.avgdl)
                scores[d] += qw * idf * tf * (self.k1 + 1) / (tf + norm)
        return scores


class TFIDF:
    """Vector space model: log-scaled TF x IDF weights, cosine similarity."""
    name = "tfidf"

    def __init__(self, index: InvertedIndex):
        self.ix = index
        self.doc_norm = [0.0] * index.N
        for d, tf in enumerate(index.doc_tf):
            self.doc_norm[d] = math.sqrt(sum((self._w(c) * self.idf(t)) ** 2 for t, c in tf.items())) or 1.0

    def idf(self, term):
        df = self.ix.df.get(term, 0)
        return math.log(self.ix.N / df) if df else 0.0

    @staticmethod
    def _w(tf):
        return 1 + math.log(tf) if tf > 0 else 0.0

    def score(self, query: dict[str, float]) -> dict[int, float]:
        scores = defaultdict(float)
        q_norm = math.sqrt(sum((w * self.idf(t)) ** 2 for t, w in query.items())) or 1.0
        for term, qw in query.items():
            idf = self.idf(term)
            for d, tf in self.ix.postings.get(term, []):
                scores[d] += (qw * idf) * (self._w(tf) * idf)
        return {d: s / (self.doc_norm[d] * q_norm) for d, s in scores.items()}


def expand_query(query: dict[str, float], base, fb_docs: int = 5, fb_terms: int = 10,
                 beta: float = 0.5) -> dict[str, float]:
    """Pseudo-relevance feedback: assume the top `fb_docs` results are
    relevant, take their highest TF-IDF terms, and add them to the query with
    weight `beta`"""
    ix = base.ix
    first = sorted(base.score(query).items(), key=lambda x: -x[1])[:fb_docs]
    term_w = defaultdict(float)
    for d, _ in first:
        length = ix.doc_len[d] or 1
        for t, c in ix.doc_tf[d].items():
            df = ix.df[t]
            if df < 2 or t in query:          # skip terms unique to one book, and existing terms
                continue
            term_w[t] += (c / length) * math.log(ix.N / df)
    top = sorted(term_w.items(), key=lambda x: -x[1])[:fb_terms]
    expanded = dict(query)
    if top:
        max_w = top[0][1]
        for t, w in top:
            expanded[t] = beta * w / max_w
    return expanded


class Searcher:
    """Ties it together: method choice, optional query expansion, optional
    rating blend.

    final = (1 - alpha - gamma) * normalized_text_score
            + alpha * normalized_rating        (quality: how much readers liked it)
            + gamma * normalized_popularity    (popularity: how many people read it)
    """

    def __init__(self, books: list[Book]):
        self.books = books
        self.index = InvertedIndex(books)
        self.models = {"bm25": BM25(self.index), "tfidf": TFIDF(self.index)}
        self._prepare_ratings()

    def _prepare_ratings(self, m: int | None = None):
        rated = [b for b in self.books if b.num_ratings > 0]
        total = sum(b.num_ratings for b in rated) or 1
        C = sum(b.rating * b.num_ratings for b in rated) / total if rated else 0.0
        if m is None:   # prior strength: median number of ratings
            counts = sorted(b.num_ratings for b in rated) or [1]
            m = counts[len(counts) // 2]
        bayes = [(b.num_ratings * b.rating + m * C) / (b.num_ratings + m) if b.num_ratings else C
                 for b in self.books]
        lo, hi = min(bayes), max(bayes)
        self.rating_score = [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in bayes]
        pop = [math.log1p(b.num_ratings) for b in self.books]
        lo, hi = min(pop, default=0), max(pop, default=0)
        self.popularity_score = [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in pop]

    def search(self, query_text: str, method: str = "bm25", k: int = 10,
               expand: bool = False, alpha: float = 0.0, gamma: float = 0.0):
        """alpha = weight on rating, gamma = weight on popularity (alpha + gamma <= 1)."""
        if alpha < 0 or gamma < 0 or alpha + gamma > 1:
            raise ValueError("alpha and gamma must be >= 0 and add up to at most 1")
        terms = tokenize(query_text)
        if not terms:
            return []
        query = dict(Counter(terms))
        model = self.models[method]
        if expand:
            query = expand_query(query, model)
        scores = model.score(query)
        if not scores:
            return []
        if alpha > 0 or gamma > 0:
            top = max(scores.values()) or 1.0
            scores = {d: (1 - alpha - gamma) * s / top
                         + alpha * self.rating_score[d]
                         + gamma * self.popularity_score[d]
                      for d, s in scores.items()}
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.books[d], s) for d, s in ranked]
