"""Ranking evaluation metrics. `ranked` is a list of book ids in rank order;
`qrels` maps book id -> graded relevance (0 = not, 1 = somewhat, 2 = very)."""
import math


def precision_at_k(ranked, qrels, k):
    return sum(1 for b in ranked[:k] if qrels.get(b, 0) > 0) / k


def recall_at_k(ranked, qrels, k):
    rel = sum(1 for g in qrels.values() if g > 0)
    return sum(1 for b in ranked[:k] if qrels.get(b, 0) > 0) / rel if rel else 0.0


def dcg_at_k(gains, k):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked, qrels, k):
    ideal = dcg_at_k(sorted(qrels.values(), reverse=True), k)
    return dcg_at_k([qrels.get(b, 0) for b in ranked], k) / ideal if ideal else 0.0


def average_precision(ranked, qrels):
    rel = sum(1 for g in qrels.values() if g > 0)
    hits, total = 0, 0.0
    for i, b in enumerate(ranked, 1):
        if qrels.get(b, 0) > 0:
            hits += 1
            total += hits / i
    return total / rel if rel else 0.0
