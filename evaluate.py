"""Compare retrieval methods

    python evaluate.py
    python evaluate.py --data data/books_sample.csv --queries data/queries.json --per-query

"""
import argparse
import json

from bookfinder import Searcher, load_books
from bookfinder.metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k

CONFIGS = {
    "BM25 (baseline)":      dict(method="bm25"),
    "TF-IDF":               dict(method="tfidf"),
    "BM25 + QE":            dict(method="bm25", expand=True),
    "TF-IDF + QE":          dict(method="tfidf", expand=True),
    "BM25 + rating (a=.2)": dict(method="bm25", alpha=0.2),
    "BM25 + QE + rating":   dict(method="bm25", expand=True, alpha=0.2),
    "BM25 + popularity (g=.2)": dict(method="bm25", gamma=0.2),
}
METRICS = ["P@5", "P@10", "R@10", "NDCG@5", "NDCG@10", "MAP"]


def evaluate(searcher, queries, cfg):
    per_query = {}
    for q in queries:
        qrels = {str(k): v for k, v in q["qrels"].items()}
        ranked = [b.book_id for b, _ in searcher.search(q["text"], k=100, **cfg)]
        per_query[q["id"]] = {
            "P@5": precision_at_k(ranked, qrels, 5),
            "P@10": precision_at_k(ranked, qrels, 10),
            "R@10": recall_at_k(ranked, qrels, 10),
            "NDCG@5": ndcg_at_k(ranked, qrels, 5),
            "NDCG@10": ndcg_at_k(ranked, qrels, 10),
            "MAP": average_precision(ranked, qrels),
        }
    mean = {m: sum(r[m] for r in per_query.values()) / len(per_query) for m in METRICS}
    return mean, per_query


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/books_sample.csv")
    p.add_argument("--queries", default="data/queries.json")
    p.add_argument("--per-query", action="store_true", help="also print NDCG@10 per query")
    p.add_argument("--out", default="results.md")
    a = p.parse_args()

    searcher = Searcher(load_books(a.data))
    queries = json.load(open(a.queries))["queries"]

    header = "| Method | " + " | ".join(METRICS) + " |"
    lines = [header, "|" + "---|" * (len(METRICS) + 1)]
    all_pq = {}
    for name, cfg in CONFIGS.items():
        mean, pq = evaluate(searcher, queries, cfg)
        all_pq[name] = pq
        lines.append(f"| {name} | " + " | ".join(f"{mean[m]:.3f}" for m in METRICS) + " |")

    table = "\n".join(lines)
    print(f"{len(queries)} queries, {len(searcher.books)} books\n")
    print(table)

    if a.per_query:
        print("\nNDCG@10 per query:")
        names = list(CONFIGS)
        print("query".ljust(6) + "".join(n[:14].rjust(16) for n in names))
        for q in queries:
            print(q["id"].ljust(6) + "".join(f"{all_pq[n][q['id']]['NDCG@10']:16.3f}" for n in names))

    with open(a.out, "w") as f:
        f.write(f"# Evaluation results\n\n{len(queries)} queries, {len(searcher.books)} books.\n\n{table}\n")
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
