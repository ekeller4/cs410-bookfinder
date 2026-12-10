"""Command-line search.

Examples:
    python search.py "enemies to lovers fantasy"
    python search.py "haunted house" --method tfidf --expand --alpha 0.2 -k 5
    python search.py --interactive
"""
import argparse
import textwrap

from bookfinder import Searcher, load_books


def show(results):
    if not results:
        print("  No matching books found. Try different words.\n")
        return
    for rank, (book, score) in enumerate(results, 1):
        genres = ", ".join(book.genres[:4])
        print(f"{rank:>2}. {book.title} by {book.author}  [{book.rating:.2f}★, {book.num_ratings:,} ratings]  score={score:.3f}")
        print(f"    {genres}")
        print(textwrap.indent(textwrap.fill(book.description[:220] + ("..." if len(book.description) > 220 else ""), 90), "    "))
        print()


def main():
    p = argparse.ArgumentParser(description="BookFinder: find books from a description of what you want to read.")
    p.add_argument("query", nargs="?", help="what you're in the mood for, e.g. 'cozy fantasy found family'")
    p.add_argument("--data", default="data/books_sample.csv", help="path to the book CSV")
    p.add_argument("--method", choices=["bm25", "tfidf"], default="bm25")
    p.add_argument("--expand", action="store_true", help="use pseudo-relevance-feedback query expansion")
    p.add_argument("--alpha", type=float, default=0.0, help="weight of book rating in final score (0-1)")
    p.add_argument("--popularity", type=float, default=0.0,
                   help="weight of popularity (number of ratings) in final score (0-1)")
    p.add_argument("-k", type=int, default=10, help="number of results")
    p.add_argument("--interactive", "-i", action="store_true", help="keep asking for queries")
    a = p.parse_args()

    searcher = Searcher(load_books(a.data))
    print(f"Loaded {len(searcher.books)} books. Method={a.method} expand={a.expand} "
          f"rating={a.alpha} popularity={a.popularity}\n")

    if a.interactive or not a.query:
        while True:
            try:
                q = input("Search (blank to quit)> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            show(searcher.search(q, a.method, a.k, a.expand, a.alpha, a.popularity))
    else:
        show(searcher.search(a.query, a.method, a.k, a.expand, a.alpha, a.popularity))


if __name__ == "__main__":
    main()