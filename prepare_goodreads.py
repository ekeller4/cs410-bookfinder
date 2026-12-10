"""

Parse goodreads dataset

Usage:
    python prepare_goodreads.py                          # downloads via kagglehub
    python prepare_goodreads.py --input /path/to/folder  # already downloaded
    python prepare_goodreads.py --min-ratings 1000 --max-books 20000
"""
import argparse
import csv
import glob
import html
import os
import re
import sys

csv.field_size_limit(sys.maxsize)

TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
ENGLISH = {"", "eng", "en-us", "en-gb", "en-ca", "en", "english"}


def clean_text(s):
    s = TAG_RE.sub(" ", s or "")
    return SPACE_RE.sub(" ", html.unescape(s)).strip()


def parse_count(s):
    """'total:12345' -> 12345"""
    digits = re.sub(r"[^0-9]", "", str(s or "").split(":")[-1])
    return int(digits) if digits else 0


def norm_key(title, author):
    title = re.sub(r"\s*\(.*?\)\s*$", "", title.lower())   # drop "(Series, #1)"
    return re.sub(r"[^a-z0-9]", "", title), re.sub(r"[^a-z0-9]", "", author.lower())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", help="folder with the downloaded CSVs (default: download with kagglehub)")
    p.add_argument("--output", default="data/goodreads_books.csv")
    p.add_argument("--min-ratings", type=int, default=500)
    p.add_argument("--max-books", type=int, default=20000,
                   help="cap on books kept (the pure-Python index is comfortable up to ~50k)")
    p.add_argument("--min-desc-chars", type=int, default=100)
    a = p.parse_args()

    folder = a.input
    if not folder:
        import kagglehub
        folder = kagglehub.dataset_download("bahramjannesarr/goodreads-book-datasets-10m")
        print("Downloaded to:", folder)

    files = sorted(glob.glob(os.path.join(folder, "**", "book*.csv"), recursive=True))
    if not files:
        sys.exit(f"No book*.csv files found under {folder}")

    best = {}
    seen = kept = 0
    for path in files:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            cols = {c.lower(): c for c in reader.fieldnames or []}
            if "description" not in cols:
                print(f"  skip {os.path.basename(path)}: no Description column")
                continue
            n_file = 0
            for row in reader:
                seen += 1
                g = lambda k: (row.get(cols.get(k, ""), "") or "").strip()
                desc = clean_text(g("description"))
                if len(desc) < a.min_desc_chars:
                    continue
                if g("language").lower() not in ENGLISH:
                    continue
                n = parse_count(g("ratingdisttotal")) if "ratingdisttotal" in cols else 0
                if n < a.min_ratings:
                    continue
                title, author = clean_text(g("name")), clean_text(g("authors"))
                if not title:
                    continue
                key = norm_key(title, author)
                if key not in best or n > best[key]["num_ratings"]:
                    best[key] = dict(book_id=g("id"), title=title, author=author, genres="",
                                     rating=g("rating"), num_ratings=n, description=desc)
                n_file += 1
            kept += n_file
            print(f"  {os.path.basename(path)}: {n_file} rows passed filters")

    books = sorted(best.values(), key=lambda r: -r["num_ratings"])[: a.max_books]
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["book_id", "title", "author", "genres", "rating", "num_ratings", "description"])
        w.writeheader()
        w.writerows(books)
    print(f"\nScanned {seen:,} rows, {kept:,} passed filters, {len(best):,} unique books.")
    print(f"Wrote {len(books):,} books to {a.output}")


if __name__ == "__main__":
    main()
