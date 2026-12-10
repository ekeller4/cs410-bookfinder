"""Loading a book dataset from CSV into a common format.

Works with the bundled sample file and with larger Goodreads-style CSVs
(e.g. the Kaggle "Goodreads Best Books Ever" dataset). Column names are
matched loosely, so most book CSVs work without changes.
"""
import ast
import csv
from dataclasses import dataclass, field

from .text import tokenize

# Accepted column names for each field (first match wins, case-insensitive).
COLUMN_ALIASES = {
    "book_id": ["book_id", "bookid", "id", "isbn"],
    "title": ["title", "name", "book_title"],
    "author": ["author", "authors", "author_name"],
    "description": ["description", "desc", "summary", "blurb"],
    "genres": ["genres", "genre", "tags", "shelves", "categories"],
    "rating": ["rating", "average_rating", "avg_rating"],
    "num_ratings": ["num_ratings", "numratings", "ratings_count", "num_rating"],
}

# How many times each field is repeated in the indexed text: a simple way to
# give title/genre matches more weight than a passing word in the description.
FIELD_WEIGHTS = {"title": 2, "author": 1, "genres": 2, "description": 1}


@dataclass
class Book:
    book_id: str
    title: str
    author: str
    description: str
    genres: list[str]
    rating: float
    num_ratings: int
    tokens: list[str] = field(default_factory=list, repr=False)


def _parse_genres(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.startswith("["):                      # Kaggle style: "['Fantasy', 'Romance']"
        try:
            return [str(g).strip() for g in ast.literal_eval(raw)]
        except (ValueError, SyntaxError):
            pass
    sep = "|" if "|" in raw else ","
    return [g.strip() for g in raw.split(sep) if g.strip()]


def _to_float(x, default=0.0):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return default


def load_books(path: str, limit: int | None = None) -> list[Book]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lower = {c.lower().strip(): c for c in reader.fieldnames or []}
        cols = {}
        for key, aliases in COLUMN_ALIASES.items():
            cols[key] = next((lower[a] for a in aliases if a in lower), None)
        if not cols["title"]:
            raise ValueError(f"No title column found in {path}. Columns: {reader.fieldnames}")

        books = []
        for i, row in enumerate(reader):
            get = lambda k: row.get(cols[k], "") if cols[k] else ""
            book = Book(
                book_id=str(get("book_id") or i),
                title=get("title").strip(),
                author=get("author").strip(),
                description=get("description").strip(),
                genres=_parse_genres(get("genres")),
                rating=_to_float(get("rating")),
                num_ratings=int(_to_float(get("num_ratings"))),
            )
            if not book.title:
                continue
            text_fields = {
                "title": book.title,
                "author": book.author,
                "genres": " ".join(book.genres),
                "description": book.description,
            }
            for name, text in text_fields.items():
                book.tokens.extend(tokenize(text) * FIELD_WEIGHTS[name])
            books.append(book)
            if limit and len(books) >= limit:
                break
    return books
