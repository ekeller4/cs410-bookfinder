# BookFinder: Text Retrieval for Book Recommendations

CS410 Fall 2026  
Author: Emily Keller  
NetID: ekeller4  

BookFinder helps readers find their next book by describing what they want in their own words: a genre, a trop, a theme, or the plot of a book they enjoyed. It ranks books by how well the query matches each book's title, genres + descriptions, and can opt to include reader ratings. It compares several retrieval methods, with **BM25 as the baseline**. The metrics being used are **Precision@K, Recall@K, NDCG@K and MAP**.  

## 1. Using the application  

Can run the search in the terminal using:  

```bash

#search once
python search.py "enemies to lovers"  

#interactive mode
python search.py

#compare methods on test queries
python evaluate.py --per-query
```

Can use web interface using:  

```bash
streamlit run app.py
```

# 2. Options within Application Command Line

| Option | Meaning | Default |
|---|---|---|
| `query` | What you want to read (in quotes) | (interactive if omitted) |
| `--method bm25\|tfidf` | Retrieval model | `bm25` |
| `--expand` | Turn on query expansion (pseudo-relevance feedback) | off |
| `--alpha A` | Weight of book rating in the final score, 0 to 1 | `0.0` |
| `-k N` | Number of results | `10` |
| `--data PATH` | Book CSV to search | `data/books_sample.csv` |
| `-i` | Interactive mode | off |

# 3. Evaluation: 'evaluate.py'

Runs every method configuartion over sample queries and prints a table of metric. Saves it to `results.md`. Add `--per-query` to see NDCG@10 for each query. 

To evaluate on a new dataset, pass path to --queries. 

# 4. Implementation  

```

bookfinder/
    text.py     tokenizer, stopword list, stemmer
    data.py     CSV loading -> builds token list
    rankers.py  inverted index, BM25, TF-IDF, query expansion, rating blend, Searcher
    metrics.py  P@K, Recall@K, NDCG@K, Average Precision
search.py       command line interface
evaluate.py     experiment runner
app.py          Web UI (optional)
data/
    books_sample.csv    47-book test collection, AI Generated
    goodreads_books.csv Book collection from Kaggle
    queries.json        15 test queries with graded relevance judgments
```

# 4.1 Preprocessing
Text is converted to lowercase, split on non-alphanumeric characters. One character tokens are dropped. Standard stopwords are removed and words that carry no meaning that are common in book queries. Suffix stripper merges forms.  

# 4.2 Document Representation  
Book becomes bag of words built from fields, with title and genres repeated twice. Therefore, match counts more.  

# 4.3 Inverted Index  
Maps each term to list of `doc_id, term_frequency` and stores lengths, average document length, and document frequencies.  

# 4.4 BM25 Baseline  
Implementing BM25 Baseline  

# 4.5 TF-IDF vector space  
Term weight (1 + ln tf) * ln(N/df) for query and document, ranked by cosine similarity.  

# 4.6 Query Expansion  
Query is run once, top 5 results are assumed relevant, 10 terms with highest TF-IDF weight in thos books are added with weight $\beta = 0.5$, scaled to strongest term. Short queries pick up vocab they didn't use.  

# 4.7 Rating Blend  
Ratings smoothed with Bayesian average that takes number of ratings into account. Rating is only mized in for books that already matched the query. Reorders relevant results without bringing in unrelated books.  

# 4.8 Evaluation  
Relevance judgments are graded. 

# 5. Results  

Based on sample collection  

| Method | P@5 | P@10 | R@10 | NDCG@5 | NDCG@10 | MAP |
|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.560 | 0.293 | 0.939 | 0.927 | 0.925 | 0.876 |
| TF-IDF | 0.560 | 0.293 | 0.939 | 0.935 | 0.933 | 0.880 |
| BM25 + QE | 0.560 | 0.307 | 0.964 | 0.933 | 0.936 | 0.919 |
| TF-IDF + QE | 0.560 | 0.307 | 0.969 | 0.917 | 0.922 | 0.877 |
| BM25 + rating (a=.2) | 0.560 | 0.293 | 0.939 | 0.942 | 0.940 | 0.888 |
| BM25 + QE + rating | 0.560 | 0.307 | 0.978 | 0.934 | 0.939 | 0.918 |
| BM25 + popularity (g=.2) | 0.560 | 0.293 | 0.939 | 0.922 | 0.920 | 0.860 |

**Observations**
- Query expansion improved recall and MAP for BM25, and helped most on queries whose wording differed from descriptions.  
- Expansion can also add hallucination -> added terms from off-topic books and lowered NDCG  
- Blending in ratings gave best NDCG@10. Reorders results that already match  
- P@5 is capped by small number of relevant books per query  

**Limitations**  
Demo collection is small and goodreads book data doesn't include descriptions for all books, so some books are misisng. 