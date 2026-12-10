"""

    streamlit run app.py                                        # Goodreads data if present
    streamlit run app.py -- --data data/goodreads_books.csv     # choose a file explicitly
"""

#used LLM to help with frontend

import argparse
import os

import streamlit as st

from bookfinder import Searcher, load_books

GOODREADS = "data/goodreads_books.csv"
SAMPLE = "data/books_sample.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=GOODREADS if os.path.exists(GOODREADS) else SAMPLE)
default_data = parser.parse_known_args()[0].data

st.set_page_config(page_title="BookFinder", page_icon="📚")


@st.cache_resource(show_spinner="Building the search index")
def get_searcher(path):
    return Searcher(load_books(path))


st.title("📚 BookFinder")
st.caption("Describe a genre, trope, theme, or a story you loved, and find books that match.")

with st.sidebar:
    data_path = st.text_input("Dataset CSV", default_data)
    method = st.radio("Retrieval method", ["bm25", "tfidf"], format_func=str.upper)
    expand = st.checkbox("Query expansion (pseudo-relevance feedback)")
    alpha = st.slider("Weight on rating (quality)", 0.0, 1.0, 0.1, 0.05)
    gamma = st.slider("Weight on popularity (number of ratings)", 0.0, 1.0, 0.1, 0.05)
    if alpha + gamma > 1:
        st.warning("Rating + popularity weights add up to more than 1; scaling them down.")
        total = alpha + gamma
        alpha, gamma = alpha / total, gamma / total
    st.caption(f"Text relevance weight: {1 - alpha - gamma:.2f}")
    k = st.slider("Number of results", 3, 30, 10)

if not os.path.exists(data_path):
    st.error(f"File not found: {data_path}. Run `python prepare_goodreads.py` first, or use {SAMPLE}.")
    st.stop()

searcher = get_searcher(data_path)
st.sidebar.caption(f"{len(searcher.books):,} books loaded")

query = st.text_input("What do you want to read?", placeholder="Description")

if query:
    results = searcher.search(query, method, k, expand, alpha, gamma)
    if not results:
        st.info("No matches. Try other words.")
    for rank, (book, score) in enumerate(results, 1):
        st.markdown(f"**{rank}. {book.title}**, *{book.author}*  ·  {book.rating:.2f}★  ·  {book.num_ratings:,} ratings")
        meta = ", ".join(book.genres)
        st.caption((meta + "  ·  " if meta else "") + f"score {score:.3f}")
        desc = book.description
        st.write(desc if len(desc) <= 500 else desc[:500] + "...")
        if len(desc) > 500:
            with st.expander("Full description"):
                st.write(desc)
        st.divider()