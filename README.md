# Zipf's Law Analysis

Analysis of word-frequency distributions across the top-20 Project Gutenberg ebooks to test Zipf's law.

## Features

- Scrapes and processes top-20 Project Gutenberg ebooks.
- Tokenizes and lemmatizes text (NLTK).
- Computes normalized word frequencies sorted by rank.
- Plots empirical log-log frequency distribution.
- Compares against Zipf's law for multiple exponents (`a`) and fits best `a` via linear regression.

## Run

```bash
pip install -r requirements.txt
python zipf_analysis.py