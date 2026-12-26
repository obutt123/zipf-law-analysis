"""Zipf's law analysis on Project Gutenberg top-20 ebooks."""

import re
import time
from collections import Counter

import matplotlib.pyplot as plt
import nltk
import numpy as np
import requests
from bs4 import BeautifulSoup
from nltk import pos_tag, sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.linear_model import LinearRegression

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

GUTENBERG_TOP_URL = "https://www.gutenberg.org/browse/scores/top"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "zipf-analysis/1.0"})
LEM = WordNetLemmatizer()


def fetch_soup(url):
    r = SESSION.get(url, timeout=15)
    return BeautifulSoup(r.text, "html.parser") if r.status_code == 200 else None


def get_top_k_ebooks(k=20):
    soup = fetch_soup(GUTENBERG_TOP_URL)
    heading = soup.find(
        lambda tag: tag.name in ["h2", "h3", "h4"]
        and "Top 100 EBooks last 30 days" in tag.text
    )
    ol = heading.find_next("ol")
    entries = []
    for li in ol.find_all("li", limit=k):
        a = li.find("a")
        href = a.get("href")
        title = a.text.strip()
        m = re.search(r"/ebooks/(\d+)", href)
        if m:
            entries.append(
                {
                    "title": title,
                    "page": "https://www.gutenberg.org" + href,
                    "id": m.group(1),
                }
            )
    return entries


def find_txt_url(ebook_id, page_url):
    candidates = [
        f"https://www.gutenberg.org/files/{ebook_id}/{ebook_id}.txt",
        f"https://www.gutenberg.org/files/{ebook_id}/{ebook_id}-0.txt",
    ]
    for url in candidates:
        try:
            if SESSION.head(url, timeout=5).status_code == 200:
                return url
        except Exception:
            continue
    soup = fetch_soup(page_url)
    if not soup:
        return None
    for a in soup.find_all("a", href=True):
        if a["href"].lower().endswith(".txt") or "plain" in a.text.lower():
            return (
                a["href"]
                if a["href"].startswith("http")
                else "https://www.gutenberg.org" + a["href"]
            )
    return None


def strip_gutenberg(text):
    start = text.find("*** START OF THIS PROJECT GUTENBERG EBOOK")
    start = text.find("\n", start) if start != -1 else 0
    end = text.find("*** END OF THIS PROJECT GUTENBERG EBOOK")
    end = end if end != -1 else len(text)
    return text[start:end].strip()


def wordnet_pos(tag):
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("N"):
        return "n"
    if tag.startswith("R"):
        return "r"
    return None


def tokenize_lemmatize(text):
    tokens = []
    for sent in sent_tokenize(text):
        words = [w.lower() for w in word_tokenize(sent) if re.search("[a-zA-Z]", w)]
        for w, t in pos_tag(words):
            pos = wordnet_pos(t)
            tokens.append(LEM.lemmatize(w, pos) if pos else LEM.lemmatize(w))
    return tokens


def download_and_process_top_k(k=20):
    entries = get_top_k_ebooks(k)
    docs = []
    meta = []
    for e in entries:
        txt_url = find_txt_url(e["id"], e["page"])
        if not txt_url:
            continue
        r = SESSION.get(txt_url, timeout=20)
        if r.status_code != 200:
            continue
        content = strip_gutenberg(r.text)
        tokens = tokenize_lemmatize(content)
        if len(tokens) < 100:
            continue
        docs.append(tokens)
        meta.append({"title": e["title"], "txt_url": txt_url})
        time.sleep(1)
    return meta, docs


def build_vocab_freq(docs):
    counter = Counter()
    for d in docs:
        counter.update(d)
    items = counter.most_common()
    vocab = [w for w, _ in items]
    freqs = np.array([c for _, c in items], dtype=float)
    normalized = freqs / freqs.sum()
    return vocab, freqs, normalized


def plot_empirical(normalized, filename="zipf_empirical.png"):
    ranks = np.arange(1, len(normalized) + 1)
    plt.figure()
    plt.loglog(ranks, normalized, marker=".", linestyle="none")
    plt.xlabel("Rank")
    plt.ylabel("Frequency")
    plt.title("Empirical Word Frequency (Log-Log)")
    plt.savefig(filename)
    plt.close()


def overlay_zipf(normalized, try_as, filename="zipf_with_fits.png"):
    ranks = np.arange(1, len(normalized) + 1)
    sel = np.arange(5, min(len(ranks) // 2, 20000))
    if len(sel) == 0:
        return None
    lr = LinearRegression().fit(
        np.log(ranks[sel]).reshape(-1, 1), np.log(normalized[sel])
    )
    a_fit = -lr.coef_[0]
    c_fit = np.exp(lr.intercept_)

    plt.figure()
    plt.loglog(ranks, normalized, ".", label="empirical")
    for a in try_as:
        plt.loglog(ranks, normalized[0] / (ranks ** a), label=f"a={a}")
    plt.loglog(ranks, c_fit / (ranks ** a_fit), label=f"fit a={a_fit:.2f}", color="k")
    plt.legend()
    plt.xlabel("Rank")
    plt.ylabel("Frequency")
    plt.title("Empirical vs Zipf's Law")
    plt.savefig(filename)
    plt.close()
    return a_fit


if __name__ == "__main__":
    meta, docs = download_and_process_top_k(20)
    if not docs:
        raise RuntimeError("No books could be downloaded or processed.")

    vocab, freqs, normalized = build_vocab_freq(docs)
    plot_empirical(normalized)
    a_fit = overlay_zipf(normalized, [0.8, 1.0, 1.1, 1.2])

    print("Top-100 words:", list(zip(vocab[:100], freqs[:100].astype(int))))
    print("Estimated a:", a_fit)