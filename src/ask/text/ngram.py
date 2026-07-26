"""N-gram counting and language modeling over a token stream."""
from collections import Counter

import nltk
from nltk.util import ngrams as nltk_ngrams

try:
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "ask.text.ngram requires pandas. Install it with: "
        "pip install \"ai-starter-kit[analysis]\""
    ) from exc


class NgramModel:
    """Builds unigram/bigram/trigram counts over a token stream."""

    def __init__(self, tokens):
        self.tokens = list(tokens)

    @classmethod
    def from_doc(cls, doc, drop_stopwords=False):
        """Build the token stream from a spaCy Doc, dropping punctuation and lowercasing."""
        tokens = [
            t.text.lower()
            for t in doc
            if not (t.is_punct or t.is_space or t.pos_ == "SYM")
            and not (drop_stopwords and t.is_stop)
        ]
        return cls(tokens)

    def ngrams(self, n):
        """The raw list of N-grams, in the order they appear."""
        return list(nltk_ngrams(self.tokens, n))

    def frequency(self, n):
        """How often each distinct N-gram occurs."""
        return nltk.FreqDist(self.ngrams(n))

    def top(self, n, k=10):
        """The k most frequent N-grams, as a table ready to print."""
        freq = self.frequency(n)
        total = freq.N()
        if not total:
            return pd.DataFrame(columns=["rank", "ngram", "count", "percent"])
        rows = [
            {
                "rank": i,
                "ngram": " ".join(gram),
                "count": count,
                "percent": round(100 * count / total, 3),
            }
            for i, (gram, count) in enumerate(freq.most_common(k), start=1)
        ]
        return pd.DataFrame(rows)

    def sparsity(self, max_n=3):
        """Distinct-vs-total N-gram counts and hapax share for each N up to max_n."""
        rows = []
        for n in range(1, max_n + 1):
            grams = self.ngrams(n)
            freq = nltk.FreqDist(grams)
            hapax = sum(1 for c in freq.values() if c == 1)
            rows.append(
                {
                    "n": n,
                    "model": {1: "Unigram", 2: "Bigram", 3: "Trigram"}.get(n, f"{n}-gram"),
                    "total_ngrams": len(grams),
                    "distinct_ngrams": len(freq),
                    "seen_once": hapax,
                    "percent_seen_once": round(100 * hapax / len(freq), 2) if freq else 0.0,
                    "max_count": max(freq.values()) if freq else 0,
                    "type_token_ratio": round(len(freq) / len(grams), 3) if grams else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def continuations(self, prefix, k=5):
        """Given the first N-1 words, what the model saw next and with what probability."""
        prefix = tuple(w.lower() for w in prefix.split())
        n = len(prefix) + 1
        nxt = Counter(
            gram[-1] for gram in self.ngrams(n) if gram[: len(prefix)] == prefix
        )
        total = sum(nxt.values())
        if not total:
            return pd.DataFrame(
                columns=["prefix", "next_word", "count", "probability"]
            )
        return pd.DataFrame(
            [
                {
                    "prefix": " ".join(prefix),
                    "next_word": word,
                    "count": count,
                    "probability": round(count / total, 3),
                }
                for word, count in nxt.most_common(k)
            ]
        )

    def __repr__(self):
        return f"NgramModel({len(self.tokens)} tokens, {len(set(self.tokens))} distinct)"
