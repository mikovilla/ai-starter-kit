"""
Boilerplate that chains NLP preprocessing steps into a single readable line.

Install: pip install -r requirements.txt
Run:     python main.py
"""
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from enum import Enum


class PartOfSpeech(Enum):
    Noun = 'n'
    Verb = 'v'
    Adjective = 'a'
    Adverb = 'r'


class TextProcessor:

    def __init__(self, sentences=None, lang="english", auto_download=True):
        if auto_download:
            self._ensure_nltk_data()
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(lang))
        self.sentences = list(sentences) if sentences is not None else []
        self.tokens = []

    @staticmethod
    def _ensure_nltk_data():
        required = {
            "punkt": "tokenizers/punkt",
            "punkt_tab": "tokenizers/punkt_tab",
            "stopwords": "corpora/stopwords",
            "wordnet": "corpora/wordnet",
        }
        for resource, path in required.items():
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(resource, quiet=True)

    def tokenize(self):
        self.tokens = [word_tokenize(s) for s in self.sentences]
        return self

    def to_lowercase(self):
        self.sentences = [s.lower() for s in self.sentences]
        return self

    def remove_noise(self, html=True, urls=True, numbers=True, special_chars=True):
        cleaned = []
        for s in self.sentences:
            if html:
                s = re.sub(r"<[^>]+>", "", s)
            if urls:
                s = re.sub(r"http\S+|www\.\S+", "", s)
            if numbers:
                s = re.sub(r"\d+", "", s)
            if special_chars:
                s = re.sub(r"[^a-zA-Z\s]", "", s)
            s = re.sub(r"\s+", " ", s).strip()
            cleaned.append(s)
        self.sentences = cleaned
        return self

    def remove_punctuation(self):
        translator = str.maketrans("", "", string.punctuation)
        self.sentences = [s.translate(translator) for s in self.sentences]
        return self

    def remove_stopwords(self):
        self._require_tokens()
        self.tokens = [
            [t for t in sent if t.lower() not in self.stop_words]
            for sent in self.tokens
        ]
        return self

    def stem(self):
        self._require_tokens()
        self.tokens = [
            [self.stemmer.stem(t) for t in sent] for sent in self.tokens
        ]
        return self

    def lemmatize(self, pos: "PartOfSpeech" = PartOfSpeech.Verb):
        self._require_tokens()
        self.tokens = [
            [self.lemmatizer.lemmatize(t, pos=pos.value) for t in sent]
            for sent in self.tokens
        ]
        return self

    def _require_tokens(self):
        if not self.tokens:
            raise ValueError("No tokens found. Call .tokenize() before this method.")

    def reset_from_tokens(self):
        self.sentences = [" ".join(sent) for sent in self.tokens]
        return self

    def __repr__(self):
        return f"TextProcessor({len(self.sentences)} sentences, {len(self.tokens)} tokenized)"


def main():
    raw = [
        "Check out <b>this</b> amazing offer at https://example.com!! Call 12345 now.",
        "Running, runners ran quickly through the running trails.",
    ]

    processor = (
        TextProcessor(raw)
        .to_lowercase()
        .remove_noise()
        .remove_punctuation()
        .tokenize()
        .remove_stopwords()
        .lemmatize(pos=PartOfSpeech.Verb)
        .reset_from_tokens()
    )

    print(processor)
    for sentence in processor.sentences:
        print(f"  -> {sentence}")


if __name__ == "__main__":
    main()
