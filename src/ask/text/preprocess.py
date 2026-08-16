"""Preprocessing and analysis for noisy, code-switched (Filipino/English) social-media text."""
import re

import nltk

from .processor import TextProcessor

DEFAULT_SLANG = {
    "4ever": "forever",
    "wer": "where",
    "u": "you",
    "ur": "your",
    "b4": "before",
    "2day": "today",
    "l8r": "later",
    "gud": "good",
    "gr8": "great",
    "d2": "dito",
    "n2": "into",
}

DEFAULT_STRAY_CONTRACTIONS = {"d", "s", "t", "ll", "m", "o", "re", "ve", "y"}

URL_PATTERN = r"https?://\S+|www\.\S+"
MENTION_PATTERN = r"@\w+"
HASHTAG_PATTERN = r"#\w+"
EMOTICON_PATTERN = r"[:;=8][\-o\*']?[)\]dDpP(\[/\\|]"
ELONGATION_PATTERN = re.compile(r"(.{1,3})\1{2,}", re.IGNORECASE)
WORD_PATTERN = re.compile(r"\w+")
REPEATED_WORD_PATTERN = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.IGNORECASE)
PUNCT_REPEAT_PATTERN = re.compile(r"([^\w\s])\1+")


def _iso_stopwords(language_code):
    try:
        import stopwordsiso as sw
    except ImportError as exc:
        raise ImportError(
            "extra_stopword_languages requires the stopwordsiso package. Install it with: "
            'pip install "ai-starter-kit[social]"'
        ) from exc
    return sw.stopwords(language_code)


class SocialTextPreprocessor(TextProcessor):
    """TextProcessor extended with cleanup for noisy, code-switched (Filipino/English)
    social-media text: stripping URLs/@mentions/#hashtags and emoji/emoticons as whole
    tokens, normalizing letter elongation ("omgggg"), leetspeak/shorthand ("u" -> "you"),
    irregular casing and repetition, and removing stopwords across multiple languages.
    """

    def __init__(
        self,
        sentences=None,
        lang="english",
        auto_download=True,
        slang=None,
        extra_stopword_languages=("tl",),
        elongation_languages=("en", "fil"),
    ):
        super().__init__(sentences=sentences, lang=lang, auto_download=auto_download)
        self.slang = {**DEFAULT_SLANG, **(slang or {})}
        self.elongation_languages = tuple(elongation_languages)
        for code in extra_stopword_languages:
            self.stop_words |= _iso_stopwords(code)

    def remove_urls_mentions_hashtags(self, urls=True, mentions=True, hashtags=True):
        """Strip URLs, @mentions, and/or #hashtags as whole tokens.

        Unlike remove_noise(), which only strips punctuation from within a token, this
        drops the URL/mention/hashtag entirely (e.g. "@foodplace" disappears rather
        than becoming "foodplace").
        """
        cleaned = []
        for s in self.sentences:
            if urls:
                s = re.sub(URL_PATTERN, "", s)
            if mentions:
                s = re.sub(MENTION_PATTERN, "", s)
            if hashtags:
                s = re.sub(HASHTAG_PATTERN, "", s)
            cleaned.append(re.sub(r"\s+", " ", s).strip())
        self.sentences = cleaned
        return self

    def remove_emoji_emoticons(self):
        """Strip emoji (e.g. "😩") and text emoticons (e.g. ":)", ":D")."""
        try:
            import emoji
        except ImportError as exc:
            raise ImportError(
                "remove_emoji_emoticons requires the emoji package. Install it with: "
                'pip install "ai-starter-kit[social]"'
            ) from exc
        cleaned = []
        for s in self.sentences:
            s = emoji.replace_emoji(s, replace="")
            s = re.sub(EMOTICON_PATTERN, "", s)
            cleaned.append(re.sub(r"\s+", " ", s).strip())
        self.sentences = cleaned
        return self

    def normalize_elongation(self):
        """Squeeze repeated-letter runs (e.g. "omgggg", "HAHAHAHA").

        Tries both a mild squeeze (3+ repeats -> 2) and an aggressive one (repeats ->
        1), and keeps whichever is the more recognized word in `.elongation_languages`
        per wordfreq - falling back to the mild squeeze if neither is recognized.
        """
        try:
            from wordfreq import zipf_frequency
        except ImportError as exc:
            raise ImportError(
                "normalize_elongation requires the wordfreq package. Install it with: "
                'pip install "ai-starter-kit[social]"'
            ) from exc

        def best_freq(word):
            return max(zipf_frequency(word.lower(), lang) for lang in self.elongation_languages)

        def normalize_word(word):
            if not ELONGATION_PATTERN.search(word):
                return word
            squeeze2 = ELONGATION_PATTERN.sub(lambda m: m.group(1) * 2, word)
            squeeze1 = ELONGATION_PATTERN.sub(lambda m: m.group(1), word)
            score1, score2 = best_freq(squeeze1), best_freq(squeeze2)
            if score1 == 0 and score2 == 0:
                return squeeze2
            return squeeze1 if score1 >= score2 else squeeze2

        self.sentences = [
            WORD_PATTERN.sub(lambda m: normalize_word(m.group()), s) for s in self.sentences
        ]
        return self

    def normalize_slang(self):
        """Expand shorthand/leetspeak (e.g. "u" -> "you", "4ever" -> "forever") via `.slang`."""
        self.sentences = [
            WORD_PATTERN.sub(lambda m: self.slang.get(m.group().lower(), m.group()), s)
            for s in self.sentences
        ]
        return self

    def normalize_casing(self):
        """Collapse immediate word repetition ("very very"), repeated punctuation
        ("!!!"), and lowercase irregular capitalization (e.g. "oRder")."""

        def fix_case(word):
            return word if (word.isupper() or word.islower() or word.istitle()) else word.lower()

        cleaned = []
        for s in self.sentences:
            s = REPEATED_WORD_PATTERN.sub(r"\1", s)
            s = PUNCT_REPEAT_PATTERN.sub(r"\1", s)
            cleaned.append(WORD_PATTERN.sub(lambda m: fix_case(m.group()), s))
        self.sentences = cleaned
        return self


class CodeSwitchAnalyzer:
    """Estimates code-switching (English vs. non-English, e.g. Filipino) in a set of texts.

    Builds a "common English" reference vocabulary from the `vocabulary_size` most
    frequent words in the NLTK Brown corpus plus NLTK's English stopwords, then reports
    what share of each text's alphabetic tokens (length >= 2) fall in that set - texts
    with a ratio strictly between 0 and 1 are flagged as code-switched.
    """

    def __init__(
        self,
        texts,
        vocabulary_size=5000,
        extra_vocabulary=None,
        drop_vocabulary=DEFAULT_STRAY_CONTRACTIONS,
        auto_download=True,
    ):
        if auto_download:
            self._ensure_nltk_data()
        from nltk import FreqDist
        from nltk.corpus import brown, stopwords

        self.texts = list(texts)
        freq_dist = FreqDist(w.lower() for w in brown.words() if w.isalpha())
        vocabulary = set(w for w, _ in freq_dist.most_common(vocabulary_size))
        vocabulary |= set(stopwords.words("english")) | set(extra_vocabulary or ())
        vocabulary -= set(drop_vocabulary)
        self.vocabulary = vocabulary

    @staticmethod
    def _ensure_nltk_data():
        required = {
            "brown": "corpora/brown",
            "stopwords": "corpora/stopwords",
            "punkt_tab": "tokenizers/punkt_tab",
        }
        for resource, path in required.items():
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(resource, quiet=True)

    def stats(self):
        """Per-text token counts and English-vocabulary ratio, as a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "CodeSwitchAnalyzer.stats requires pandas. Install it with: "
                'pip install "ai-starter-kit[analysis]"'
            ) from exc
        from nltk.tokenize import word_tokenize

        rows = []
        for text in self.texts:
            tokens = [t.lower() for t in word_tokenize(text) if t.isalpha() and len(t) >= 2]
            english_tokens = [t for t in tokens if t in self.vocabulary]
            total = len(tokens)
            ratio = len(english_tokens) / total if total else 0.0
            rows.append(
                {
                    "text": text,
                    "total_tokens": total,
                    "english_tokens": len(english_tokens),
                    "english_ratio": round(ratio, 3),
                    "code_switched": 0 < ratio < 1,
                }
            )
        return pd.DataFrame(rows)

    def __repr__(self):
        return f"CodeSwitchAnalyzer({len(self.texts)} texts, {len(self.vocabulary)}-word vocabulary)"
