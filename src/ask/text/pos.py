"""POS tagging and morphological analysis on top of a spaCy pipeline."""
from collections import Counter

try:
    import pandas as pd
    import spacy
except ImportError as exc:
    raise ImportError(
        "ask.text.pos requires spacy and pandas. Install them with: "
        "pip install \"ai-starter-kit[analysis]\""
    ) from exc

DEFAULT_MODEL = "en_core_web_sm"


def load_pipeline(model=DEFAULT_MODEL, auto_download=True):
    """Load a spaCy pipeline, downloading the model first if it isn't on disk yet."""
    try:
        return spacy.load(model)
    except OSError:
        if not auto_download:
            raise
        from spacy.cli import download

        download(model)
        return spacy.load(model)


def _table(rows, columns, sort_by=None, ascending=None):
    """Build a DataFrame that stays well-formed (right columns, no crash) when empty."""
    df = pd.DataFrame(list(rows), columns=columns)
    if sort_by and not df.empty:
        df = df.sort_values(sort_by, ascending=ascending)
    return df.reset_index(drop=True)


class PosAnalyzer:
    """Wraps a spaCy Doc and exposes tagging/morphology views as tidy DataFrames."""

    def __init__(self, text, model=DEFAULT_MODEL, nlp=None, auto_download=True):
        self.nlp = nlp or load_pipeline(model, auto_download=auto_download)
        self.text = text
        self.doc = self.nlp(text)

    def tokens(self, include_punct=True, include_space=False):
        """Every token with its lemma, coarse POS tag, fine-grained tag, and morphology."""
        rows = []
        for token in self.doc:
            if token.is_space and not include_space:
                continue
            if token.is_punct and not include_punct:
                continue
            rows.append(
                {
                    "index": token.i,
                    "token": token.text,
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "pos_meaning": spacy.explain(token.pos_) or "",
                    "tag": token.tag_,
                    "tag_meaning": spacy.explain(token.tag_) or "",
                    "morph": str(token.morph),
                    "dep": token.dep_,
                    "head": token.head.text,
                    "is_stop": token.is_stop,
                }
            )
        return pd.DataFrame(rows)

    def words(self):
        """The word-level tokens a linguist would actually count: no punctuation, whitespace, or symbols."""
        return [t for t in self.doc if not (t.is_punct or t.is_space or t.pos_ == "SYM")]

    def morphology(self, selected=None):
        """Lemma + morphological features, optionally narrowed to a hand-picked set of words."""
        wanted = {w.lower() for w in selected} if selected else None
        rows = []
        seen = set()
        for token in self.words():
            surface = token.text.lower()
            if wanted is not None and surface not in wanted:
                continue
            key = (surface, token.tag_, str(token.morph))
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "token": token.text,
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "tag": token.tag_,
                    "features": str(token.morph) or "(none)",
                    "inflected": token.text.lower() != token.lemma_.lower(),
                }
            )
        return _table(
            rows, ["token", "lemma", "pos", "tag", "features", "inflected"]
        )

    def pos_frequency(self, include_punct=False):
        """How often each POS category shows up, as a count and as a share of all tokens."""
        pool = list(self.doc) if include_punct else self.words()
        pool = [t for t in pool if not t.is_space]
        counts = Counter(t.pos_ for t in pool)
        total = sum(counts.values())
        rows = [
            {
                "pos": pos,
                "meaning": spacy.explain(pos) or "",
                "count": n,
                "percent": round(100 * n / total, 2),
                "examples": ", ".join(
                    w for w, _ in Counter(
                        t.text.lower() for t in pool if t.pos_ == pos
                    ).most_common(4)
                ),
            }
            for pos, n in counts.most_common()
        ]
        return _table(rows, ["pos", "meaning", "count", "percent", "examples"])

    def ambiguous_words(self):
        """Words whose surface form was tagged with more than one POS somewhere in the text."""
        by_form = {}
        for token in self.words():
            by_form.setdefault(token.text.lower(), []).append(token)
        rows = []
        for form, toks in by_form.items():
            tags = Counter(t.pos_ for t in toks)
            if len(tags) < 2:
                continue
            rows.append(
                {
                    "word": form,
                    "occurrences": len(toks),
                    "pos_tags": ", ".join(f"{p} ({c})" for p, c in tags.most_common()),
                    "readings": " | ".join(
                        f'{p}: "{self._context(next(t for t in toks if t.pos_ == p))}"'
                        for p in tags
                    ),
                }
            )
        return _table(
            rows,
            ["word", "occurrences", "pos_tags", "readings"],
            sort_by=["occurrences", "word"],
            ascending=[False, True],
        )

    def inflected_forms(self, top=None):
        """Tokens that differ from their lemma, i.e. words carrying an inflectional affix."""
        rows = {}
        for token in self.words():
            if token.text.lower() == token.lemma_.lower() or not token.is_alpha:
                continue
            key = (token.text.lower(), token.tag_)
            entry = rows.setdefault(
                key,
                {
                    "token": token.text.lower(),
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "tag": token.tag_,
                    "features": str(token.morph) or "(none)",
                    "count": 0,
                },
            )
            entry["count"] += 1
        df = _table(
            rows.values(),
            ["token", "lemma", "pos", "tag", "features", "count"],
            sort_by=["count", "token"],
            ascending=[False, True],
        )
        return df.head(top) if top else df

    def proper_nouns(self):
        """Proper nouns, grouped by the named entity they belong to when spaCy found one."""
        ent_of = {}
        for ent in self.doc.ents:
            for token in ent:
                ent_of[token.i] = (ent.text, ent.label_)
        rows = {}
        for token in self.words():
            if token.pos_ != "PROPN":
                continue
            entity, label = ent_of.get(token.i, ("", ""))
            entry = rows.setdefault(
                token.text,
                {
                    "token": token.text,
                    "tag": token.tag_,
                    "entity": entity,
                    "entity_type": label,
                    "entity_meaning": (spacy.explain(label) or "") if label else "",
                    "count": 0,
                },
            )
            entry["count"] += 1
        return _table(
            rows.values(),
            ["token", "tag", "entity", "entity_type", "entity_meaning", "count"],
            sort_by=["count", "token"],
            ascending=[False, True],
        )

    def auxiliaries(self):
        """Auxiliary verbs (modals, "be"/"have" helpers) paired with the main verb they support."""
        rows = {}
        for token in self.words():
            if token.pos_ != "AUX" and token.dep_ not in {"aux", "auxpass"}:
                continue
            copula = token.head is token
            main = "(copula - no main verb)" if copula else token.head.text.lower()
            key = (token.text.lower(), main)
            entry = rows.setdefault(
                key,
                {
                    "auxiliary": token.text.lower(),
                    "lemma": token.lemma_,
                    "tag": token.tag_,
                    "features": str(token.morph) or "(none)",
                    "supports_verb": main,
                    "construction": token.text.lower() if copula else f"{token.text.lower()} {main}",
                    "count": 0,
                },
            )
            entry["count"] += 1
        return _table(
            rows.values(),
            [
                "auxiliary",
                "lemma",
                "tag",
                "features",
                "supports_verb",
                "construction",
                "count",
            ],
            sort_by=["count", "auxiliary"],
            ascending=[False, True],
        )

    def compound_nouns(self):
        """Compound nouns: a noun modifying another noun ("power grid", "data centers")."""
        rows = {}
        for token in self.doc:
            if token.dep_ != "compound" or token.head.pos_ not in {"NOUN", "PROPN"}:
                continue
            phrase = f"{token.text} {token.head.text}"
            entry = rows.setdefault(
                phrase.lower(),
                {
                    "compound": phrase,
                    "modifier": token.text,
                    "modifier_pos": token.pos_,
                    "head": token.head.text,
                    "head_pos": token.head.pos_,
                    "count": 0,
                },
            )
            entry["count"] += 1
        return _table(
            rows.values(),
            ["compound", "modifier", "modifier_pos", "head", "head_pos", "count"],
            sort_by=["count", "compound"],
            ascending=[False, True],
        )

    def _context(self, token, window=4):
        """Pulls a short window of text around a token, for showing an ambiguous reading in context."""
        start = max(token.i - window, 0)
        end = min(token.i + window + 1, len(self.doc))
        return " ".join(t.text for t in self.doc[start:end]).replace("\n", " ").strip()

    def __repr__(self):
        return f"PosAnalyzer({len(self.doc)} tokens, {len(list(self.doc.sents))} sentences)"
