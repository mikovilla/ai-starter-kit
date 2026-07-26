"""Text preprocessing (TextProcessor) and text description (PosAnalyzer, NgramModel).

TextProcessor/PartOfSpeech only need nltk, already a core dependency, so they're
imported eagerly. PosAnalyzer and NgramModel additionally need pandas and/or spaCy
(the `analysis` extra), so they're resolved lazily: importing `ask.text` never
forces those in, only actually using one of them does.
"""
from .processor import PartOfSpeech, TextProcessor

__all__ = ["NgramModel", "PartOfSpeech", "PosAnalyzer", "TextProcessor", "load_pipeline"]


def __getattr__(name):
    if name == "NgramModel":
        from .ngram import NgramModel

        return NgramModel
    if name in ("PosAnalyzer", "load_pipeline"):
        from . import pos

        return getattr(pos, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
