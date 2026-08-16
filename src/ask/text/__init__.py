"""Text preprocessing (TextProcessor, SocialTextPreprocessor) and text description
(PosAnalyzer, NgramModel, CodeSwitchAnalyzer).

TextProcessor/PartOfSpeech/SocialTextPreprocessor only need nltk, already a core
dependency, so they're imported eagerly (SocialTextPreprocessor's default constructor
arguments additionally need the `social` extra - see its docstring). PosAnalyzer and
NgramModel additionally need pandas and/or spaCy (the `analysis` extra), and
CodeSwitchAnalyzer.stats() needs pandas, so those are resolved lazily: importing
`ask.text` never forces those in, only actually using one of them does.
"""
from .processor import PartOfSpeech, TextProcessor
from .preprocess import SocialTextPreprocessor

__all__ = [
    "CodeSwitchAnalyzer",
    "NgramModel",
    "PartOfSpeech",
    "PosAnalyzer",
    "SocialTextPreprocessor",
    "TextProcessor",
    "load_pipeline",
]


def __getattr__(name):
    if name == "NgramModel":
        from .ngram import NgramModel

        return NgramModel
    if name in ("PosAnalyzer", "load_pipeline"):
        from . import pos

        return getattr(pos, name)
    if name == "CodeSwitchAnalyzer":
        from .preprocess import CodeSwitchAnalyzer

        return CodeSwitchAnalyzer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
