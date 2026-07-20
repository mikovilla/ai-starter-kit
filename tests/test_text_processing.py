import importlib.util
import sys
from pathlib import Path

import pytest

TEMPLATE_MAIN = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "ai_starter_kit"
    / "templates"
    / "text_processing"
    / "main.py"
)


@pytest.fixture(scope="module")
def text_processing_module():
    """Load the text_processing template as a module, skipping if nltk (or its data) is unavailable."""
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        pytest.skip("nltk 'stopwords' corpus not downloaded in this environment")

    spec = importlib.util.spec_from_file_location("text_processing_main", TEMPLATE_MAIN)
    module = importlib.util.module_from_spec(spec)
    sys.modules["text_processing_main"] = module
    spec.loader.exec_module(module)
    return module


def test_to_lowercase(text_processing_module):
    tp = text_processing_module.TextProcessor(["Hello World"], auto_download=False)
    tp.to_lowercase()
    assert tp.sentences == ["hello world"]


def test_remove_noise_strips_html_urls_numbers_and_special_chars(text_processing_module):
    tp = text_processing_module.TextProcessor(
        ["Check <b>this</b> out at https://example.com!! Call 12345 now."],
        auto_download=False,
    )
    tp.remove_noise()
    assert "<b>" not in tp.sentences[0]
    assert "http" not in tp.sentences[0]
    assert not any(ch.isdigit() for ch in tp.sentences[0])
    assert "!" not in tp.sentences[0]


def test_remove_punctuation(text_processing_module):
    tp = text_processing_module.TextProcessor(["Hello, world!"], auto_download=False)
    tp.remove_punctuation()
    assert tp.sentences == ["Hello world"]


def test_require_tokens_raises_before_tokenize(text_processing_module):
    tp = text_processing_module.TextProcessor(["Hello world"], auto_download=False)
    with pytest.raises(ValueError):
        tp.remove_stopwords()


def test_reset_from_tokens(text_processing_module):
    tp = text_processing_module.TextProcessor(auto_download=False)
    tp.tokens = [["hello", "world"], ["foo", "bar"]]
    tp.reset_from_tokens()
    assert tp.sentences == ["hello world", "foo bar"]


def test_repr(text_processing_module):
    tp = text_processing_module.TextProcessor(["a", "b"], auto_download=False)
    tp.tokens = [["a"]]
    assert repr(tp) == "TextProcessor(2 sentences, 1 tokenized)"
