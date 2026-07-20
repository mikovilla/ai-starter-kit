import pytest


@pytest.fixture(scope="module")
def text_processing_module():
    """The importable ask.text module, skipping if nltk (or its data) is unavailable."""
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        pytest.skip("nltk 'stopwords' corpus not downloaded in this environment")

    import ask.text as module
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


def test_reset(text_processing_module):
    tp = text_processing_module.TextProcessor(["Hello World"], auto_download=False)
    tp.to_lowercase().remove_punctuation()
    tp.tokens = [["hello", "world"]]
    tp.reset()
    assert tp.sentences == ["Hello World"]
    assert tp.tokens == []


def test_repr(text_processing_module):
    tp = text_processing_module.TextProcessor(["a", "b"], auto_download=False)
    tp.tokens = [["a"]]
    assert repr(tp) == "TextProcessor(2 sentences, 1 tokenized)"
