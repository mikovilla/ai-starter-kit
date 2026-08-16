import pytest

pytest.importorskip("nltk")

import nltk

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    pytest.skip("nltk 'stopwords' corpus not downloaded in this environment", allow_module_level=True)


@pytest.fixture
def social_processor():
    pytest.importorskip("emoji")
    pytest.importorskip("wordfreq")
    pytest.importorskip("stopwordsiso")
    from ask.text import SocialTextPreprocessor

    return SocialTextPreprocessor(auto_download=False)


def test_remove_urls_mentions_hashtags(social_processor):
    social_processor.sentences = ["check this out http://example.com @someone #hype yes"]
    social_processor.remove_urls_mentions_hashtags()
    assert social_processor.sentences == ["check this out yes"]


def test_remove_urls_mentions_hashtags_can_toggle_off(social_processor):
    social_processor.sentences = ["hello @someone"]
    social_processor.remove_urls_mentions_hashtags(mentions=False)
    assert social_processor.sentences == ["hello @someone"]


def test_remove_emoji_emoticons(social_processor):
    social_processor.sentences = ["so happy \U0001F600 :) today"]
    social_processor.remove_emoji_emoticons()
    assert social_processor.sentences == ["so happy today"]


def test_normalize_elongation_squeezes_repeated_letters(social_processor):
    social_processor.sentences = ["omgggg that was HAHAHAHA funny"]
    social_processor.normalize_elongation()
    assert "omgggg" not in social_processor.sentences[0]
    assert "HAHAHAHA" not in social_processor.sentences[0]


def test_normalize_slang_expands_shorthand(social_processor):
    social_processor.sentences = ["cu 2day, u are gr8"]
    social_processor.normalize_slang()
    assert social_processor.sentences == ["cu today, you are great"]


def test_normalize_slang_uses_custom_dict():
    pytest.importorskip("emoji")
    pytest.importorskip("wordfreq")
    pytest.importorskip("stopwordsiso")
    from ask.text import SocialTextPreprocessor

    sp = SocialTextPreprocessor(["thx m8"], auto_download=False, slang={"thx": "thanks", "m8": "mate"})
    sp.normalize_slang()
    assert sp.sentences == ["thanks mate"]


def test_normalize_casing_collapses_repetition_and_fixes_case(social_processor):
    social_processor.sentences = ["very very nice!!! oRder now"]
    social_processor.normalize_casing()
    assert social_processor.sentences == ["very nice! order now"]


def test_extra_stopword_languages_adds_filipino_stopwords():
    pytest.importorskip("stopwordsiso")
    from ask.text import SocialTextPreprocessor

    sp = SocialTextPreprocessor(auto_download=False, extra_stopword_languages=("tl",))
    assert "ang" in sp.stop_words
    assert "the" in sp.stop_words


def test_full_pipeline_matches_expected_cleanup():
    pytest.importorskip("emoji")
    pytest.importorskip("wordfreq")
    pytest.importorskip("stopwordsiso")
    from ask.text import SocialTextPreprocessor

    sp = SocialTextPreprocessor(
        ["oRder ko pa noong last month d pa rin dumating hanggang ngayon... 4ever #latedelivery @courierph Wer IS IT"],
        auto_download=False,
    )
    sp.remove_urls_mentions_hashtags().remove_emoji_emoticons().normalize_elongation().normalize_slang().normalize_casing()
    assert sp.sentences == [
        "order ko pa noong last month d pa rin dumating hanggang ngayon. forever where IS IT"
    ]


def test_code_switch_analyzer_flags_mixed_language_text():
    pytest.importorskip("pandas")
    from ask.text import CodeSwitchAnalyzer

    analyzer = CodeSwitchAnalyzer(
        ["sobrang bagal ng serbisyo dito", "order ko pa noong last month forever where is it"],
        auto_download=False,
    )
    df = analyzer.stats()
    assert list(df.columns) == ["text", "total_tokens", "english_tokens", "english_ratio", "code_switched"]
    assert df.loc[0, "code_switched"] == False
    assert df.loc[1, "code_switched"] == True


def test_code_switch_analyzer_respects_vocabulary_overrides():
    pytest.importorskip("pandas")
    from ask.text import CodeSwitchAnalyzer

    analyzer = CodeSwitchAnalyzer(
        ["kape"],
        extra_vocabulary={"kape"},
        auto_download=False,
    )
    assert "kape" in analyzer.vocabulary
