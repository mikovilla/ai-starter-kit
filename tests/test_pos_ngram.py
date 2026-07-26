import pytest

pytest.importorskip("pandas")

SENTENCE = "the cat sat on the mat and the cat sat down"


@pytest.fixture(scope="module")
def ngram_model():
    from ask.text import NgramModel

    return NgramModel(SENTENCE.split())


@pytest.fixture(scope="module")
def pos_analyzer():
    """A PosAnalyzer over a short text, skipped when spaCy or its model is unavailable."""
    pytest.importorskip("spacy")
    from ask.text import PosAnalyzer

    try:
        return PosAnalyzer(
            "Dr. Chen visited the power grid in Manila. She had visited the "
            "control rooms earlier, and the readings were better than expected.",
            auto_download=False,
        )
    except OSError:
        pytest.skip("spaCy model 'en_core_web_sm' not installed in this environment")


def test_ngrams_returns_tuples_of_requested_size(ngram_model):
    bigrams = ngram_model.ngrams(2)
    assert bigrams[0] == ("the", "cat")
    assert all(len(g) == 2 for g in bigrams)
    assert len(bigrams) == len(SENTENCE.split()) - 1


def test_frequency_counts_repeated_ngrams(ngram_model):
    assert ngram_model.frequency(2)[("the", "cat")] == 2


def test_top_ranks_by_count(ngram_model):
    top = ngram_model.top(2, k=3)
    assert list(top.columns) == ["rank", "ngram", "count", "percent"]
    assert top.iloc[0]["ngram"] in {"the cat", "cat sat"}
    assert top.iloc[0]["count"] == 2


def test_top_on_empty_model_returns_empty_frame():
    from ask.text import NgramModel

    top = NgramModel([]).top(2)
    assert top.empty
    assert list(top.columns) == ["rank", "ngram", "count", "percent"]


def test_sparsity_reports_one_row_per_n(ngram_model):
    df = ngram_model.sparsity(max_n=3)
    assert list(df["n"]) == [1, 2, 3]
    assert list(df["model"]) == ["Unigram", "Bigram", "Trigram"]
    assert df.loc[0, "total_ngrams"] == len(SENTENCE.split())


def test_sparsity_handles_tokens_shorter_than_n():
    from ask.text import NgramModel

    df = NgramModel(["solo"]).sparsity(max_n=3)
    assert df.loc[2, "total_ngrams"] == 0
    assert df.loc[2, "type_token_ratio"] == 0.0
    assert df.loc[2, "max_count"] == 0


def test_continuations_gives_probabilities(ngram_model):
    df = ngram_model.continuations("the cat")
    assert list(df["next_word"]) == ["sat"]
    assert df.loc[0, "probability"] == 1.0


def test_continuations_on_unseen_prefix_returns_empty_frame(ngram_model):
    df = ngram_model.continuations("never seen")
    assert df.empty
    assert list(df.columns) == ["prefix", "next_word", "count", "probability"]


def test_ngram_repr(ngram_model):
    assert repr(ngram_model) == "NgramModel(11 tokens, 7 distinct)"


def test_importing_ngram_model_does_not_load_spacy():
    """NgramModel only needs nltk + pandas, so it must not drag spaCy in."""
    import subprocess
    import sys

    code = (
        "import sys; from ask.text import NgramModel; "
        "sys.exit(1 if 'spacy' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_tokens_exposes_both_tag_sets(pos_analyzer):
    df = pos_analyzer.tokens()
    assert {"token", "lemma", "pos", "tag", "morph"} <= set(df.columns)
    assert (df["pos"] == "PROPN").any()


def test_words_drops_punctuation(pos_analyzer):
    assert all(not t.is_punct for t in pos_analyzer.words())


def test_morphology_can_be_narrowed_to_selected_words(pos_analyzer):
    df = pos_analyzer.morphology(selected=["visited"])
    assert not df.empty
    assert set(df["token"].str.lower()) == {"visited"}
    assert (df["lemma"] == "visit").all()


def test_morphology_with_unknown_word_returns_empty_frame(pos_analyzer):
    df = pos_analyzer.morphology(selected=["zzzznotpresent"])
    assert df.empty
    assert "features" in df.columns


def test_pos_frequency_percentages_sum_to_100(pos_analyzer):
    df = pos_analyzer.pos_frequency()
    assert round(df["percent"].sum()) == 100


def test_inflected_forms_differ_from_lemma(pos_analyzer):
    df = pos_analyzer.inflected_forms()
    assert not df.empty
    assert all(row.token != row.lemma.lower() for row in df.itertuples())


def test_proper_nouns_are_tagged_propn(pos_analyzer):
    df = pos_analyzer.proper_nouns()
    assert "Manila" in set(df["token"])


def test_auxiliaries_pair_with_a_main_verb(pos_analyzer):
    df = pos_analyzer.auxiliaries()
    assert not df.empty
    assert {"auxiliary", "supports_verb", "construction"} <= set(df.columns)


def test_compound_nouns_found(pos_analyzer):
    df = pos_analyzer.compound_nouns()
    assert "power grid" in {c.lower() for c in df["compound"]}


def test_pos_analyzer_repr(pos_analyzer):
    assert repr(pos_analyzer).startswith("PosAnalyzer(")
