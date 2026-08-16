# ask.text

NLP preprocessing and description, built on NLTK (and optionally spaCy).

```bash
pip install ai-starter-kit
```

`PosAnalyzer`, `NgramModel`, and `CodeSwitchAnalyzer.stats()` (below) additionally need pandas and/or spaCy, which ship as an optional extra:

```bash
pip install "ai-starter-kit[analysis]"
```

`SocialTextPreprocessor` (below) additionally needs `emoji`, `wordfreq`, and `stopwordsiso`, which ship as another optional extra:

```bash
pip install "ai-starter-kit[social]"
```

## Text Processing

Each preprocessing step is a method on `TextProcessor` that returns `self`, so they can be called individually, one at a time, or chained together in a single fluent pipeline:

```python
from ask.text import TextProcessor, PartOfSpeech

tp = TextProcessor([
    "Running, runners ran quickly through the running trails.",
    "Check out <b>this</b> amazing offer at https://example.com!! Call 12345 now.",
])
```

By default, constructing a `TextProcessor` downloads the NLTK data it needs (`punkt`, `punkt_tab`, `stopwords`, `wordnet`) the first time, which requires network access and can be slow — or fail outright in offline/sandboxed environments. Pass `auto_download=False` to skip this (e.g. if you've already fetched the data yourself via `nltk.download()`, or don't need methods that depend on it).

Individually, one step at a time, resetting back to the original input between each:

```python
tp.reset().tokenize()
tp.reset().to_lowercase().tokenize()
tp.reset().remove_punctuation().tokenize()
tp.reset().tokenize().remove_stopwords()
tp.reset().remove_noise().tokenize()
tp.reset().tokenize().stem()
tp.reset().tokenize().lemmatize(pos=PartOfSpeech.Noun)
```

Or chained together as a full preprocessing pipeline:

```python
tp.reset().to_lowercase().remove_noise().remove_punctuation().tokenize().remove_stopwords().lemmatize(pos=PartOfSpeech.Verb)

print(tp.tokens)
# [['run', 'runners', 'run', 'quickly', 'run', 'trail'], ['check', 'amaze', 'offer', 'call']]
```

### Methods

`TextProcessor` holds two pieces of state: `.sentences` (a list of strings) and `.tokens` (a list of word lists, populated by `.tokenize()`). Most methods work on one or the other, and `.remove_stopwords()`, `.stem()`, and `.lemmatize()` require `.tokenize()` to have been called first — call them too early and they raise `ValueError`.

| Method | Operates on | Description |
|---|---|---|
| `to_lowercase()` | `.sentences` | Lowercases every sentence. |
| `remove_noise(html=True, urls=True, numbers=True, special_chars=True)` | `.sentences` | Strips HTML tags, URLs, digits, and/or non-letter characters. Each kind of noise can be toggled off. |
| `remove_punctuation()` | `.sentences` | Strips punctuation from each sentence. |
| `tokenize()` | `.sentences` → `.tokens` | Splits each sentence into a list of word tokens. |
| `remove_stopwords()` | `.tokens` | Drops common stopwords (e.g. "the", "a") from each token list. |
| `stem()` | `.tokens` | Reduces each token to its word stem (Porter stemmer). |
| `lemmatize(pos=PartOfSpeech.Verb)` | `.tokens` | Reduces each token to its dictionary form for the given part of speech. |
| `reset()` | both | Restores `.sentences` to the original constructor input and clears `.tokens`. |

`PartOfSpeech` is an enum with `Noun`, `Verb`, `Adjective`, and `Adverb` — pass one to `lemmatize(pos=...)` to control how words are reduced.

## Social-Media Text

`SocialTextPreprocessor` subclasses `TextProcessor`, adding cleanup steps for noisy, code-switched (Filipino/English) social-media text — the kind full of URLs, @mentions, #hashtags, emoji, letter elongation ("omgggg"), leetspeak ("u", "4ever"), and irregular casing:

```python
from ask.text import SocialTextPreprocessor

sp = SocialTextPreprocessor([
    "oRder ko pa noong last month d pa rin dumating hanggang ngayon... "
    "4ever #latedelivery @courierph Wer IS IT",
])

sp.remove_urls_mentions_hashtags().remove_emoji_emoticons() \
  .normalize_elongation().normalize_slang().normalize_casing()

print(sp.sentences[0])
# order ko pa noong last month d pa rin dumating hanggang ngayon. forever where IS IT
```

| Method | Operates on | Description |
|---|---|---|
| `remove_urls_mentions_hashtags(urls=True, mentions=True, hashtags=True)` | `.sentences` | Strips URLs, @mentions, and/or #hashtags as whole tokens — unlike `remove_noise()`, which only strips punctuation from within them. |
| `remove_emoji_emoticons()` | `.sentences` | Strips emoji and text emoticons (e.g. ":)", ":D"). Needs the `emoji` package. |
| `normalize_elongation()` | `.sentences` | Squeezes repeated-letter runs (e.g. "omgggg", "HAHAHAHA") down to whichever of a mild or aggressive squeeze is the more recognized word in `.elongation_languages`, per `wordfreq`. Needs the `wordfreq` package. |
| `normalize_slang()` | `.sentences` | Expands shorthand/leetspeak (e.g. "u" → "you", "4ever" → "forever") via `.slang`. |
| `normalize_casing()` | `.sentences` | Collapses immediate word repetition ("very very"), repeated punctuation ("!!!"), and lowercases irregular capitalization (e.g. "oRder"). |

Plus everything inherited from `TextProcessor` (`tokenize()`, `remove_stopwords()`, `stem()`, `lemmatize()`, `reset()`, ...).

The constructor accepts `slang` (a dict merged over the built-in shorthand table), `extra_stopword_languages` (default `("tl",)` — additional [ISO 639-1](https://en.wikipedia.org/wiki/List_of_ISO_639_language_codes) language codes whose stopwords, via `stopwordsiso`, get folded into `.stop_words` alongside the base `lang`), and `elongation_languages` (default `("en", "fil")` — the languages `normalize_elongation()` checks word recognizability against).

`CodeSwitchAnalyzer` estimates how much of each text's vocabulary is common English vs. something else (e.g. Filipino), as a rough code-switching signal:

```python
from ask.text import CodeSwitchAnalyzer

analyzer = CodeSwitchAnalyzer([
    "sobrang bagal ng serbisyo dito ngayon",
    "order ko pa noong last month forever where is it",
])

print(analyzer.stats().to_string(index=False))
#                                    text  total_tokens  english_tokens  english_ratio  code_switched
#  sobrang bagal ng serbisyo dito ngayon             6               0          0.000          False
# order ko pa noong last month forever...             9               6          0.667           True
```

It builds a reference vocabulary from the `vocabulary_size` most frequent words in the NLTK Brown corpus plus NLTK's English stopwords (configurable via `extra_vocabulary` and `drop_vocabulary`), then reports what share of each text's alphabetic tokens fall in it — texts with a ratio strictly between 0 and 1 are flagged `code_switched`. `.stats()` needs pandas; building the analyzer itself only needs nltk.

## Analysis

`PosAnalyzer` and `NgramModel` describe text rather than transforming it — the input is left alone and what comes back are pandas DataFrames of facts about it.

```python
from ask.text import PosAnalyzer, NgramModel

pa = PosAnalyzer("The power grid operators said data centers had grown faster than expected.")

print(pa.pos_frequency().head(3).to_string(index=False))
#  pos    meaning  count  percent                     examples
# NOUN       noun      5    41.67 power, grid, operators, data
# VERB       verb      3    25.00        said, grown, expected
#  DET determiner      1     8.33                          the
```

`PosAnalyzer` loads the `en_core_web_sm` spaCy model on construction, downloading it the first time if it isn't on disk. Pass `auto_download=False` to fail loudly instead, or `model=` / `nlp=` to use a different pipeline.

| Method | Description |
|---|---|
| `tokens(include_punct=True, include_space=False)` | Every token with its lemma, coarse POS tag, fine-grained Penn Treebank tag, morphological features, and dependency. |
| `words()` | The raw spaCy tokens a linguist would count — no punctuation, whitespace, or bare symbols. |
| `morphology(selected=None)` | Lemma + morphological features, optionally narrowed to specific surface forms. |
| `pos_frequency(include_punct=False)` | How often each POS category occurs, as a count, a percentage, and example words. |
| `ambiguous_words()` | Words tagged with more than one POS somewhere in the text, with each reading shown in context. |
| `inflected_forms(top=None)` | Tokens that differ from their lemma, i.e. words carrying an inflectional affix. |
| `proper_nouns()` | Proper nouns, grouped by the named entity they belong to when spaCy found one. |
| `auxiliaries()` | Auxiliary verbs paired with the main verb they support (copulas are flagged separately). |
| `compound_nouns()` | Nouns modifying other nouns, e.g. "power grid", "data centers". |

`NgramModel` counts N-grams over a token stream. Build it from a plain list of tokens, or straight from a `PosAnalyzer`'s spaCy doc:

```python
ng = NgramModel.from_doc(pa.doc)          # or NgramModel(["the", "cat", "sat", ...])

print(ng.continuations("the power").to_string(index=False))
#    prefix next_word  count  probability
# the power      grid      1          1.0
```

| Method | Description |
|---|---|
| `ngrams(n)` | The raw list of N-grams, in the order they appear. |
| `frequency(n)` | An `nltk.FreqDist` over the distinct N-grams. |
| `top(n, k=10)` | The k most frequent N-grams, ranked, with counts and percentages. |
| `sparsity(max_n=3)` | Distinct-vs-total N-gram counts and hapax share per N — the numbers behind a sparsity discussion. |
| `continuations(prefix, k=5)` | Given the first N-1 words, what the model saw next and with what probability. |

Only `PosAnalyzer` needs spaCy; importing `NgramModel` pulls in nothing heavier than nltk and pandas.
