# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NLP Group 39
# ## Bigram and trigram language models with Laplace smoothing
#
# | Name | Student ID | Contribution |
# |---|---|---|
# | Gurpreet Singh Sodhi | 2025ac05030 | |
# | Damanjot Singh | | |
# | Prabhjot Singh | | |
# | Akhil Sharma | | |
#
# We use the supplied English news corpus to predict a word from its preceding words. A bigram uses one preceding
# word; a trigram uses two. Both models below use exactly the same split, vocabulary and add-one smoothing.

# %%
import math
import platform
import random
import re
import time
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

GROUP = 39
SEED = GROUP
TRAIN_FRACTION = 0.80
MIN_COUNT = 2
START, END, UNK = "<s>", "</s>", "<UNK>"
random.seed(SEED)

print("Execution timestamp:", datetime.now().astimezone().isoformat(timespec="seconds"))
print("Python:", platform.python_version())
print(f"Group = {GROUP}; split seed = {SEED}; train fraction = {TRAIN_FRACTION}; minimum count = {MIN_COUNT}")
print("Laplace smoothing: alpha = 1 for both models")

# %% [markdown]
# ## Part 1: Data preparation
#
# The file has a numeric sentence ID followed by a tab and the sentence. We remove that ID, not words or numbers
# within the sentence. We normalize Unicode with NFKC, lowercase, and split words and punctuation into tokens.
# Contractions such as `don't` stay together; punctuation remains available to the model.
#
# We shuffle sentence indices with seed 39 and split before building the vocabulary. Words occurring only once
# in training are replaced with `<UNK>`. Test-only words are also mapped to `<UNK>`; the test set is never used
# to select vocabulary or count n-grams.

# %%
DATA_NAME = "eng_news_2017_10K-sentences.txt"
data_candidates = [Path("data") / DATA_NAME, Path(DATA_NAME)]
DATA_FILE = next((p for p in data_candidates if p.is_file()), None)
if DATA_FILE is None:
    raise FileNotFoundError(f"Put {DATA_NAME} in data/ or next to this notebook.")


def tokenize(sentence):
    normalized = unicodedata.normalize("NFKC", sentence).lower().replace("\u2019", "'")
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", normalized)


sentences, sentence_ids = [], []
for line_number, line in enumerate(DATA_FILE.read_text(encoding="utf-8").splitlines(), start=1):
    identifier, separator, sentence = line.partition("\t")
    if not separator or not identifier.isdigit() or not sentence.strip():
        raise ValueError(f"Expected a numeric ID, tab and nonempty sentence on line {line_number}.")
    sentences.append(sentence.strip())
    sentence_ids.append(int(identifier))

indices = list(range(len(sentences)))
random.Random(SEED).shuffle(indices)
split_at = int(TRAIN_FRACTION * len(indices))
train_indices, test_indices = indices[:split_at], indices[split_at:]
train_tokens = [tokenize(sentences[i]) for i in train_indices]
test_tokens = [tokenize(sentences[i]) for i in test_indices]
train_counts = Counter(word for sentence in train_tokens for word in sentence)
vocabulary = {word for word, count in train_counts.items() if count >= MIN_COUNT} | {UNK, END}

assert len(sentences) == 10_000 and len(set(sentence_ids)) == len(sentences)
assert len(train_tokens) == 8_000 and len(test_tokens) == 2_000
assert set(train_indices).isdisjoint(test_indices)
assert START not in vocabulary
assert any(count < MIN_COUNT for count in train_counts.values())

test_total = sum(map(len, test_tokens))
test_oov = sum(word not in vocabulary for sentence in test_tokens for word in sentence)
print(f"Corpus: {len(sentences):,} sentences; train: {len(train_tokens):,}; test: {len(test_tokens):,}")
print(f"Raw training word types: {len(train_counts):,}; prediction vocabulary: {len(vocabulary):,}")
print(f"Test tokens mapped to <UNK>: {test_oov:,}/{test_total:,} ({100 * test_oov / test_total:.2f}%)")
display(pd.DataFrame({
    "sentence ID": [sentence_ids[i] for i in train_indices[:5]],
    "sentence": [sentences[i] for i in train_indices[:5]],
    "tokens": train_tokens[:5],
}))

# %% [markdown]
# ## Reusable n-gram model
#
# For a history h of n-1 tokens, Laplace smoothing assigns
#
# **P(w | h) = [C(h, w) + 1] / [C(h) + |V|].**
#
# `C(h)` is the number of predictions made after h, not a separate count of h anywhere in the corpus. The prediction
# vocabulary contains `<UNK>` and `</s>` but never `<s>`. An unseen history has a uniform distribution over V.
#
# Training adds n-1 start and n-1 end tokens (one of each for unigrams). Sentence probabilities multiply the
# conditional probabilities of the words and closing end tokens. We calculate in log space to avoid numerical
# underflow; the ordinary probability is returned too.
#
# A sentence passed to the probability functions may be plain text or a line in the corpus format (ID, tab,
# sentence); the ID is removed and the text is tokenized exactly like the training data.
#
# Generation follows the brief: start from the start token(s) and sample the next word from the n-grams in the
# model that begin with the current history, stopping at `</s>`. Each candidate n-gram is weighted by its
# Laplace-smoothed probability, (C(h, w) + 1) / (C(h) + |V|). The denominator is the same for every candidate, so the
# weights are simply C(h, w) + 1.

# %%
class NGramLanguageModel:
    def __init__(self, order, vocabulary):
        if not isinstance(order, int) or isinstance(order, bool) or order < 1:
            raise ValueError("The n-gram order must be a positive integer.")
        if START in vocabulary or not {UNK, END}.issubset(vocabulary):
            raise ValueError("Vocabulary must contain <UNK> and </s>, but not <s>.")
        self.order = order
        self.vocabulary = tuple(sorted(vocabulary))
        self.vocabulary_set = set(self.vocabulary)
        self.counts = defaultdict(Counter)
        self.context_totals = Counter()
        self.sampling_tables = {}
        self.fitted = False

    def map_tokens(self, tokens):
        return [word if word in self.vocabulary_set else UNK for word in tokens]

    def events(self, tokens, end_count=None):
        if end_count is None:
            end_count = max(1, self.order - 1)
        prefix = [START] * (self.order - 1)
        padded = prefix + self.map_tokens(tokens) + [END] * end_count
        for i in range(len(prefix), len(padded)):
            history = tuple(padded[i - self.order + 1:i]) if self.order > 1 else ()
            yield history, padded[i]

    def fit(self, corpus):
        self.counts.clear()
        self.context_totals.clear()
        for sentence in corpus:
            for history, word in self.events(sentence):
                self.counts[history][word] += 1
                self.context_totals[history] += 1
        self.sampling_tables = {}
        for history, counts in self.counts.items():
            words, cumulative, total = [], [], 0
            for word, count in counts.items():
                words.append(word)
                total += count
                cumulative.append(total)
            self.sampling_tables[history] = (words, cumulative)
        self.fitted = True
        return self

    def probability(self, word, history=()):
        if not self.fitted:
            raise RuntimeError("Fit the language model before using it.")
        if len(history) != self.order - 1:
            raise ValueError(f"Expected a history of length {self.order - 1}.")
        if word == START:
            return 0.0
        word = word if word in self.vocabulary_set else UNK
        history = tuple(w if w == START or w in self.vocabulary_set else UNK for w in history)
        count = self.counts.get(history, {}).get(word, 0)
        return (count + 1) / (self.context_totals[history] + len(self.vocabulary))

    @staticmethod
    def prepare(sentence):
        identifier, separator, text = sentence.partition("\t")
        return tokenize(text if separator and identifier.strip().isdigit() else sentence)

    def sentence_log_probability(self, sentence):
        return sum(math.log(self.probability(word, history)) for history, word in self.events(self.prepare(sentence)))

    def sentence_probability(self, sentence):
        return math.exp(self.sentence_log_probability(sentence))

    def evaluate(self, corpus):
        log_probability, predictions = 0.0, 0
        for sentence in corpus:
            # One EOS per test sentence makes the scored targets identical for every model order.
            for history, word in self.events(sentence, end_count=1):
                log_probability += math.log(self.probability(word, history))
                predictions += 1
        if predictions == 0:
            raise ValueError("Evaluation requires at least one sentence.")
        return {"predicted tokens": predictions, "log probability": log_probability,
                "cross entropy (bits/token)": -log_probability / (predictions * math.log(2)),
                "perplexity": math.exp(-log_probability / predictions)}

    def sample_next(self, history, rng):
        if not self.fitted:
            raise RuntimeError("Fit the language model before generating.")
        history = tuple(history)
        total = self.context_totals[history]
        draw = rng.randrange(total + len(self.vocabulary))
        if draw < total:
            words, cumulative = self.sampling_tables[history]
            return words[bisect_right(cumulative, draw)]
        return self.vocabulary[draw - total]

    def generate(self, rng, max_words=30):
        if max_words < 1:
            raise ValueError("The generation length limit must be positive.")
        boundary = max(1, self.order - 1)
        generated = [START] * boundary
        for _ in range(max_words):
            history = tuple(generated[-(self.order - 1):]) if self.order > 1 else ()
            word = self.sample_next(history, rng)
            if word == END:
                return generated + [END] * boundary
            generated.append(word)
        history = tuple(generated[-(self.order - 1):]) if self.order > 1 else ()
        if self.sample_next(history, rng) == END:
            return generated + [END] * boundary
        return None

models, training_seconds = {}, {}
for order in (2, 3):
    start_time = time.perf_counter()
    models[order] = NGramLanguageModel(order, vocabulary).fit(train_tokens)
    training_seconds[order] = time.perf_counter() - start_time
    print(f"{order}-gram: {len(models[order].counts):,} histories; trained in {training_seconds[order]:.3f}s")

# %% [markdown]
# ## Checks on a small example
#
# With V = {a, b, `<UNK>`, `</s>`}, training on `a b` and `a a` gives C(a)=3 and C(a,b)=1.
# Therefore the bigram P(b | a) is (1+1)/(3+4) = 2/7. We also check normalization, an unseen history, unknown
# words, and orders 1 through 4, so the implementation is not hard-coded for bigrams and trigrams.

# %%
toy_vocab = {"a", "b", UNK, END}
toy = NGramLanguageModel(2, toy_vocab).fit([["a", "b"], ["a", "a"]])
assert math.isclose(toy.probability("b", ("a",)), 2 / 7)
assert math.isclose(toy.probability("b", ("b",)), 1 / 5)
assert math.isclose(toy.probability("a", (UNK,)), 1 / 4)
assert toy.probability("never_seen", ("a",)) == toy.probability(UNK, ("a",))
assert math.isclose(toy.sentence_probability("a b"), (3 / 6) * (2 / 7) * (2 / 5))

class FixedRandom:
    def __init__(self, value):
        self.value = value

    def randrange(self, stop):
        assert 0 <= self.value < stop
        return self.value


sampled = Counter(toy.sample_next(("a",), FixedRandom(draw)) for draw in range(7))
assert sampled == Counter({"a": 2, "b": 2, UNK: 1, END: 2})
unseen_history = Counter(toy.sample_next(("missing",), FixedRandom(draw)) for draw in range(4))
assert unseen_history == Counter({word: 1 for word in toy_vocab})

for order in range(1, 5):
    small = NGramLanguageModel(order, toy_vocab).fit([["a", "b"], ["a", "a"]])
    histories = list(small.counts) + [(UNK,) * (order - 1)]
    for history in histories:
        assert math.isclose(sum(small.probability(word, history) for word in toy_vocab), 1.0)
        assert small.probability(START, history) == 0
    small_rng = random.Random(SEED + order)
    generated = None
    while generated is None:
        generated = small.generate(small_rng, max_words=100)
    boundary_count = max(1, order - 1)
    assert generated[:boundary_count] == [START] * boundary_count
    assert generated[-boundary_count:] == [END] * boundary_count
    assert START not in generated[boundary_count:-boundary_count]
    assert END not in generated[boundary_count:-boundary_count]
    assert small.sentence_probability("unknown a") > 0
assert math.isclose(toy.sentence_probability("17\ta b"), toy.sentence_probability("a b"))
print("All probability, smoothing-sampler, unknown-word and orders 1-4 boundary checks passed (including corpus-format input).")

# %% [markdown]
# ## Sentence probabilities
#
# The first example is a held-out test line passed exactly as it appears in the corpus file (ID, tab, sentence).
# These examples use the same preprocessing as the corpus. A word outside the training vocabulary is assigned
# the `<UNK>` probability. Log probabilities remain usable for long sentences even when ordinary floating-point
# probabilities underflow to zero.

# %%
examples = [
    f"{sentence_ids[test_indices[0]]}\t{sentences[test_indices[0]]}",
    "The government announced a new policy.",
    "A completelyunseenword appears here.",
]
score_rows = []
for sentence in examples:
    for order, model in models.items():
        score_rows.append({"sentence": sentence, "model": f"{order}-gram",
                           "probability": model.sentence_probability(sentence),
                           "log probability": model.sentence_log_probability(sentence)})
display(pd.DataFrame(score_rows))

# %% [markdown]
# ## Held-out evaluation
#
# Perplexity is exp(-total log probability / number of predicted tokens); lower is better. We score every test
# word plus one `</s>` per sentence for both models. Extra trigram closing padding is not included in this metric,
# so bigram and trigram perplexities refer to identical prediction targets. Training perplexity is shown only as
# a reference, never as the measure used to choose the better model.

# %%
evaluation_rows = []
for order, model in models.items():
    for split_name, corpus in [("train", train_tokens), ("test", test_tokens)]:
        metrics = model.evaluate(corpus)
        evaluation_rows.append({"model": f"{order}-gram", "split": split_name, **metrics})
evaluation = pd.DataFrame(evaluation_rows)
display(evaluation.round(4))

coverage_rows = []
for order, model in models.items():
    events = [event for sentence in test_tokens for event in model.events(sentence, end_count=1)]
    coverage_rows.append({
        "model": f"{order}-gram",
        "unseen test histories (%)": 100 * sum(history not in model.counts for history, _ in events) / len(events),
        "unseen test n-grams (%)": 100 * sum(model.counts.get(history, {}).get(word, 0) == 0
                                           for history, word in events) / len(events),
        "observed training n-grams": sum(len(counts) for counts in model.counts.values()),
    })
coverage = pd.DataFrame(coverage_rows)
display(coverage.round(2))

fig, ax = plt.subplots(figsize=(7, 4))
evaluation.pivot(index="model", columns="split", values="perplexity").plot.bar(ax=ax, rot=0)
ax.set(title="Laplace-smoothed n-gram perplexity", xlabel="Model", ylabel="Perplexity (lower is better)")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Part 2: Generate 10 sentences per model
#
# Each sentence starts with n-1 `<s>` tokens (one for the bigram, two for the trigram). The next word is sampled
# from the n-grams that begin with the current history, weighted by their Laplace-smoothed probability, and
# generation stops as soon as `</s>` is sampled. Laplace smoothing across the full 8,876-word vocabulary can make
# raw samples thousands of words long, so we show samples conditioned on ending within 30 content words. Any longer
# attempt is rejected and resampled; we never force `</s>` or truncate a displayed sentence. This length conditioning
# is disclosed and attempt counts are reported. `<UNK>` is left visible rather than replaced with invented words.

# %%
generated_rows = []
for order, model in models.items():
    seed = SEED * 100 + order
    rng = random.Random(seed)
    print(f"\n{order}-gram model (seed {seed})")
    attempts = 0
    for number in range(1, 11):
        generated = None
        while generated is None:
            if attempts >= 100_000:
                raise RuntimeError(f"Could not generate 10 sentences within the 30-word limit for the {order}-gram.")
            generated = model.generate(rng, max_words=30)
            attempts += 1
        boundary = order - 1
        assert generated[:boundary] == [START] * boundary and generated[-boundary:] == [END] * boundary
        sentence = " ".join(generated)
        print(f"{number:2}. {sentence}")
        generated_rows.append({"model": f"{order}-gram", "number": number,
                               "words": len(generated) - 2 * boundary, "generated sentence": sentence})
    print(f"Accepted 10 examples from {attempts:,} draws; rejected samples that exceeded 30 content words.")
assert len(generated_rows) == 20
display(pd.DataFrame(generated_rows).groupby("model")["words"].describe()[["mean", "min", "max"]].round(1))

# %% [markdown]
# ### Unigram check
#
# The model also supports unigrams, so we follow the notes for that case. After the single `<s>` has been chosen as
# the beginning, `<s>` is not part of the unigram probability mass (it is not in the prediction vocabulary and never
# appears as a predicted word). Every unigram sentence starts with one `<s>` and ends with one `</s>`.

# %%
unigram = NGramLanguageModel(1, vocabulary).fit(train_tokens)
assert START not in unigram.counts[()] and unigram.probability(START) == 0
unigram_rng = random.Random(SEED * 100 + 1)
for number in range(1, 4):
    generated = None
    while generated is None:
        generated = unigram.generate(unigram_rng, max_words=30)
    assert generated[0] == START and generated[-1] == END
    assert generated.count(START) == 1 and generated.count(END) == 1
    print(f"{number}. {' '.join(generated)}")

# %% [markdown]
# ## Comparison and interpretation
# The table and paragraph below use the results of this run rather than assuming that a larger n is better.

# %%
test_results = evaluation[evaluation["split"] == "test"].set_index("model")
bigram_pp = test_results.loc["2-gram", "perplexity"]
trigram_pp = test_results.loc["3-gram", "perplexity"]
best = "bigram" if bigram_pp < trigram_pp else "trigram" if trigram_pp < bigram_pp else "neither (a tie)"
print(f"Test perplexity: bigram = {bigram_pp:.2f}; trigram = {trigram_pp:.2f}.")
print(f"The lower-perplexity model on this fixed test split is: {best}.")
print("Both scores use the same vocabulary and the same test-word and sentence-end targets.")

# %% [markdown]
# On our split the bigram is clearly better: test perplexity is about 1,141 for the bigram against about 4,463 for
# the trigram (10.2 vs 12.1 bits per token). The trigram also fits the training data worse (about 2,875 vs 1,012),
# which tells us the problem is not overfitting but data sparsity under add-one smoothing.
#
# A trigram has more context, but it also needs many more observations. In our run 31% of the two-word test histories
# never appeared in training and 69% of the test trigrams were unseen, compared with 0% unseen histories and 31%
# unseen bigrams for the bigram model. When a two-word history is rare or unseen,
# add-one smoothing spends a large share of the probability on words that never followed it. Our coverage table
# helps explain the measured result: a higher unseen-history rate means the model is more often predicting almost
# uniformly. More context therefore does not automatically mean a better test score on only 8,000 training sentences.
#
# Generated examples are qualitative, length-conditioned samples. They show local word associations but do not
# establish sentence-level meaning. The trigram has more context, while its held-out perplexity is worse because
# sparse histories are common in this small corpus. Perplexity on the full held-out set is the quantitative
# comparison; the generated examples are illustrative, not proof of quality.
#
# `<UNK>` prevents zero probability for new words, but also combines many unrelated words into one category.
# The reported perplexities describe this mapped vocabulary, not a model that can distinguish every unseen word.
# Results may differ on another split or with a different vocabulary threshold. A larger training corpus and
# interpolation or a more suitable smoother could improve the models, but both submitted models deliberately
# retain the required Laplace smoothing.
#
# ## Submission check
# - Generic n-gram implementation, used for bigrams and trigrams: included.
# - Preprocessing, 80/20 split, training-only vocabulary and unknown words: included.
# - Sentence probability functions and held-out evaluation: included.
# - Ten generated sentences from each model, sampled from n-grams starting at `<s>` until `</s>`, with n-1 boundary tokens: included (conditioned on length <= 30; retries reported).
# - Unigram generation notes (single `<s>`/`</s>`, `<s>` excluded from the unigram mass): checked.
# - Comparative results, explanation, seeds and executed cell outputs: included.
