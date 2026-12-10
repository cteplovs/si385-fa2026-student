# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "matplotlib>=3.9",
#     "numpy>=2.0",
#     "pandas>=3.0.5",
#     "spacy>=3.8.18",
#     "en_core_web_md @ https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def title(mo):
    mo.md(r"""
    # SI 385: Data Exploration

    ## Session 24: Text as data beyond SI 345: spaCy pipelines, word vectors and semantic scales

    ### Dr. Chris Teplovs, School of Information, University of Michigan

    Monday, November 30, 2026

    The reading due today is *spaCy 101* in the spaCy documentation.

    ---

    ### Today you will be able to

    - Run a spaCy pipeline on a text and read its tokens, lemmas, parts of speech and entities,
      and say which of the steps you did by hand with NLTK in SI 345 each one replaces
    - Explain what a word vector is, find a word's nearest neighbours, and say what the
      similarity between two vectors does and does not measure
    - Build a semantic scale from two lists of seed words, place documents and people on it, and
      check whether it measures the idea its seed words name

    ### The main idea

    A word vector places each word near the words that are used in similar contexts, so a scale
    built from seed words places a text by how close its words are to the seed words, whether or
    not it uses the seed words themselves. A scale can therefore separate two groups clearly and
    still be measuring something other than the idea its seed words name, and to find out which,
    you have to look at the words that move texts along the scale.

    ### Timing

    | Part | Minutes |
    |---|---:|
    | The spaCy pipeline | 4 |
    | Words as vectors | 9 |
    | A semantic scale | 6 |
    | Today's question, in teams | 35 |
    | After the question: five scales together | 10 |
    """)
    return


@app.cell
def imports():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import spacy

    return mo, np, pd, plt, spacy


@app.cell(hide_code=True)
def data_helper(pd):
    import urllib.request
    from io import BytesIO
    from pathlib import Path

    REMOTE = ("https://raw.githubusercontent.com/"
              "cteplovs/si385-fa2026-student/main/data/")


    def _course_bytes(name):
        """Return a path to the local copy of a course data file, or its bytes from GitHub.

        The copy in the course folder is the one to prefer, and it is what you get if you are
        running this the documented way. The fallback to the public repository is there so that
        the notebook also runs on molab, provided you have a network.
        """
        try:
            local = Path(__file__).resolve().parents[2] / "data" / name
            if local.exists():
                return local
        except (NameError, IndexError, OSError):
            pass
        with urllib.request.urlopen(REMOTE + name) as response:
            return BytesIO(response.read())


    def course_csv(name):
        """Read one of the course CSV files."""
        return pd.read_csv(_course_bytes(name))


    def course_parquet(name):
        """Read one of the course Parquet files."""
        return pd.read_parquet(_course_bytes(name))

    return course_csv, course_parquet


@app.cell
def palette():
    # Okabe and Ito's colours, which stay distinct for the common forms of colour blindness.
    PARTY_COLOURS = {"Democrat": "#0072B2", "Republican": "#D55E00"}
    return (PARTY_COLOURS,)


@app.cell(hide_code=True)
def hidden_code_note(mo):
    mo.md(r"""
    ### Hidden and visible code, and the code on its own

    The code you need to follow today's analysis is visible. Code that only draws a chart, loads a
    file or defines a helper function is hidden, and you see only its output. You are welcome to
    reveal any of it. To show or hide one cell's code, click the cell and press Ctrl+H (⌘H on a
    Mac), or hover over the cell, open its menu with the **⋯** button, and choose
    **Show code**. To show all of it at once, open the command palette with
    Ctrl+K (⌘K on a Mac) and choose **Show all code**. The notebook is also a plain Python file, so
    you can read every cell by opening `L24_spacy_word_vectors.py` in any text editor.

    The teaching ends with a section headed *The code on its own*, which uses only spaCy, NumPy
    and pandas, starts from a data frame of texts, and builds a scale without any controls, so that
    you can copy it into your project or another notebook.
    """)
    return


@app.cell
def load_model(spacy):
    # The medium English model, for the pipeline. Its word vectors are replaced below.
    nlp = spacy.load("en_core_web_md")
    nlp.pipe_names
    return (nlp,)


@app.cell(hide_code=True)
def pipeline_intro(mo):
    mo.md(r"""
    ## The spaCy pipeline

    In SI 345 you tokenized a text with `word_tokenize`, tagged it with `pos_tag`, passed each tag
    to the `WordNetLemmatizer`, removed stopwords against a list, and found entities with
    `ne_chunk`, one step at a time and each with its own input format. spaCy runs the same steps
    as a pipeline: you call `nlp` on a text once, and it returns a `Doc` whose tokens already have
    a lemma, a part of speech, a stopword flag and, where one applies, an entity label. The names
    of the steps are listed above.

    Type a sentence of your own into the box below.
    """)
    return


@app.cell
def sentence_control(mo):
    sentence = mo.ui.text(
        value="The congresswoman from Michigan met the Speaker in Washington on Tuesday to "
              "discuss the farm bill.",
        full_width=True, label="A sentence")
    sentence
    return (sentence,)


@app.cell
def sentence_tokens(nlp, pd, sentence):
    sentence_doc = nlp(sentence.value)
    sentence_table = pd.DataFrame(
        [{"token": _t.text, "lemma": _t.lemma_, "part of speech": _t.pos_,
          "stopword": _t.is_stop, "entity": _t.ent_type_} for _t in sentence_doc])
    sentence_table
    return (sentence_doc,)


@app.cell(hide_code=True)
def sentence_entities(mo, sentence_doc):
    mo.md(
        "The entities in your sentence are "
        + (", ".join(f"*{_e.text}* ({_e.label_})" for _e in sentence_doc.ents) or "none")
        + ". The labels are explained by `spacy.explain`, so that `spacy.explain(\"GPE\")` "
          "returns *\"Countries, cities, states\"*."
    )
    return


@app.cell(hide_code=True)
def vectors_intro(mo):
    mo.md(r"""
    ## Words as vectors

    A word vector is a list of 300 numbers for one word, trained on a large body of web text so
    that words used in similar contexts have similar vectors. The similarity of two words is the
    cosine of the angle between their vectors, which is 1 for two vectors that point the same way
    and near 0 for two that are unrelated. Similar contexts are not the same thing as similar
    meanings: *hot* and *cold* are used in almost the same sentences, so their vectors are close.

    ### The vectors in this notebook

    The medium model we loaded above has vectors, but it keeps only 20,000 rows of them for its
    684,830 words, and many common words share a row. Two words that share a row have a similarity
    of exactly 1, however different they are, and a scale cannot tell them apart. spaCy's large
    model, `en_core_web_lg`, has a separate vector for every word, but it is a 400 MB download, so
    we took its vectors for the 10,939 words that appear at least five times in today's tweets and
    are not stopwords, and saved them in `data/tweet_word_vectors.parquet`, which is 9 MB. The
    script that made the file is `scripts/make_tweet_vectors.py` in the instructors' repository.
    We load them into a blank English pipeline, `vectors_nlp`, which has spaCy's
    tokenizer and stopword list but none of the trained steps, so that `.vector` and
    `.similarity` work as they do in any spaCy pipeline. We keep `nlp` for the pipeline above.

    After that, we compare the two sets of vectors on a few pairs of words.
    """)
    return


@app.cell
def load_vectors(course_parquet, spacy):
    from spacy.vectors import Vectors

    _table = course_parquet("tweet_word_vectors.parquet")
    vectors_nlp = spacy.blank("en")
    for _w in _table["word"]:
        vectors_nlp.vocab.strings.add(_w)
    vectors_nlp.vocab.vectors = Vectors(strings=vectors_nlp.vocab.strings,
                                        data=_table.drop(columns="word").to_numpy("float32"),
                                        keys=_table["word"].tolist())
    print(f"{len(_table):,} words with a vector each")
    return (vectors_nlp,)


@app.cell
def vector_comparison(nlp, np, pd, vectors_nlp):
    _md_rows = np.unique(nlp.vocab.vectors.data, axis=0).shape[0]
    print(f"The medium model has {_md_rows:,} distinct vectors among its "
          f"{nlp.vocab.vectors.shape[0]:,} rows.")
    pd.DataFrame(
        [{"pair": f"{_a} and {_b}",
          "medium model": round(nlp.vocab[_a].similarity(nlp.vocab[_b]), 3),
          "large model, from the file": round(vectors_nlp.vocab[_a].similarity(
              vectors_nlp.vocab[_b]), 3)}
         for _a, _b in [("dog", "cat"), ("tax", "bill"), ("hot", "cold"), ("farm", "families"),
                        ("gun", "police"), ("gun", "violence")]])
    return


@app.cell(hide_code=True)
def neighbours_intro(mo):
    mo.md(r"""
    Type a word below to see the fifteen words, among the 10,939 in the file, whose vectors are
    closest to it.
    """)
    return


@app.cell
def word_control(mo):
    word = mo.ui.text(value="border", label="A word")
    word
    return (word,)


@app.cell
def word_neighbours(mo, np, pd, vectors_nlp, word):
    def nearest(text, n=15):
        """The n words whose vectors are closest to the vector of `text`, with their similarity."""
        _lexeme = vectors_nlp.vocab[text.strip().lower()]
        if not _lexeme.has_vector:
            return None
        # The closest vector is the word's own, so we ask for one more and drop it.
        _keys, _, _scores = vectors_nlp.vocab.vectors.most_similar(
            np.asarray([_lexeme.vector]), n=n + 1)
        return pd.DataFrame({"word": [vectors_nlp.vocab.strings[_k] for _k in _keys[0][1:]],
                             "similarity": _scores[0][1:].round(3)})


    _neighbours = nearest(word.value)
    (_neighbours if _neighbours is not None
     else mo.md(f"*{word.value}* is not among the 10,939 words in the file."))
    return


@app.cell(hide_code=True)
def dimensions_intro(mo):
    mo.md(r"""
    ### The size of a vector

    Our vectors have 300 numbers each, which is the size of the classic word vectors, such as
    word2vec and GloVe. The models on Hugging Face that produce a vector for a whole sentence or
    passage, rather than one word, mostly use more. The sizes below are each model's `hidden_size`
    in its `config.json` on Hugging Face, checked on November 28, 2026.
    """)
    return


@app.cell(hide_code=True)
def dimensions_table(pd):
    pd.DataFrame([
        ("spaCy en_core_web_lg (today's vectors)", "a word", 300),
        ("word2vec, Google News", "a word", 300),
        ("GloVe, Wikipedia and Gigaword", "a word", "50 to 300"),
        ("sentence-transformers/all-MiniLM-L6-v2", "a sentence or passage", 384),
        ("BAAI/bge-small-en-v1.5", "a sentence or passage", 384),
        ("sentence-transformers/all-mpnet-base-v2", "a sentence or passage", 768),
        ("google-bert/bert-base-uncased", "each token in its context", 768),
        ("nomic-ai/nomic-embed-text-v1.5", "a sentence or passage", 768),
        ("BAAI/bge-large-en-v1.5", "a sentence or passage", 1024),
        ("intfloat/e5-large-v2", "a sentence or passage", 1024),
        ("Qwen/Qwen3-Embedding-0.6B", "a sentence or passage", 1024),
        ("Qwen/Qwen3-Embedding-8B", "a sentence or passage", 4096),
    ], columns=["model", "one vector for", "numbers in each vector"])
    return


@app.cell(hide_code=True)
def distance_intro(mo):
    mo.md(r"""
    ### Cosine similarity, Euclidean distance and Manhattan distance

    There are three common ways to compare two vectors. *Euclidean* distance is the length of the
    straight line from the tip of one to the tip of the other, and *Manhattan* distance is the sum
    of the differences along each axis, the distance you would walk on a grid of streets. Both
    depend on how long the vectors are. *Cosine similarity* depends only on the angle between
    them, so two vectors that point the same way have a similarity of 1 whatever their lengths.

    The figure below draws two vectors in two dimensions. Move the sliders to change the angle
    between them and the length of the orange one, and watch which of the three measures change.
    """)
    return


@app.cell
def distance_controls(mo):
    distance_angle = mo.ui.slider(0, 180, step=5, value=30, label="angle between them (degrees)")
    distance_length = mo.ui.slider(0.25, 4, step=0.25, value=1, label="length of the orange vector")
    mo.vstack([distance_angle, distance_length])
    return distance_angle, distance_length


@app.cell(hide_code=True)
def distance_figure(distance_angle, distance_length, mo, np, plt):
    _a = np.array([2.0, 0.5])
    _theta = np.arctan2(_a[1], _a[0]) + np.radians(distance_angle.value)
    _b = distance_length.value * np.linalg.norm(_a) * np.array([np.cos(_theta), np.sin(_theta)])
    _cos = _a @ _b / (np.linalg.norm(_a) * np.linalg.norm(_b))
    _euclid = np.linalg.norm(_a - _b)
    _manhattan = np.abs(_a - _b).sum()

    _fig, _ax = plt.subplots(figsize=(6, 5))
    for _v, _c in [(_a, "#0072B2"), (_b, "#E69F00")]:
        _ax.annotate("", xy=_v, xytext=(0, 0),
                     arrowprops={"arrowstyle": "-|>", "color": _c, "lw": 2.5})
    # Euclidean: the straight line between the tips.
    _ax.plot([_a[0], _b[0]], [_a[1], _b[1]], color="#CC79A7", lw=2, ls="--",
             label=f"Euclidean distance {_euclid:.2f}")
    # Manhattan: along one axis, then the other.
    _ax.plot([_a[0], _b[0], _b[0]], [_a[1], _a[1], _b[1]], color="#009E73", lw=2, ls=":",
             label=f"Manhattan distance {_manhattan:.2f}")
    # Cosine: the angle at the origin.
    _arc = np.linspace(np.arctan2(_a[1], _a[0]), _theta, 50)
    _ax.plot(0.6 * np.cos(_arc), 0.6 * np.sin(_arc), color="black", lw=1.5,
             label=f"cosine similarity {_cos:.2f}")
    _lim = 1.15 * max(np.abs(np.r_[_a, _b]).max(), 2.2)
    _ax.set_xlim(-_lim, _lim)
    _ax.set_ylim(-_lim, _lim)
    _ax.axhline(0, color="#bbbbbb", lw=0.8)
    _ax.axvline(0, color="#bbbbbb", lw=0.8)
    _ax.set_aspect("equal")
    _ax.legend(loc="lower left", fontsize=9)
    _ax.set_title("Two vectors, and three ways to compare them")
    _fig.tight_layout()
    mo.as_html(_fig)
    return


@app.cell(hide_code=True)
def distance_note(mo):
    mo.md(r"""
    With the angle at 0, the two vectors point the same way, so the cosine similarity stays at 1
    as you change the length, while both distances grow. For text this matters because a vector's
    length is often a matter of how much text there is rather than what it is about. A vector of
    word counts doubles in length if you paste a document twice, and the average of many word
    vectors is shorter than the average of a few, since the words point in different directions
    and partly cancel. We see both effects in the tweets below, after we load them, and the scale
    in this notebook uses cosine for that reason.
    """)
    return


@app.cell(hide_code=True)
def scale_intro(mo):
    mo.md(r"""
    ## A semantic scale

    Two lists of seed words define a direction: the average of the vectors of the first list,
    minus the average of the second. A word's position on the scale is the cosine between its
    vector and that direction, so a word close to the first list scores above 0 and a word close
    to the second scores below it. A text's position is the position of the average of its words'
    vectors, using only the words that are not stopwords and have a vector.

    The data are 86,460 tweets from the accounts of the 433 members of the US House of
    Representatives in the collection, almost all of them with 200 tweets, and each labelled with
    the member's party. They come from the GitHub repository
    [chouhbik/Sentiment-Analysis-of-Tweets](https://github.com/chouhbik/Sentiment-Analysis-of-Tweets),
    which does not say when they were collected. We remove links, `@` mentions, `#` signs and the
    `RT` that marks a retweet, lower-case the text, and then average each member's tweets to place the member on the
    scale. The tokenizer is the only step we need for that, so we run `vectors_nlp.tokenizer`,
    which takes seconds, rather than the whole of `nlp`, which would take minutes.
    """)
    return


@app.cell
def load_tweets(course_csv, np, pd, vectors_nlp):
    tweets = course_csv("ExtractedTweets.csv")
    tweets["text"] = (tweets["Tweet"].str.replace(r"https?://\S+|@\w+|^RT\b|#", "", regex=True)
                      .str.lower())

    # For each tweet: its content words, and the average of their vectors.
    _words, _vectors = [], []
    for _doc in vectors_nlp.tokenizer.pipe(tweets["text"], batch_size=2000):
        _kept = [_t for _t in _doc if _t.is_alpha and not _t.is_stop and _t.has_vector]
        _words.append([_t.text for _t in _kept])
        _vectors.append(np.mean([_t.vector for _t in _kept], axis=0) if _kept
                        else np.zeros(300, dtype="float32"))
    tweets["words"] = _words
    tweets["content_words"] = tweets["words"].map(len)
    tweets["vector_length"] = np.linalg.norm(np.vstack(_vectors), axis=1)

    # Each member's position is computed from the average of their tweets' vectors.
    member_vectors = pd.DataFrame(np.vstack(_vectors)).groupby(tweets["Handle"]).mean()
    members = (tweets.groupby("Handle").agg(party=("Party", "first"), tweets=("Tweet", "size"))
               .loc[member_vectors.index])
    print(f"{len(tweets):,} tweets from {len(members)} members: "
          + ", ".join(f"{_n} {_p}s" for _p, _n in members["party"].value_counts().items()))
    return member_vectors, members, tweets


@app.cell(hide_code=True)
def length_intro(mo):
    mo.md(r"""
    ### Length and direction in the tweets

    The first table below groups the tweets by how many content words they have, and gives the
    average length of a tweet's vector in each group. The second compares the members by the
    counts of the words they used, with each of the three measures, and gives the share of members
    whose nearest member, by that measure, is of the same party, and the member who is nearest to
    the most others.
    """)
    return


@app.cell
def length_tables(members, mo, np, pd, tweets):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import pairwise_distances

    _with_words = tweets[tweets["content_words"] > 0]
    _by_length = (_with_words.groupby(pd.cut(_with_words["content_words"], [0, 1, 3, 6, 10, 60],
                                             labels=["1", "2 or 3", "4 to 6", "7 to 10",
                                                     "more than 10"]), observed=True)
                  .agg(tweets=("vector_length", "size"),
                       vector_length=("vector_length", "mean"))
                  .rename_axis("content words").round(2))

    # One row per member: how many times they used each content word.
    _docs = tweets.groupby("Handle")["words"].sum().loc[members.index].map(" ".join)
    _counts = CountVectorizer(token_pattern=r"\S+").fit_transform(_docs)
    _totals = np.asarray(_counts.sum(axis=1)).ravel()
    _rows = []
    for _metric in ["euclidean", "manhattan", "cosine"]:
        _d = pairwise_distances(_counts, metric=_metric)
        np.fill_diagonal(_d, np.inf)
        _nearest = _d.argmin(axis=1)
        _hub = np.bincount(_nearest).argmax()
        _rows.append({
            "measure": _metric,
            "nearest member is of the same party": f"{(members['party'].to_numpy()[_nearest] == members['party'].to_numpy()).mean():.0%}",
            "member nearest to the most others": members.index[_hub],
            "their words": int(_totals[_hub]),
            "members they are nearest to": int((_nearest == _hub).sum())})
    print(f"Content words per member: median {int(np.median(_totals)):,}")
    mo.vstack([_by_length, pd.DataFrame(_rows).set_index("measure")])
    return


@app.cell(hide_code=True)
def length_note(mo):
    mo.md(r"""
    A tweet's vector gets shorter as the tweet gets longer, so a distance that depends on length
    would place a one-word tweet and a ten-word tweet on the same topic far apart. Among the
    members, Euclidean distance and cosine similarity give much the same result, because all but
    one member used between about 1,000 and 2,100 content words. The exception is
    `collinpeterson`, who has only 80 tweets in the collection. By Manhattan distance he is the
    nearest member to almost everyone, because his short list of counts is close to every other
    list, and the nearest member is then of the same party only about as often as two members
    drawn at random would be. Cosine similarity compares only the proportions in which members use
    the words, so how much a member wrote makes no difference to whom they are nearest.
    """)
    return


@app.cell(hide_code=True)
def scale_helpers(PARTY_COLOURS, member_vectors, members, np, pd, plt, tweets, vectors_nlp):
    from collections import Counter

    # How often each party uses each content word, per 10,000 content words.
    _counts = {_p: Counter(_w for _ws in tweets.loc[tweets["Party"] == _p, "words"] for _w in _ws)
               for _p in PARTY_COLOURS}
    word_rates = pd.DataFrame({_p: pd.Series(_c) / sum(_c.values()) * 10_000
                               for _p, _c in _counts.items()}).fillna(0)


    def seed_list(text):
        """Split a comma-separated list of seed words, and set aside those without a vector."""
        _all = [_w.strip().lower() for _w in text.split(",") if _w.strip()]
        return ([_w for _w in _all if vectors_nlp.vocab[_w].has_vector],
                [_w for _w in _all if not vectors_nlp.vocab[_w].has_vector])


    def scale_direction(first, second):
        """The unit vector from the average of the second list towards the average of the first."""
        _d = (np.mean([vectors_nlp.vocab[_w].vector for _w in first], axis=0)
              - np.mean([vectors_nlp.vocab[_w].vector for _w in second], axis=0))
        return _d / np.linalg.norm(_d)


    def place_members(direction):
        """Each member's position: the cosine between their average vector and the direction."""
        _v = member_vectors.to_numpy()
        _cos = _v @ direction / np.linalg.norm(_v, axis=1)
        return members.assign(position=_cos)


    def party_gap(placed):
        """Republican mean minus Democratic mean, in standard deviations of all members."""
        _means = placed.groupby("party")["position"].mean()
        return (_means["Republican"] - _means["Democrat"]) / placed["position"].std()


    def plot_parties(placed, title):
        _fig, _ax = plt.subplots(figsize=(8, 3))
        _bins = np.linspace(placed["position"].min(), placed["position"].max(), 40)
        for _p, _c in PARTY_COLOURS.items():
            _ax.hist(placed.loc[placed["party"] == _p, "position"], bins=_bins, alpha=0.6,
                     color=_c, label=_p)
        _ax.set_xlabel("position on the scale (towards the first list is to the right)")
        _ax.set_ylabel("members")
        _ax.set_title(title)
        _ax.legend()
        _fig.tight_layout()
        return _fig


    def word_pull(direction, n=12, min_rate=2):
        """The words that move the parties apart on the scale.

        A word's pull is its position on the scale times the difference between how often
        Republicans and Democrats use it, so a word with a large positive pull moves Republicans
        towards the first list relative to Democrats, and one with a large negative pull moves
        Democrats there. Words used fewer than `min_rate` times per 10,000 by both parties are
        left out.
        """
        _rates = word_rates[(word_rates >= min_rate).any(axis=1)]
        _v = np.vstack([vectors_nlp.vocab[_w].vector for _w in _rates.index])
        _position = _v @ direction / np.linalg.norm(_v, axis=1)
        _table = _rates.round(1).assign(
            position=_position.round(3),
            pull=(_position * (_rates["Republican"] - _rates["Democrat"])).round(2))
        _table = _table.rename(columns={"Democrat": "Democrats per 10k",
                                        "Republican": "Republicans per 10k"})
        return (_table.sort_values("pull", ascending=False).head(n),
                _table.sort_values("pull").head(n))

    return party_gap, place_members, plot_parties, scale_direction, seed_list, word_pull


@app.cell
def demo_controls(mo):
    demo_first = mo.ui.text(value="angry, outrage, disgrace, shameful, attack", full_width=True,
                            label="First list")
    demo_second = mo.ui.text(value="happy, proud, celebrate, congratulations, wonderful",
                             full_width=True, label="Second list")
    mo.vstack([demo_first, demo_second])
    return demo_first, demo_second


@app.cell
def demo_scale(
    demo_first,
    demo_second,
    mo,
    party_gap,
    place_members,
    plot_parties,
    scale_direction,
    seed_list,
):
    demo_a, _missing_a = seed_list(demo_first.value)
    demo_b, _missing_b = seed_list(demo_second.value)
    mo.stop(not demo_a or not demo_b, mo.md("*Each list needs at least one word with a vector.*"))
    demo_direction = scale_direction(demo_a, demo_b)
    demo_placed = place_members(demo_direction)
    mo.vstack([
        plot_parties(demo_placed, f"{demo_a[0]} … against {demo_b[0]} …"),
        mo.md(f"Republicans sit **{party_gap(demo_placed):+.2f}** standard deviations from "
              "Democrats on this scale, where a positive gap is towards the first list."
              + (f" Words without a vector, left out: {', '.join(_missing_a + _missing_b)}."
                 if _missing_a + _missing_b else "")),
    ])
    return (demo_direction,)


@app.cell(hide_code=True)
def demo_pull_intro(mo):
    mo.md(r"""
    The gap above does not show why the parties differ, but the two tables below do. Each lists
    the words, among those either party uses at least twice per 10,000 words, that move one party
    towards the first list relative to the other. A word that appears in neither seed list can
    still move members a long way, if its vector is close to a seed word's and one party uses it
    much more than the other.
    """)
    return


@app.cell
def demo_pull(demo_direction, mo, word_pull):
    _towards_rep, _towards_dem = word_pull(demo_direction)
    mo.hstack([mo.vstack([mo.md("**Put Republicans nearer the first list than Democrats**"), _towards_rep]),
               mo.vstack([mo.md("**Put Democrats nearer the first list than Republicans**"), _towards_dem])],
              widths="equal")
    return


@app.cell(hide_code=True)
def code_intro(mo):
    mo.md(r"""
    ### The code on its own

    The code below builds a scale from two seed lists and places each person on it. It starts
    from a spaCy pipeline `nlp` with word vectors and a data frame `texts` with a column `text`
    and a column `person`.
    """)
    return


@app.cell
def code_alone(tweets, vectors_nlp):
    def _code_alone(nlp, texts, first, second):
        # `nlp` is any spaCy pipeline with word vectors, such as spacy.load("en_core_web_lg").
        import numpy as np
        import pandas as pd

        def average_vector(words):
            return np.mean([nlp.vocab[w].vector for w in words], axis=0)

        direction = average_vector(first) - average_vector(second)
        direction = direction / np.linalg.norm(direction)

        def text_vector(doc):
            kept = [t.vector for t in doc if t.is_alpha and not t.is_stop and t.has_vector]
            return np.mean(kept, axis=0) if kept else np.zeros(300, dtype="float32")

        vectors = np.vstack([text_vector(d)
                             for d in nlp.tokenizer.pipe(texts["text"].str.lower())])
        per_person = pd.DataFrame(vectors, index=texts.index).groupby(texts["person"]).mean()
        v = per_person.to_numpy()
        return (v @ direction / np.linalg.norm(v, axis=1)).round(3)


    _code_alone(vectors_nlp, tweets.head(400).rename(columns={"Handle": "person"}),
                ["angry", "outrage"], ["happy", "proud"])
    return


@app.cell(hide_code=True)
def question(mo):
    mo.md(r"""
    ---
    ## Today's question

    **A political reporter wants to place every member of the House on a scale built from word
    vectors of their tweets, such as one from *security* to *care*, and to describe each party by
    where its members fall. Does a scale built this way measure the idea its seed words name? Each
    of you will build one scale before your team decides.**

    Your team's time is for talking through the problem, trying out ideas, and helping each other
    with the code. Each of you should run the code on your own laptop and build your own scale,
    on an idea of your choosing, with two lists of at least four seed words each. Your team should
    decide together what to tell the reporter, but the answer you submit is your own.

    In Step 1 you will choose your seed words, in Step 2 place the members on your scale, and in
    Step 3 check what your scale measures in two ways. In Step 4 you will write your answer.
    """)
    return


@app.cell
def step1_choose(mo):
    # Step 1: choose the idea for your scale and write two lists of seed words, separated by
    # commas. Use at least four words in each list, and choose a different idea from your
    # teammates.
    answer_first = mo.ui.text(value="", full_width=True, label="First list")
    answer_second = mo.ui.text(value="", full_width=True, label="Second list")
    mo.vstack([answer_first, answer_second])
    return answer_first, answer_second


@app.cell
def step2_place(
    answer_first,
    answer_second,
    mo,
    party_gap,
    place_members,
    plot_parties,
    scale_direction,
    seed_list,
):
    # Step 2: place the 433 members on your scale.
    my_first, _missing_first = seed_list(answer_first.value)
    my_second, _missing_second = seed_list(answer_second.value)
    mo.stop(len(my_first) < 4 or len(my_second) < 4,
            mo.md("*Write at least four words with a vector in each list in Step 1.*"
                  + (f" Words without a vector: {', '.join(_missing_first + _missing_second)}."
                     if _missing_first + _missing_second else "")))
    my_direction = scale_direction(my_first, my_second)
    my_placed = place_members(my_direction)
    mo.vstack([
        plot_parties(my_placed, f"{', '.join(my_first)} against {', '.join(my_second)}"),
        mo.md(f"Republicans sit **{party_gap(my_placed):+.2f}** standard deviations from "
              "Democrats on your scale, where a positive gap is towards your first list."
              + (f" Words without a vector, left out: {', '.join(_missing_first + _missing_second)}."
                 if _missing_first + _missing_second else "")),
    ])
    return my_direction, my_first, my_placed, my_second


@app.cell
def step2_ends(my_placed, pd):
    # The ten members at each end of your scale.
    pd.concat({"towards your first list": my_placed.nlargest(10, "position")
               .reset_index()[["Handle", "party", "position"]],
               "towards your second list": my_placed.nsmallest(10, "position")
               .reset_index()[["Handle", "party", "position"]]}, axis=1).round(3)
    return


@app.cell
def step3_counts(my_first, my_placed, my_second, np, pd, tweets):
    # Step 3, first check: count the seed words themselves, as you did in SI 345. A member's
    # count score is (first-list words - second-list words) / (all seed words + 1).
    _first, _second = set(my_first), set(my_second)
    _per_tweet = pd.DataFrame({
        "Handle": tweets["Handle"],
        "first": tweets["words"].map(lambda _ws: sum(_w in _first for _w in _ws)),
        "second": tweets["words"].map(lambda _ws: sum(_w in _second for _w in _ws))})
    _per_member = _per_tweet.groupby("Handle")[["first", "second"]].sum().loc[my_placed.index]
    my_counts = my_placed.assign(
        count_score=(_per_member["first"] - _per_member["second"])
        / (_per_member["first"] + _per_member["second"] + 1),
        seed_words_used=_per_member["first"] + _per_member["second"])
    _r = np.corrcoef(my_counts["position"], my_counts["count_score"])[0, 1]
    print(f"Correlation between the vector scale and the count score: {_r:.2f}")
    print(f"Members who used none of the seed words: {(my_counts['seed_words_used'] == 0).sum()}")
    my_counts.groupby("party")[["position", "count_score", "seed_words_used"]].mean().round(3)
    return


@app.cell
def step3_pull(mo, my_direction, word_pull):
    # Step 3, second check: the words that move the parties apart on your scale.
    my_towards_rep, my_towards_dem = word_pull(my_direction)
    mo.hstack([mo.vstack([mo.md("**Put Republicans nearer your first list than Democrats**"), my_towards_rep]),
               mo.vstack([mo.md("**Put Democrats nearer your first list than Republicans**"), my_towards_dem])],
              widths="equal")
    return


@app.cell(hide_code=True)
def step4_intro(mo):
    mo.md(r"""
    ### Step 4: your answer

    Please write your answer in the cell under each prompt, replacing the placeholder text, in your
    own words and with the numbers from your own runs. Then save the notebook and upload your copy
    of `L24_spacy_word_vectors.py` to *AE 22* on Canvas before the end of class.
    """)
    return


@app.cell(hide_code=True)
def step4_prompt_scale(mo):
    mo.md(r"""
    **Your two seed lists, the idea they are meant to name, and where the two parties fall on your scale**
    """)
    return


@app.cell
def step4_answer_scale(mo):
    mo.md(r"""
    *Replace this line with your answer.*
    """)
    return


@app.cell(hide_code=True)
def step4_prompt_words(mo):
    mo.md(r"""
    **Which words place members on your scale, from the tables in Step 3, and whether your scale measures the idea your seed words name**
    """)
    return


@app.cell
def step4_answer_words(mo):
    mo.md(r"""
    *Replace this line with your answer.*
    """)
    return


@app.cell(hide_code=True)
def step4_prompt_team(mo):
    mo.md(r"""
    **With your teammates' scales alongside yours, what you would tell the reporter about describing each party with a scale built this way**
    """)
    return


@app.cell
def step4_answer_team(mo):
    mo.md(r"""
    *Replace this line with your answer.*
    """)
    return


@app.cell(hide_code=True)
def step4_prompt_limitation(mo):
    mo.md(r"""
    **One limitation of your answer**
    """)
    return


@app.cell
def step4_answer_limitation(mo):
    mo.md(r"""
    *Replace this line with your answer.*
    """)
    return


@app.cell(hide_code=True)
def after_intro(mo):
    mo.md(r"""
    ---
    ## After the question: five scales together

    Below, we build five scales on ideas a reporter might choose, and for each one compare the gap
    between the parties on the vector scale with the gap on the count score from Step 3.
    """)
    return


@app.cell
def after_table(
    np,
    party_gap,
    pd,
    place_members,
    scale_direction,
    tweets,
):
    AFTER_SCALES = {
        "security against care": (["military", "border", "security", "police", "defense"],
                                  ["healthcare", "education", "children", "families", "care"]),
        "economy against environment": (["jobs", "taxes", "business", "economy", "growth"],
                                        ["climate", "environment", "pollution", "clean",
                                         "energy"]),
        "rural against urban": (["farm", "rural", "farmers", "agriculture", "hunting"],
                                ["city", "urban", "transit", "downtown", "neighborhood"]),
        "anger against joy": (["angry", "outrage", "disgrace", "shameful", "attack"],
                              ["happy", "proud", "celebrate", "congratulations", "wonderful"]),
        "local against national": (["district", "constituents", "hometown", "county", "local"],
                                   ["nation", "country", "america", "federal", "national"]),
    }
    _rows = []
    for _name, (_a, _b) in AFTER_SCALES.items():
        _placed = place_members(scale_direction(_a, _b))
        _sa, _sb = set(_a), set(_b)
        _f = tweets["words"].map(lambda _ws: sum(_w in _sa for _w in _ws)).groupby(
            tweets["Handle"]).sum().loc[_placed.index]
        _s = tweets["words"].map(lambda _ws: sum(_w in _sb for _w in _ws)).groupby(
            tweets["Handle"]).sum().loc[_placed.index]
        _counted = _placed.assign(position=(_f - _s) / (_f + _s + 1))
        _rows.append({"scale": _name,
                      "party gap, vector scale": round(party_gap(_placed), 2),
                      "party gap, count score": round(party_gap(_counted), 2),
                      "correlation": round(np.corrcoef(_placed["position"],
                                                       _counted["position"])[0, 1], 2)})
    after_scales = pd.DataFrame(_rows).set_index("scale")
    after_scales
    return (AFTER_SCALES,)


@app.cell
def after_security(AFTER_SCALES, mo, scale_direction, word_pull):
    after_security_rep, after_security_dem = word_pull(scale_direction(
        *AFTER_SCALES["security against care"]))
    mo.hstack([mo.vstack([mo.md("**Put Republicans nearer security than Democrats**"), after_security_rep]),
               mo.vstack([mo.md("**Put Democrats nearer security than Republicans**"), after_security_dem])],
              widths="equal")
    return


@app.cell(hide_code=True)
def after_note(mo):
    mo.md(r"""
    Across the five scales, the vector scale and the count score from Step 3 correlate at about
    0.5, so they agree only in part on where each member falls. On the security scale, the count
    score places Republicans 0.77 standard deviations nearer *security* than Democrats, because
    Republicans use all five seed words more often, but the vector scale places them only 0.20
    nearer. The tables above show why: *gun*, which Democrats used about eight times as often as
    Republicans, has a vector close to *police* and *security* and moves Democrats towards that
    end, while *tax*, *jobs* and *reform*, which Republicans used far more often, sit nearer the
    care end. The scale still separates the parties in the same direction as the count, but it
    also measures which topics each party tweeted about, and a reporter would not describe a
    member's tweets about gun violence or tax reform as an attitude to security.
    """)
    return


if __name__ == "__main__":
    app.run()
