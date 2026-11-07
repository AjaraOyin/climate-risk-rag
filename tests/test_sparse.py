"""Tests for the hand-built BM25 sparse vectors."""

from app import sparse


def test_tokenize_lowercases_drops_stopwords_and_stems_plurals():
    assert sparse.tokenize("The Floods and the Droughts of 2022") == ["flood", "drought", "2022"]


def test_stem_leaves_non_plurals_alone():
    assert sparse.stem("loss") == "loss"
    assert sparse.stem("crisis") == "crisis"
    assert sparse.stem("countries") == "country"


def test_decimal_numbers_stay_whole():
    assert "1.5" in sparse.tokenize("warming of 1.5°C")


def test_token_ids_are_stable():
    # Must give the same id on every run and machine (unlike Python's hash()).
    # Pinned value: if this changes, every sparse vector in Qdrant is wrong.
    assert sparse.token_id("flood") == 1251042175
    assert sparse.token_id("flood") != sparse.token_id("drought")


def test_query_and_document_share_ids():
    q_idx, _ = sparse.query_vector("river floods")
    d_idx, _ = sparse.doc_vector("Flooding of the river. Floods were severe.", avg_len=10)
    assert set(q_idx) & set(d_idx)  # "river" and "flood" match


def test_repeated_words_saturate():
    idx, vals = sparse.doc_vector("flood " * 20, avg_len=20)
    assert len(idx) == 1
    # BM25 caps a term's weight at K1 + 1, however often it repeats.
    assert vals[0] < sparse.K1 + 1


def test_longer_chunk_gets_lower_weight_for_same_count():
    short = dict(zip(*sparse.doc_vector("flood risk", avg_len=50)))
    long = dict(zip(*sparse.doc_vector("flood " + "rainfall " * 100, avg_len=50)))
    fid = sparse.token_id("flood")
    assert short[fid] > long[fid]


def test_query_weights_are_one():
    _, vals = sparse.query_vector("drought drought impacts")
    assert vals == [1.0, 1.0]  # duplicates collapse, every term weight 1
