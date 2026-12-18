import pytest

from ragagent.chunking import chunk_docs, window_words
from ragagent.corpus import Doc, Section


def test_window_covers_all_words_with_overlap():
    words = [f"w{i}" for i in range(100)]
    wins = window_words(words, max_words=30, overlap_words=10, min_words=5)
    assert wins[0][0] == "w0" and wins[-1][-1] == "w99"
    for a, b in zip(wins, wins[1:], strict=False):
        assert a[-10:] == b[:10]  # consecutive windows overlap by exactly 10 words
    assert all(len(w) <= 30 + 5 for w in wins)


def test_short_tail_is_merged():
    words = [f"w{i}" for i in range(42)]
    # step 20: windows start at 0, 20 (covers 20..41) -> no tiny tail
    assert [len(w) for w in window_words(words, 30, 10, 5)] == [30, 22]
    words = [f"w{i}" for i in range(52)]
    # windows at 0, 20, 40 -> third adds only 2 new words (< min 5) so it is merged into the second
    wins = window_words(words, 30, 10, 5)
    assert len(wins) == 2 and wins[-1][-1] == "w51"


def test_short_text_single_window_and_empty():
    assert window_words(["a", "b"], 30, 10, 5) == [["a", "b"]]
    assert window_words([], 30, 10, 5) == []


@pytest.mark.parametrize("mw,ov", [(0, 0), (10, 10), (10, -1)])
def test_invalid_params(mw, ov):
    with pytest.raises(ValueError):
        window_words(["a"], mw, ov, 1)


def test_chunks_respect_sections_and_keep_lines():
    doc = Doc("A/B", "u", "Title", [
        Section("Title", 1, "intro words here"),
        Section("Usage", 2, "run this:\n$ ros2 topic list\nthen stop"),
    ])
    chunks = chunk_docs([doc], max_words=50, overlap_words=10, min_words=1)
    assert [c.heading for c in chunks] == ["Title", "Usage"]
    assert chunks[1].text == "run this:\n$ ros2 topic list\nthen stop"
    assert chunks[1].header == "Title > Usage"
    assert chunks[0].header == "Title"
    assert chunks[1].indexed_text.startswith("Title > Usage\n")
    assert [c.chunk_id for c in chunks] == ["A/B#0", "A/B#1"]
