import pytest

from ragagent.grading import (
    chunk_is_relevant,
    cohens_kappa,
    contains_term,
    first_relevant_rank,
    is_abstention,
    keyword_correct,
    normalize,
    retrieval_metrics,
)

from .conftest import make_chunk


def test_normalize_quotes_and_markup():
    assert normalize("Use `ros2 bag record`  “now”") == 'use ros2 bag record "now"'


def test_contains_term_token_boundaries():
    a = normalize("Domain IDs 0-101 are safe; the default is 0.")
    assert contains_term(a, "0") and contains_term(a, "101")
    assert not contains_term(normalize("use 101"), "0")
    assert contains_term(normalize("run with --log-level debug"), "--log-level")
    assert not contains_term(normalize("information"), "info")
    # punctuation-final terms are prefixes (regression: '__node:=' must match '__node:=my_turtle')
    assert contains_term(normalize("--remap __node:=my_turtle"), "__node:=")
    assert not contains_term(normalize("1073.74 MB"), "1073.7")  # numeric terms stay whole


def test_keyword_groups():
    groups = [["keep last", "keep_last"], ["10"], ["reliable"]]
    assert keyword_correct("Keep last with depth 10, reliable, volatile.", groups)
    assert not keyword_correct("Keep last with depth 100, reliable.", groups)
    assert not keyword_correct(None, groups)


@pytest.mark.parametrize("text,expected", [
    ("The documentation does not mention this command.", True),
    ("I could not find that in the provided docs.", True),
    ("There is no such QoS policy in ROS 2.", True),
    ("The provided passages don't cover it.", True),
    ("It was released on May 23, 2025.", False),
])
def test_abstention(text, expected):
    assert is_abstention(text) is expected
    assert keyword_correct(text, [["__ABSTAIN__"]]) is expected


def test_relevance_strict_vs_lenient():
    c = make_chunk(0, "All ROS 2 nodes use domain ID 0 by default.", doc="X/Domain")
    assert chunk_is_relevant(c, ["X/Domain"], ["use domain id 0 by default"])
    assert not chunk_is_relevant(c, ["Y/Other"], ["use domain id 0 by default"])
    assert chunk_is_relevant(c, ["Y/Other"], ["use domain id 0 by default"], strict=False)
    assert first_relevant_rank([make_chunk(1, "nope"), c], ["X/Domain"], ["domain id 0"]) == 2
    assert first_relevant_rank([make_chunk(1, "nope")], ["X/Domain"], ["domain id 0"]) is None


def test_retrieval_metrics():
    m = retrieval_metrics([1, 3, None, 2], ks=(1, 3, 10))
    assert m["recall@1"] == 0.25 and m["recall@3"] == 0.75 and m["recall@10"] == 0.75
    assert m["mrr@10"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)


def test_kappa():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohens_kappa([True, True], [True, True]) == 1.0
    k = cohens_kappa([True, True, False, False], [True, False, False, True])
    assert k == pytest.approx(0.0)
    with pytest.raises(ValueError):
        cohens_kappa([], [])
