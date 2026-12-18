import numpy as np
import pytest

from ragagent.retrieval import BM25Index, DenseIndex, Hit, HybridRetriever, rrf_fuse, tokenize

from .conftest import make_chunk


def test_tokenize_splits_snake_case_and_drops_stopwords():
    assert tokenize("What is the ROS_DOMAIN_ID?") == ["ros_domain_id", "ros", "domain", "id"]
    assert tokenize("ros2 topic pub --once") == ["ros2", "topic", "pub", "once"]


def test_bm25_ranks_matching_chunk_first(toy_chunks):
    idx = BM25Index(toy_chunks)
    assert idx.search("how to record a bag", 3)[0].chunk.chunk_id == "Doc/A#0"
    assert idx.search("domain id", 1)[0].chunk.chunk_id == "Doc/A#1"
    hits = idx.search("record", 5)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert hits[0].score > 0 and hits[-1].score == 0


def test_bm25_idf_and_length_normalisation():
    a = make_chunk(0, "qos qos")
    b = make_chunk(1, "qos " + " ".join(f"filler{i}" for i in range(50)))
    c = make_chunk(2, "unrelated words")
    s = BM25Index([a, b, c]).scores("qos")
    assert s[0] > s[1] > s[2] == 0


def test_dense_index_cosine(toy_chunks, hash_embedder):
    d = DenseIndex(toy_chunks, hash_embedder)
    top = d.search("colcon build --symlink-install workspace", 1)[0]
    assert top.chunk.chunk_id == "Doc/A#3"
    assert np.allclose(np.linalg.norm(d.matrix, axis=1), 1.0)
    with pytest.raises(ValueError):
        DenseIndex(toy_chunks, hash_embedder, matrix=np.ones((2, 64)))


def test_rrf_fuse_math_and_ties():
    c = [make_chunk(i, f"t{i}") for i in range(3)]
    l1 = [Hit(c[0], 9, 1), Hit(c[1], 8, 2)]
    l2 = [Hit(c[1], 0.9, 1), Hit(c[2], 0.8, 2)]
    fused = rrf_fuse([l1, l2], [1.0, 1.0], rrf_k=60, k=3)
    assert fused[0].chunk.chunk_id == "Doc/A#1"  # 1/62 + 1/61 beats 1/61
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    # c0 and c2 tie on score -> deterministic order by chunk id
    assert [h.chunk.chunk_id for h in fused[1:]] == ["Doc/A#0", "Doc/A#2"]
    weighted = rrf_fuse([l1, l2], [1.0, 0.0], rrf_k=60, k=1)
    assert weighted[0].chunk.chunk_id == "Doc/A#0"


def test_hybrid_combines(toy_chunks, hash_embedder):
    h = HybridRetriever([BM25Index(toy_chunks), DenseIndex(toy_chunks, hash_embedder)], rrf_k=60, depth=5)
    hits = h.search("record topic data bag", 2)
    assert hits[0].chunk.chunk_id == "Doc/A#0" and len(hits) == 2
    with pytest.raises(ValueError):
        HybridRetriever([BM25Index(toy_chunks)], weights=[1.0, 2.0])


class _FixedRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k):
        return self.hits[:k]


def test_hybrid_fuses_every_retriever():
    c = [make_chunk(i, f"t{i}") for i in range(3)]
    sparse = _FixedRetriever([Hit(c[0], 5.0, 1)])
    dense = _FixedRetriever([Hit(c[1], 0.9, 1), Hit(c[2], 0.8, 2)])
    hits = HybridRetriever([sparse, dense], rrf_k=60, depth=5).search("q", 3)
    assert [h.chunk.chunk_id for h in hits] == ["Doc/A#0", "Doc/A#1", "Doc/A#2"]
    assert [h.score for h in hits] == pytest.approx([1 / 61, 1 / 61, 1 / 62])
    # the second retriever's weight must count: with the first one muted, its top hit wins
    muted = HybridRetriever([sparse, dense], weights=[0.0, 1.0], rrf_k=60, depth=5).search("q", 1)
    assert muted[0].chunk.chunk_id == "Doc/A#1"
