from vnlegal.fusion import minmax_fuse, rrf_fuse


def test_rrf_prefers_doc_in_both_lists():
    a = {"q1": ["d1", "d2", "d3"]}
    b = {"q1": ["d3", "d4", "d1"]}
    fused = rrf_fuse([a, b], rrf_k=60, depth=10, top_k=3)
    # d1: 1/61 + 1/63 ; d3: 1/63 + 1/61 -> tie; tie-break by doc id
    assert fused["q1"][:2] == ["d1", "d3"]
    # d2 (1/62) and d4 (1/62) come after
    assert set(fused["q1"][2:]) <= {"d2", "d4"}


def test_rrf_weights_and_missing_query():
    a = {"q1": ["d1"], "q2": ["d9"]}
    b = {"q1": ["d2"]}
    fused = rrf_fuse([a, b], weights=[2.0, 1.0], rrf_k=1, top_k=5)
    # d1: 2/2 = 1.0 ; d2: 1/2 = 0.5
    assert fused["q1"] == ["d1", "d2"]
    assert fused["q2"] == ["d9"]


def test_rrf_weight_length_mismatch():
    try:
        rrf_fuse([{"q": ["a"]}], weights=[1.0, 2.0])
    except ValueError:
        return
    raise AssertionError("should raise ValueError")


def test_minmax_fuse():
    a = {"q": [("d1", 10.0), ("d2", 0.0)]}
    b = {"q": [("d2", 5.0), ("d3", 1.0)]}
    fused = minmax_fuse([a, b], weights=[1.0, 1.0], top_k=2)
    # d2: 0 + 1.0 = 1.0 ; d1: 1.0 + 0 ; d3: 0 + 0 (normalised score 0)
    assert fused["q"][0] in {"d1", "d2"}
    assert len(fused["q"]) == 2
