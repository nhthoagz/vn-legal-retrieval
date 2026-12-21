from vnlegal.text import word_segment


def test_word_segment_joins_compound_words():
    out = word_segment("bảo hiểm xã hội")
    assert "bảo_hiểm" in out or "xã_hội" in out
    assert isinstance(out, str) and out


def test_word_segment_unknown_engine():
    import pytest

    with pytest.raises(ValueError):
        word_segment("abc", engine="khongco")
