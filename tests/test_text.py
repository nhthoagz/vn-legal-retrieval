import unicodedata

import pytest

from vnlegal.text import (
    expand_abbreviations,
    has_diacritics,
    normalize_text,
    strip_diacritics,
    syllables,
    tokenize,
)


def test_normalize_nfc_and_lowercase():
    nfd = unicodedata.normalize("NFD", "Hòa  Giải")
    assert normalize_text(nfd) == unicodedata.normalize("NFC", "hòa giải")
    assert normalize_text(None) == ""  # type: ignore[arg-type]


def test_syllables_split_legal_doc_number():
    assert syllables("Theo 01/2009/TT-BNN và NĐ-CP") == [
        "theo",
        "01",
        "2009",
        "tt",
        "bnn",
        "và",
        "nđ",
        "cp",
    ]


def test_tokenize_adds_bigrams():
    toks = tokenize("bảo hiểm xã hội", ngrams=(1, 2))
    assert toks == [
        "bảo",
        "hiểm",
        "xã",
        "hội",
        "bảo_hiểm",
        "hiểm_xã",
        "xã_hội",
    ]


def test_tokenize_trigram_and_short_text():
    assert tokenize("một hai", ngrams=(1, 3)) == ["một", "hai"]
    assert tokenize("một hai ba", ngrams=(3,)) == ["một_hai_ba"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Người lao động theo quy định tại BLDS",
            "người lao động theo quy định tại blds bộ luật dân sự",
        ),
        ("UBND xã", "ubnd ủy ban nhân dân xã"),
        ("không có viết tắt", "không có viết tắt"),
        ("BLDS2015", "blds2015"),  # does not replace inside a longer word
    ],
)
def test_expand_abbreviations(text, expected):
    assert expand_abbreviations(text) == expected


def test_diacritics_helpers():
    assert has_diacritics("Thủ tướng")
    assert not has_diacritics("thu tuong 2024")
    assert strip_diacritics("Điều 5: Bảo hiểm") == "Dieu 5: Bao hiem"
