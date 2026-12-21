"""Vietnamese text preprocessing for legal passage retrieval.

Principles:
- Normalise Unicode to NFC (Vietnamese can be typed in combining NFD form).
- Lowercase; keep digits and split "/" into tokens (document numbers like 01/2009/tt-bnn).
- The main unit is the syllable (Vietnamese is monosyllabic; compound words span several
  syllables); add syllable bigrams joined by "_" to capture compounds ("bảo_hiểm", "hiểm_xã").
- The legal abbreviation dictionary only contains unambiguous abbreviations and is used for
  query expansion.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

# Legal abbreviation -> full form (keys are lowercase, no punctuation).
# Only keep abbreviations that almost always carry this meaning in Vietnamese legal texts.
LEGAL_ABBREVIATIONS: dict[str, str] = {
    "ubnd": "ủy ban nhân dân",
    "hđnd": "hội đồng nhân dân",
    "bhyt": "bảo hiểm y tế",
    "bhxh": "bảo hiểm xã hội",
    "bhtn": "bảo hiểm thất nghiệp",
    "tnhh": "trách nhiệm hữu hạn",
    "nlđ": "người lao động",
    "nsdlđ": "người sử dụng lao động",
    "cmnd": "chứng minh nhân dân",
    "cccd": "căn cước công dân",
    "kcb": "khám bệnh chữa bệnh",
    "đtm": "đánh giá tác động môi trường",
    "ppp": "hợp tác công tư",
    "xhcn": "xã hội chủ nghĩa",
    "hcm": "hồ chí minh",
    "vn": "việt nam",
    "tp": "thành phố",
    "dn": "doanh nghiệp",
    "nđ": "nghị định",
    "cp": "chính phủ",
    "qh": "quốc hội",
    "blhs": "bộ luật hình sự",
    "blds": "bộ luật dân sự",
    "blđtbxh": "bộ luật lao động",
    "bgtvt": "bộ giao thông vận tải",
    "bkhđt": "bộ kế hoạch và đầu tư",
    "btc": "bộ tài chính",
    "byt": "bộ y tế",
    "bgdđt": "bộ giáo dục và đào tạo",
    "btnmt": "bộ tài nguyên và môi trường",
    "bqp": "bộ quốc phòng",
    "bca": "bộ công an",
}


def normalize_text(text: str) -> str:
    """NFC + lowercase + collapse whitespace."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text).lower()
    return _WS_RE.sub(" ", s).strip()


def syllables(text: str) -> list[str]:
    """Split into syllables (single words) after normalisation."""
    return _WORD_RE.findall(normalize_text(text))


def tokenize(text: str, ngrams: Iterable[int] = (1, 2)) -> list[str]:
    """BM25 tokens: syllables (n=1) and adjacent syllable n-grams joined by '_' (n>1)."""
    toks = syllables(text)
    out: list[str] = []
    for n in ngrams:
        if n == 1:
            out.extend(toks)
        elif n > 1 and len(toks) >= n:
            out.extend("_".join(toks[i : i + n]) for i in range(len(toks) - n + 1))
    return out


def expand_abbreviations(text: str) -> str:
    """Replace a legal abbreviation with 'abbrev full form' (lowercase, NFC)."""

    def repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        full = LEGAL_ABBREVIATIONS.get(tok)
        return f"{tok} {full}" if full else tok

    return _WORD_RE.sub(repl, normalize_text(text))


def word_segment(text: str, engine: str = "pyvi") -> str:
    """Vietnamese word segmentation (compound words joined by '_'). pyvi: ViTokenizer.

    pyvi (PyVI) is rule-based word segmentation, MIT licence. VnCoreNLP is not used (needs Java).
    """
    if engine != "pyvi":
        raise ValueError(f"unsupported engine: {engine}")
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize(text)


def has_diacritics(text: str) -> bool:
    """True if the text contains at least one Vietnamese diacritic character."""
    s = unicodedata.normalize("NFC", text).lower()
    return any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789" and ch.isalpha() for ch in s)


def strip_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics (for stress tests); maps 'đ' -> 'd'."""
    s = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
