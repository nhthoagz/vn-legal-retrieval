"""Headless smoke test for the Streamlit demo (uses streamlit.testing.v1.AppTest).

Run: uv run python scripts/smoke_demo.py
Requires the data/index/bm25_bi_tuned index + pyvi-segmented BKAI embeddings (see README).
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "demo" / "app.py")
QUERY = "Điều kiện hưởng bảo hiểm thất nghiệp là gì?"


def main() -> int:
    for label in ("BM25 (keyword)", "Hybrid (BM25 + Dense, RRF)", "Dense (semantic)"):
        at = AppTest.from_file(APP, default_timeout=180)
        at.run()
        at.radio[0].set_value(label)
        at.text_input[0].set_value(QUERY)
        at.run()
        if at.exception:
            print(f"[FAIL] {label}:")
            for e in at.exception:
                print("   ", e.value)
            return 1
        body = "\n".join(m.value for m in at.markdown)
        first = next((ln for ln in body.splitlines() if "**1." in ln), "")
        print(f"[OK] {label}: {len(at.markdown)} markdown blocks | top1: {first[:110]}")
        assert first, f"no rank-1 result found for {label}"
    print("smoke demo: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
