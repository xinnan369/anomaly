"""Published FP/TP figure formatting only; preserves frozen run-v1 bytes."""
from pathlib import Path
import re

BASE = Path(__file__).parent
src = BASE / "run-v1/figure-3-fp-tp-decomposition.svg"
dst = BASE / "figure-3-fp-tp-publication.svg"
s = src.read_text(encoding="utf-8")
s, n = re.subn(r">(−?[1-5])00000</text>", r">\g<1>00k</text>", s)
if n != 6:
    raise ValueError(f"expected only six axis tick-label changes; saw {n}")
dst.write_text("\n".join(x.rstrip() for x in s.splitlines()) + "\n", encoding="utf-8", newline="\n")
