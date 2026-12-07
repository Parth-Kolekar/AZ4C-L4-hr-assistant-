"""Run a question set through answer() and report accuracy (the table in RESEARCH.md section 4).

    python evaluate.py                       # tests/my_qa.json
    python evaluate.py data/sample_qa.json   # the sample questions

Scoring matches tests/test_sample.py: right section = same section number; right fact = every `must_include` value
appears in the answer (after '₹1,500' -> '1500').
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from assistant import answer


def simple(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def section_number(section) -> str | None:
    m = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(section or ""))
    return m.group(1) if m else None


def main(path: str) -> None:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    covered = [i for i in items if i["section"]]
    fact = sect = refused_ok = refused_wrong = 0
    start = time.time()
    for item in items:
        got = answer(item["question"])
        num = section_number(got["section"])
        if item["section"] is None:
            ok = got["section"] is None and "ask hr" in simple(got["answer"])
            refused_ok += ok
            mark = "OK " if ok else "BAD"
        else:
            right_sect = num == item["section"]
            right_fact = all(re.search(rf"\b{re.escape(f)}\b", simple(got["answer"])) for f in item["must_include"])
            sect += right_sect
            fact += right_fact
            refused_wrong += got["section"] is None
            mark = "OK " if right_sect and right_fact else "BAD"
        print(f"{mark} [{item.get('category', '-')}] {item['question']}\n"
              f"     want {item['section']}: {item['answer']}\n     got  {num}: {got['answer']}")
    n_nc = len(items) - len(covered)
    print(f"\n{len(items)} questions in {time.time() - start:.0f}s")
    print(f"Right fact:                          {fact} / {len(covered)}")
    print(f"Right section:                       {sect} / {len(covered)}")
    print(f"Not covered: said 'ask HR':          {refused_ok} / {n_nc}")
    print(f"Covered, but said 'ask HR' by mistake: {refused_wrong} / {len(covered)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/my_qa.json")
