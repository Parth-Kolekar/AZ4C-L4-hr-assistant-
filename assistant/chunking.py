"""Split the handbook into one chunk per numbered section (e.g. "4.2 Earned leave").

Why by section: the handbook is already organised into sections, the answer must cite a section number, and tables
and worked examples stay with the rule they belong to. Appendix A (superseded policies) is left out on purpose, so an
old rule can never be retrieved or quoted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SECTION_RE = re.compile(r"^###\s+(([A-Z]|\d+)\.\d+)\s+(.*)$")
CHAPTER_RE = re.compile(r"^##\s+(.*)$")
SUPERSEDED_PREFIX = "A."   # Appendix A: superseded policies, never used for answers


@dataclass(frozen=True)
class Section:
    number: str    # "4.2"
    title: str     # "4.2 Earned leave"
    chapter: str   # "4. Kinds of leave"
    text: str      # chapter + heading + body, used for retrieval and shown to the model


def split_sections(markdown: str) -> list[Section]:
    """Return the handbook's sections in order, without Appendix A.

    Text between a chapter heading and its first section is added to that chapter's first section, so facts that
    appear only there (e.g. "HR sends a joining kit by email a week before your joining date") are not lost or glued to
    the previous chapter. Tables in a chapter intro are dropped: they only summarise the sections below (chapter 11's
    cover table), and keeping them made 11.1 compete with 11.2 for the parents' sum insured.
    """
    sections: list[dict] = []
    chapter, intro = "", []
    current: dict | None = None
    for line in markdown.splitlines():
        if m := CHAPTER_RE.match(line):
            chapter, intro, current = m.group(1).strip(), [], None
            continue
        if m := SECTION_RE.match(line):
            number, title = m.group(1), f"{m.group(1)} {m.group(3).strip()}"
            current = {"number": number, "title": title, "chapter": chapter, "lines": [*intro]}
            intro = []
            sections.append(current)
            continue
        if current:
            current["lines"].append(line)
        elif not line.lstrip().startswith("|"):
            intro.append(line)

    out = []
    for s in sections:
        if s["number"].startswith(SUPERSEDED_PREFIX):
            continue
        body = "\n".join(s["lines"]).strip()
        out.append(Section(s["number"], s["title"], s["chapter"], f"[{s['chapter']}]\n{s['title']}\n{body}"))
    return out
