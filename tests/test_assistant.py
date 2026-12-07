"""My own tests. They run offline: the LLM is replaced by a fake, so they check my code (chunking, retrieval and the
safety checks around the model), not the model. They only check structure (section numbers and titles), never
handbook numbers, because the graders' handbook has the same sections with different numbers.

The model's accuracy on my 33-question set is measured separately with  python evaluate.py  (see RESEARCH.md).
"""
import json

import pytest

from assistant import qa
from assistant.chunking import split_sections
from assistant.retrieval import BM25Index, tokenize


@pytest.fixture(scope="module")
def sections():
    return split_sections(qa.load_handbook())


@pytest.fixture(scope="module")
def index(sections):
    return BM25Index(sections)


# ---- chunking -------------------------------------------------------------------------------------------------

def test_one_chunk_per_section_with_full_title(sections):
    numbers = [s.number for s in sections]
    assert len(numbers) == len(set(numbers)) > 100
    by_number = {s.number: s for s in sections}
    assert by_number["4.2"].title == "4.2 Earned leave"
    assert by_number["8.1"].chapter.startswith("8.")


def test_superseded_appendix_is_never_indexed(sections):
    assert not [s for s in sections if s.number.startswith("A.")]
    assert not [s for s in sections if "superseded by" in s.text]   # the A.1-A.4 headings say "(superseded by 5.1)"


def test_chapter_intro_goes_to_its_own_first_section_without_tables(sections):
    by_number = {s.number: s for s in sections}
    assert "joining kit" in by_number["22.1"].text          # chapter 22 intro sentence is kept
    assert "joining kit" not in by_number["21.3"].text      # ... and not glued to the previous chapter
    assert "Personal accident insurance |" not in by_number["11.1"].text   # chapter 11 summary table dropped


# ---- retrieval ------------------------------------------------------------------------------------------------

def test_tokenize_normalises_numbers_and_plurals():
    assert tokenize("₹4,500 for leaves") == ["4500", "leave"]


@pytest.mark.parametrize("question, section", [
    ("How many days of paternity leave do I get?", "4.5"),
    ("What is the notice period for a manager?", "8.1"),
    ("hotel limit per night for grade G2", "6.2"),
    ("How do I claim a compensatory off for weekend work?", "2.4"),
])
def test_bm25_finds_the_right_section_first(index, question, section):
    assert index.search([question], k=6)[0].number == section


def test_superseded_question_retrieves_current_policy(index):
    got = [s.number for s in index.search(["How much earned leave can I carry forward?"], k=6)]
    assert "4.2" in got and not any(n.startswith("A.") for n in got)


def test_rewrite_hit_is_kept_even_if_original_question_misses(index):
    got = [s.number for s in index.search(["My grandmother passed away. How many days off can I take?",
                                           "bereavement leave death of grandparent number of days"], k=6)]
    assert "4.6" in got


def test_section_number_typed_in_question_is_always_retrieved(index):
    assert "12.4" in [s.number for s in index.search(["What does 12.4 say about holidays?"], k=6)]


# ---- answer(): the checks around the model -------------------------------------------------------------------

def fake_chat(answer_reply):
    """A stand-in for llm.chat: rewrites to handbook words, then returns `answer_reply` (or raises it)."""
    def chat(messages, **kwargs):
        if messages[0]["content"] == qa.REWRITE_PROMPT:
            return "earned leave days per leave year"
        if isinstance(answer_reply, Exception):
            raise answer_reply
        return answer_reply
    return chat


def ask(monkeypatch, reply, question="How many earned leaves do I get?"):
    monkeypatch.setattr(qa, "chat", fake_chat(reply))
    return qa.answer(question)


def test_valid_reply_returns_full_section_title(monkeypatch):
    got = ask(monkeypatch, '<think>looking at 4.2</think>{"answer": "You get 24 days a year.", "section": "4.2"}')
    assert got == {"answer": "You get 24 days a year.", "section": "4.2 Earned leave"}


@pytest.mark.parametrize("reply", [
    '{"answer": "NOT_COVERED", "section": null}',                 # model says not covered
    '{"answer": "You get 24 days.", "section": "17.3"}',           # cites a section it was never shown
    '{"answer": "You get 24 days.", "section": "A.2"}',            # cites a superseded policy
    "You get 24 days of earned leave.",                           # no JSON at all
    '{"answer": "", "section": "4.2"}',                           # empty answer
    RuntimeError("LLM call failed"),                              # endpoint down
])
def test_anything_untrustworthy_becomes_ask_hr(monkeypatch, reply):
    got = ask(monkeypatch, reply)
    assert got["section"] is None and "Please ask HR" in got["answer"]


def test_empty_question_does_not_call_the_model(monkeypatch):
    monkeypatch.setattr(qa, "chat", lambda *a, **k: pytest.fail("model called for an empty question"))
    assert qa.answer("   ")["section"] is None


def test_long_answers_are_trimmed_under_800_characters(monkeypatch):
    got = ask(monkeypatch, json.dumps({"answer": "word " * 400, "section": "4.2"}))
    assert len(got["answer"]) < 800
