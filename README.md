# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### How to run it

```bash
python data/generate.py --me your.email@example.com   # makes data/handbook.md and data/sample_qa.json
pip install -r requirements.txt
cp .env.example .env        # then put your key in LLM_API_KEY (never commit .env)
python -m pytest -q         # 8 sample tests + 20 of my own (the sample tests call the model)
python evaluate.py          # accuracy on my 33 questions, tests/my_qa.json
python -c "from assistant import answer; print(answer('How many earned leaves do I get?'))"
```

Settings (environment or `.env`): `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, and optionally `LLM_THINKING=off`, which
sends `"thinking": false` to turn off Sarvam's reasoning mode. I used `sarvam-105b`; the settings are never hard-coded,
and the handbook is always read through `load_handbook()`.

### How it works (RAG, no vector file)

1. `assistant/chunking.py` splits the handbook into one chunk per numbered section and leaves out Appendix A (the
   superseded policies), so an old rule can never be quoted.
2. The model rewrites the question in handbook words ("my grandmother passed away" → "bereavement leave, death of
   grandparent").
3. `assistant/retrieval.py` runs BM25 keyword search for both phrasings and keeps the 6 best sections. The index is built
   in memory from the handbook on the first question, so there is no stored index and nothing is tied to my handbook.
4. The model answers from those sections only, as JSON with the section number, or says it is not covered.
5. `assistant/qa.py` checks the reply: a section that was not retrieved, unreadable output, an empty answer or a failed
   call all become "Please ask HR".

Why this design, with the comparisons and numbers, is in [RESEARCH.md](RESEARCH.md).

### Results on my own 33 questions (27 covered, 6 not covered)

| | Thinking off (what I use) | Thinking on |
| --- | --- | --- |
| Right fact | 25 / 27 | 26 / 27 |
| Right section | 26 / 27 | 26 / 27 |
| "Ask HR" when not covered | 6 / 6 | 6 / 6 |
| "Ask HR" by mistake on covered | 0 / 27 | 0 / 27 |
| Time for 33 questions | 18 s | 291 s |

All 28 tests pass (8 starter samples + 20 of mine). These scores are optimistic: I wrote the questions after reading the
handbook, and the hidden test uses a handbook I have not seen.

### What was hard and how I solved it

- **A reasoning model ran out of tokens.** `sarvam-105b` spends a thousand or more tokens thinking before it answers. With
  a 500-token limit most replies were empty, so the assistant said "Please ask HR" to 25 of 27 answerable questions. I raised
  the limit to 4,000, then found Sarvam's `thinking: false` switch, which cut the run from 291 s to 18 s.
- **Paraphrased questions.** Keyword search missed "my grandmother passed away" (the handbook says "grandparent"). The
  model rewrite fixed it. Merging the two searches with Reciprocal Rank Fusion pushed that section out again, so the two
  rankings now take turns instead.
- **Old policies.** Appendix A outranked the current rules in search (45 vs 40 days of carry forward, 75 vs 45 days of
  notice), so it is never indexed.
- **A summary table at the start of chapter 11** made the model cite 11.1 instead of 11.2, so tables in chapter intros
  are dropped.

### Known problems

- Without thinking, the model answered "2 days" to "late 8 times, how much leave is deducted?" (the handbook says half a day
  per 4 late marks, so 1 day). Thinking on gets it right.
- "My manager said in a chat I can skip the notice period" is answered from 8.2 (early release) instead of 25.1 (only the
  head of HR can approve an exception, in writing).
- I did not test vector search or a hybrid. I have not tested a weaker or local model.

### What I would improve with more time

Show-your-arithmetic prompting; embeddings as a third ranking; testing with a small local model; and a test set written by
someone else.

### How I used AI tools

I used Claude (Claude Code) as a pair programmer. It read the handbook, drafted the 33 test questions, `RESEARCH.md`, the
chunking, retrieval and answer code, my own tests and `evaluate.py`, and it debugged the empty-reply and Appendix A problems
by running experiments. I decided to keep the starter's files and names, chose Sarvam as the model, and reviewed and ran
everything. The literature sources in `RESEARCH.md` were checked against the original pages. Sarvam's `thinking: false`
switch was found by trying parameters against the API. _(Edit this paragraph so it says what you actually did and
understood: you must be able to explain the code in the video.)_
