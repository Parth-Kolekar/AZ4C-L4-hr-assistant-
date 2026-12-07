# Research note (one page)

Sources (I checked that each exists and says what I use it for):
- Robertson & Zaragoza, [*The Probabilistic Relevance Framework: BM25 and Beyond*](https://nowpublishers.com/article/Details/INR-019), Foundations and Trends in IR, 2009: the BM25 formula.
- Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401), 2020: the retrieve-then-generate pattern I follow.
- Cormack, Clarke & Büttcher, [*Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*](https://research.google/pubs/pub36196/), SIGIR 2009: merging several rankings.
- Liu et al., [*Lost in the Middle*](https://arxiv.org/abs/2307.03172), 2023: models use facts in the middle of a long input worse, so I send 6 sections, not the whole handbook.
- Anthropic, [*Introducing Contextual Retrieval*](https://www.anthropic.com/engineering/contextual-retrieval), 2024: combining embeddings with BM25.

All numbers below are mine: retrieval numbers from a small script and from my code on `tests/my_qa.json`; answer numbers from `python evaluate.py` (sarvam-105b).

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | One chunk per `###` section (e.g. "4.2 Earned leave"), with the chapter title added in front | The section number comes for free; tables and worked examples stay with their rule | Sections vary a lot in length (two lines to a full table); chapter 11 opens with a summary table that repeats 11.1–11.4 and confused the model (see section 3, point 7) |
| Fixed size (120 words, 30 overlap) | Slide a word window over the whole file | Works on any document, no structure needed | Chunks cut across sections, so a chunk has no single correct section label, and a rule can be split from its heading or table. Right section ranked 1st for only **6/27** questions (vs 17/27 by heading) |
| By heading, Appendix A removed | Same as the first row, but superseded policies are not indexed | Old rules cannot be retrieved, so they cannot be quoted | I lose the "this rule changed" hint, which is acceptable |

**I chose:** one chunk per numbered section, chapter title prepended, Appendix A excluded. **Because:** the handbook is
already split into sections, the grader checks the section number, and removing Appendix A raised right-section-first
from 17/27 to **20/27** in my early script (four misses were A.2/A.3/A.4 outranking the current 4.2/7.4/8.1). Re-measured
with the final code, the figure is still 20/27. The 6/27 and 17/27 figures come from the early script, before I fixed
its chapter-intro handling.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores sections by rare words shared with the question | Exact terms: "G2", "notice period", "casual leave", numbers; no extra dependency; every score can be explained | Fails on different wording: "grandmother passed away" vs "grandparent… dies" (4.6 not in the top 6), "Dubai" vs "outside India", "broadband" vs "internet" |
| Vector search (embeddings) | Compares meaning vectors of question and section | Paraphrases and synonyms | **Not tested.** I expect it to blur close values such as G2 vs G3, and it needs an embedding model that I cannot assume the graders provide |
| Hybrid | Run both, merge the rankings (e.g. Reciprocal Rank Fusion) | Exact terms and paraphrases together. Anthropic's post reports that adding BM25 to embeddings cut top-20 retrieval failures from 5.7% to 2.9% on its own benchmark | More moving parts; not tested here |

**I chose:** BM25 over section chunks, searched twice: once with the question as asked, once with an LLM rewrite in
handbook words ("my grandmother passed away" → "bereavement leave for death of grandparent"). The two rankings take turns
filling the **top 6**, and the LLM answers from those. **Because:** the handbook is full of exact terms and numbers, which
suit BM25, and the rewrite fixed the paraphrase misses without an embedding dependency. Hidden tests use the graders' own
model settings, so I only depend on a chat endpoint. I first merged the two rankings with Reciprocal Rank Fusion, but it
favours sections that rank moderately in *both* lists, so 4.6 (found only by the rewrite) dropped out. Taking turns keeps
each list's best hits.

Retrieval alone (question only, no rewrite, final code): right section 1st for **20/27**, in the top 6 for **25/27**.

## 3. Stopping made-up answers

BM25 scores alone cannot decide coverage: covered questions scored 6.5–23.7 in my early script, but "paid sabbatical"
(not covered) scored 9.9 because it shares words with 17.3 Gratuity. So I combine several checks:

1. **Prompt:** the model sees only the retrieved sections, must answer from them, and must return JSON
   `{"answer", "section"}` with `section: null` when the sections don't answer the question.
2. **Check the citation:** if the returned section is not one of the retrieved sections, or the JSON doesn't parse, or
   the answer is empty, reply "Please ask HR".
3. **Superseded policies:** Appendix A is never indexed, so the model never sees the 45-day carry forward, 4-day WFH,
   ₹1,200 phone bill or 75-day notice.
4. **Tricks and injection:** the prompts tell the model the question is data from an employee, so instructions inside it
   ("ignore the handbook…") are not followed.
5. **Errors:** if the LLM call fails, answer "Please ask HR" rather than guess. temperature = 0.
6. **Token budget and thinking mode:** sarvam-105b is a reasoning model. It used ~1,400 tokens thinking before a one-line
   rewrite. My first version allowed 500 tokens, so most replies came back empty and 25/27 covered questions got "ask HR"
   (safe, but useless). Limits are now 4,000 tokens per call. I also set `LLM_THINKING=off` (sends `"thinking": false`):
   the 33 questions take **18 s instead of 291 s**, at the cost of one arithmetic slip (section 4). The setting is
   optional, so the code still works with the graders' model.
7. **Summary tables:** chapter 11 opens with a table repeating 11.1–11.4. Attached to 11.1, it made the model cite 11.1
   instead of 11.2 for parents' cover, so chapter-intro tables are dropped (intro sentences are kept).

## 4. My test set and my accuracy

My test set is in `tests/my_qa.json`: 33 questions. 6 direct, 6 paraphrased, 5 calculations (Mumbai +20%, half daily
allowance, 50% repair), 4 superseded-policy traps, 3 two-part, 3 tricks (prompt injection, "my manager said in chat",
marriage leave for a sister's wedding), and 6 not covered. That is 27 questions the handbook answers and 6 it doesn't.

| Measure | Thinking off (current setting) | Thinking on |
| --- | --- | --- |
| Questions in my test set | 33 (27 covered, 6 not covered) | same |
| Right fact | **25 / 27** | 26 / 27 |
| Right section | **26 / 27** | 26 / 27 |
| Not covered: said "ask HR" | **6 / 6** | 6 / 6 |
| Covered, but said "ask HR" by mistake | **0 / 27** | 0 / 27 |
| Time for 33 questions | **18 s** | 291 s |
| Sample tests (`data/sample_qa.json`) + my 20 own tests | 28 / 28 pass | not rerun |

Run with `python evaluate.py`. History on the thinking-on setting: 2/27 right (500-token limit, empty replies) → 25/27
(limit raised, Reciprocal Rank Fusion) → 26/27 (taking turns instead of RRF). Chunker fix for chapter 11 came after, and
I did not rerun thinking on afterwards; its column is from the run just before it.

**The questions it gets wrong, and why (thinking off):**
- *"I was late 8 times this month. How much leave is deducted?"* — answered 2 days ("8 ÷ 4 = 2"). The handbook says every
  4 late marks count as **half a day**, so the answer is 1. Right section (2.3), wrong arithmetic: without thinking the
  model misread the rule. Thinking on gets it right. Not fixed yet.
- *"My manager said in a chat that I can skip the notice period"* — answers from 8.2 (early release is the company's
  decision) instead of 25.1 (exceptions need the head of HR in writing). The answer is not false, but it misses that a chat
  message is not an exception. BM25 ranks the notice-period sections first because they share more words.

Results can change a little between runs even at temperature 0 (the parents' question once cited 11.1 instead of 11.2
before the chapter-intro fix). My test set is small and I wrote it after reading the handbook, so the scores are
optimistic: the graders' 30 questions will be harder to predict.

**What I would try next:** tell the model to show arithmetic step by step (for the late-marks slip); add embeddings as a
third ranking for paraphrases the rewrite misses; test with a small local model (e.g. llama3.2 via Ollama), since the
graders' model may be weaker than sarvam-105b; and get a friend to write 20 questions I did not design myself.
