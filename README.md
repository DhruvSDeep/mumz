# Mumzworld Email Triage — Track A

**One-paragraph summary.** A local-first AI agent that takes a Mumzworld customer-service email (English, Arabic, or code-switched), classifies it (intent, urgency, sentiment, language, needs-human flag) into a Pydantic-validated JSON, looks up the order in a mock orders DB, retrieves the relevant policy snippets via multilingual FAISS, and drafts a grounded reply in the customer's language. The reply only uses facts from the supplied policy + order data; if the request is out of scope (medical advice, account credentials, jailbreaks, abuse) or the schema fails twice, the agent refuses and returns an explicit `escalation_reason` for a human teammate.

The whole stack runs on a laptop with no paid API key.

**3-min walkthrough:** https://www.loom.com/share/5c738ee7b470464f85da067fd188da68

## AI usage note (5 lines)

- **Pipeline LLM**: `qwen2.5:7b` via local Ollama — does the triage classification and the EN/AR/mixed reply generation.
- **Judge LLM**: `llama3.2` (3B) via local Ollama — grades the suggested replies in `evals.py` on a 5-criterion 1-5 rubric. Different family from the pipeline model on purpose.
- **Embeddings**: `paraphrase-multilingual-MiniLM-L12-v2` (HuggingFace) — single bilingual vector space for FAISS-based policy retrieval.
- **Coding harness**: Claude Code (Opus 4.7) — pair-coded the file end to end. I overruled it on (a) escaping literal `{...}` in the triage prompt, (b) replacing the post-filter with a FAISS-side `filter={"lang": ...}` after the first smoke-test returned Arabic citations for an English query, (c) the UTF-8 stdout fix for Windows.
- **Data**: The Arabic policy (`data/policy_ar.md`) was authored natively (not translated) with explicit instruction to use idiomatic feminine-default CS voice. Mock order DB and 14 eval cases were also generated; nothing was scraped.

## Setup (under 5 minutes)

You need Python 3.11 and Ollama installed.

```bash
# 1. Pull the two local models (one for the pipeline, one for the eval judge)
ollama pull qwen2.5:7b
ollama pull llama3.2

# 2. Install Python deps
py -3.11 -m pip install -r requirements.txt

# 3. Run the demo (default email, end-to-end)
py -3.11 src/main.py

# 4. Try your own email
py -3.11 src/main.py "subject here" "body here"

# 5. Run the full eval (14 cases, programmatic + LLM-as-judge)
py -3.11 src/evals.py            # full
py -3.11 src/evals.py --skip-judge   # ~5x faster, programmatic only
```

The first run downloads the multilingual embedding model (~470 MB) — subsequent runs use the cache.

## What's in this repo

```
mumz/
├── src/
│   ├── main.py           # the LangChain pipeline (triage → tool → RAG → reply)
│   └── evals.py          # 14 test cases + grading harness
├── data/
│   ├── policy_en.md      # mock Mumzworld returns / refunds / delivery policy (EN)
│   ├── policy_ar.md      # same policy authored natively in Arabic (not translated)
│   └── mock_orders.json  # 8 mock orders the tool-lookup step queries
├── requirements.txt
├── EVALS.md              # rubric, all 14 cases, scores, honest failures
├── TRADEOFFS.md          # why this problem, model choice, what got cut
└── README.md             # this file
```

## Architecture at a glance

```
┌─── input: {subject, body} ───┐
│                              │
▼                              │
[triage_prompt | qwen2.5:7b | StrOutputParser | parse_json | Pydantic.Triage]
│   on validation failure: retry once with the error fed back; on a second
│   failure: return needs_human=True, never fake a "valid" response
▼
[order_lookup_inator]   ─── Pydantic entities.order_id, fallback regex on
│                            email body, hits mock_orders.json
▼
[policy_retriever_inator] ─── multilingual MiniLM + FAISS, language-pinned
│                              top-K (k=4 for en/ar, k=5 for mixed pulling
│                              from both pools)
▼
[reply_generator_inator]  ─── per-language system prompt (EN / AR / mixed),
│                              skipped entirely when needs_human=True
▼
[final_assembler_inator] ─── Pydantic.FinalOutput
```

The pipeline is composed with LangChain's pipe operator (`|`) over `RunnableLambda` steps — the same shape as `THE_MASTER_CHAIN`.

## Tooling

| Layer | Choice | Why |
| --- | --- | --- |
| Coding harness | Claude Code (Opus 4.7) | Pair-coded the pipeline file-by-file; I stepped in to (a) escape literal braces in the triage prompt that LangChain was parsing as template variables, (b) replace post-filtering with FAISS-side `filter={"lang": ...}` after the first smoke test returned Arabic citations for an English query, (c) add UTF-8 stdout reconfig for Windows console. |
| Pipeline LLM | `qwen2.5:7b` via Ollama | Free, local, decent multilingual (Arabic + English are both first-class for Qwen 2.5). 4 GB on disk, runs on a laptop. |
| Judge LLM | `llama3.2` (3B) via Ollama | Different family from the pipeline model so the judge isn't literally grading itself. Smaller is fine for a 5-criteria rubric. |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Single model that handles EN and AR in the same vector space — needed because the policy doc is bilingual and the query language is detected at runtime. |
| Vector store | FAISS (in-memory) | Lightweight, no infra. Built once at import-time from the two markdown policy files. |
| Schema | Pydantic 2 | Validation + `model_dump_json` for clean output. The retry-once pattern feeds the validation error back to the model. |

**Provenance note.** The Arabic policy in `data/policy_ar.md` was written natively (not translated) by Claude with explicit instructions to use idiomatic Khaleeji-friendly MSA — verbs are feminine-default (since the customer-care voice talks to mothers), and idioms like "وقّعي" / "تواصلي معنا" are used instead of literal translations of "sign off" / "contact us".

## Known failure modes

See `EVALS.md` for the full picture. Headlines:
- **Abuse + legitimate complaint in the same email** (case 11) — Qwen sometimes anchors on the legitimate intent (`billing_issue`) and lets `needs_human` slip to false. Mitigation would be a separate sentiment-driven escalation gate after the triage call.
- **Severely under-specified emails** (case 13: "the thing is broken") — the model picks an intent confidently rather than expressing uncertainty. The `confidence < 0.5 → needs_human` rule in the prompt isn't enough on its own.
- **Reply hallucinations of dates** ("by this Friday") — the prompt forbids invented timelines but the model still occasionally adds one. A second-pass grounding check would be the right fix.
- **Borderline intent collisions** — `delivery_issue` vs `refund_request` when the customer asks for a shipping refund (case 14). Real ambiguity, not a clear bug.

## What I'd build next

- A grounding-check pass: re-prompt the model with its own draft and ask "is every factual claim in this reply present in the policy snippets or order data?". Reject and regenerate on miss.
- Replace the single Pydantic dict for `entities` with a typed sub-model so missing keys are caught at validation time, not at retrieval.
- A small thumb-up / thumb-down logger that lets a human reviewer flag bad replies; the flagged set becomes a continuously growing eval suite.
- Confidence calibration: log model self-confidence vs. eval pass rate over many runs, then fit a threshold rather than guessing 0.5.

## Time log

- Discovery / scoping (problem choice, schema design): ~30 min
- Pipeline implementation: ~75 min
- Smoke test + bug fixes (template braces, UTF-8 stdout, language-pinned retrieval): ~30 min
- Eval harness + 14 test cases: ~60 min
- Doc writing (README, EVALS, TRADEOFFS): ~45 min
- Total: ~4 hr.
