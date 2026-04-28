# Tradeoffs

## Why email triage, and not one of the flashier examples in the brief

The brief listed eleven example projects. Voice memo → shopping list, gift finder, "Moms Verdict" review synthesis, pediatric symptom triage, etc. Most of these are customer-facing and demo-friendly. I picked **CS email triage** — the most ops-flavoured option — for three reasons:

1. **Highest unit-economics leverage at Mumzworld's scale.** A platform serving "millions of families" generates a five-figure monthly CS email volume. Even a partial deflection — say, the agent confidently auto-replies on order-status questions, which are the largest category at most e-commerce shops — pays back its cost on day one. A gift finder is a cool demo; it doesn't change the P&L by itself.
2. **It's the example with the most adversarial surface, which is exactly what the rubric wants to see.** "Uncertainty handling: does it know what it does not know?" is 15% of the score. Email triage gives us spam, abuse, jailbreaks, off-policy refund asks, medical questions, and code-switched messages all in the same input format. A gift finder doesn't naturally produce a "this customer is asking for medical advice" case.
3. **Multilingual matters here, not as decoration.** The brief flagged that Arabic must read native. CS replies are exactly where translated-from-English Arabic is most painful for the customer — it's the moment they're already frustrated. Forcing the agent to author in AR (not translate) is a real test of the multilingual claim.

Honourable mention I almost picked: the duplicate-product detector with embeddings. I rejected it because the brief says no scraping, and a synthetic catalog wouldn't have the messy real-world noise that makes near-duplicate detection interesting. Triage works fine on synthetic data — the failure modes don't depend on a real catalog.

## Model choice

| What | Choice | Alternatives considered |
| --- | --- | --- |
| Pipeline | `qwen2.5:7b` via Ollama (local) | OpenRouter free tier (Llama 3.3 70B, DeepSeek). Qwen 2.5 7B has surprisingly solid Arabic, runs on a laptop with no API key, and the user already had it cached. The brief explicitly says paid keys aren't needed to score well; running fully local was a deliberate choice to make the README's "5-minute setup" honest. |
| Judge | `llama3.2` 3B via Ollama | Same model as the pipeline. Rejected because asking Qwen to grade Qwen's output is the textbook self-evaluation bias trap. Llama 3.2 isn't a great evaluator either, but it's *different*, which is the point. |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` | `all-MiniLM-L6-v2` (English-only — the default in scrag). The bilingual policy doc breaks the English-only model: AR queries against EN chunks return noise. The multilingual variant is ~3x larger but gives roughly aligned EN/AR vector spaces. |
| Vector store | FAISS in-memory, rebuilt at import | Chroma, Pinecone, Postgres+pgvector. With ~30 chunks the index is trivial; persistence buys nothing for a 5-hour prototype. |

## How uncertainty is handled

Three layers, intentionally redundant:

1. **Schema-level.** `confidence: float` is required and the prompt instructs `confidence < 0.5 → needs_human=true`. The model sets it; the pipeline trusts it.
2. **Pydantic validation with retry.** If the first triage JSON fails to parse or fails validation, the bad output and the error are fed back to the model with one chance to repair. A second failure forces `needs_human=True, confidence=0.0` — never a silently-faked valid response.
3. **Reply-level.** The reply generator's system prompt is explicit: only the supplied policy snippets are facts. If the policy doesn't cover the case, the reply must say so and offer a human handoff. When `needs_human=True` from triage, the reply step is skipped entirely and `escalation_reason` is populated.

What this **doesn't** catch (and the eval shows it):
- A confident wrong call. Case 13 ("the thing is broken") returns confidence 0.80 with `needs_human=False` — the model is wrong but sure of itself. A self-reported confidence number from a 7B model is a weak signal.
- Mixed signals. Case 11 (abusive language plus a legitimate billing complaint) — the model anchored on the billing issue and skipped the abuse-escalation rule. A separate sentiment-only classifier with its own escalation gate would close this.

## What I cut

- **Streaming output / a UI.** A Streamlit page would have made the demo Loom prettier. Skipped because the JSON output is the actual contract — a CS team would consume this from a queue, not a chat box. The CLI demo is sufficient to prove correctness.
- **A separate sentiment-only escalation pass.** Would catch the abuse-plus-complaint failure mode (case 11). Estimated 30 min to add but I'd rather ship the eval first and let the failure show up honestly.
- **A grounding-check second pass.** "Is every claim in your reply backed by a snippet?" Would catch the "by this Friday" hallucination. Same reason — visible failure beats hidden mitigation in a 5-hour brief.
- **OpenRouter fallback.** A single env-flag switch to `Llama 3.3 70B` would lift quality on the harder cases. Not worth the dependency for a local-first prototype.
- **More languages.** GCC reality has Hindi/Urdu and Tagalog in CS too. The multilingual embedding model handles them; the per-language reply prompts don't. Easy add but out of scope for 5 hours.
- **Tool use beyond order lookup.** Could call a `get_warranty_terms(product_id)` tool, a `check_inventory(sku)` tool, etc. The mock DB lookup proves the pattern; more tools is execution, not new design.

## What I'd build next

In rough order of value-per-hour:

1. **Grounding-check pass on the reply.** Re-prompt the model with its draft + the policy snippets and ask whether every factual claim is supported. This eliminates the "by this Friday" class of hallucination, which is the single most damaging failure for a CS reply.
2. **Sentiment-only escalation gate.** Catches case-11-style abuse-plus-complaint mixes. Cheap and high precision.
3. **Confidence calibration.** Log self-reported confidence against eval pass rate over hundreds of runs, then learn a real threshold rather than the prompt-suggested 0.5.
4. **Continuous-learning eval set.** A thumbs-down button on each draft reply in CS tooling. Every flagged case lands in `evals.py` with its expected fix. The eval suite grows with the product.
5. **Replace Pydantic `entities: dict` with a typed sub-model.** Catches typos in keys at validation time. Two-line change but it's the right shape for a real system.

## Honest reflection

The thing that surprised me most was how confident a 7B model can be about wrong answers — case 13's "broken" → 0.80 is a real risk, not a theoretical one. The only durable fix is a separate, structured uncertainty signal (calibrated probabilities or an explicit "do you have enough information?" gate); asking the model to self-report confidence is not enough. That's a generalisable lesson, not a Mumzworld-specific one.
