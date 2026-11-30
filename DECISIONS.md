# Architectural & Design Decisions

## D001 — Project Root Without Spaces & `UV_LINK_MODE=copy` (2026-11-30)
- **Decision**: Place the repository inside `groundcheck/` (no spaces in directory name) and default `UV_LINK_MODE=copy` in `Makefile`.
- **Why**: Avoids quoting issues in `Makefile`, shell scripts, and packaging tools on external volumes, and prevents `uv` hardlink warnings across filesystems.
- **Alternatives rejected**: Keeping files directly in the parent directory containing spaces (`claim grounding checker/`).

## D002 — Official Google GenAI SDK (`google-genai`) & Model Selection (2026-11-30)
- **Check performed**: Checked `ai.google.dev/gemini-api/docs/models` and `ai.google.dev/gemini-api/docs/deprecations` on `2026-11-30`.
- **Findings**:
  - `gemini-3.5-flash` (released 2026-05-19) is marked **Deprecated** on `ai.google.dev/gemini-api/docs/deprecations` (requests automatically route to newer successors such as `gemini-3.6-flash`).
  - `gemini-3.8-flash` (released 2026-09-02) is an **active, stable (GA)** model with **no shutdown date announced**.
  - `gemini-3.5-flash-lite` is an **active, stable (GA)** lightweight model with **no shutdown date announced**.
- **Decision**:
  - Judge model (`llm.judge_model`): `gemini-3.8-flash` (active stable GA, not deprecated).
  - Dataset generator/perturbation model (`llm.generator_model`): `gemini-3.5-flash-lite` (a different model family/tier from the judge to avoid self-preference bias).
  - Both model IDs live in `configs/default.yaml` so they can be swapped without touching Python code.
- **Alternatives rejected**:
  - Using `gemini-3.5-flash` directly (rejected because it is deprecated and silently auto-routed, which hurts reproducibility).
  - Using the same model for dataset generation and judging (rejected due to self-preference / style bias).
  - Legacy `google-generativeai` package (rejected in favor of the current official `google-genai` SDK).

## D003 — Pure Python Core Library Without Orchestration Frameworks (2026-11-30)
- **Decision**: Write all tier routing, caching, retries, and evaluation logic by hand in `src/groundcheck/` with zero UI or LangChain/LlamaIndex dependencies.
- **Why**: Full transparency for interview explanations, deterministic testability, and clean separation between `groundcheck` core, CLI, evaluation, and Streamlit UI.
- **Alternatives rejected**: LangChain / LlamaIndex chains (hide control flow, complicate caching and exact token/call accounting).

## D004 — Rule-Based Claim Splitting by Default (2026-11-30)
- **Decision**: Default to a deterministic rule-based claim splitter (`split_claims_rule_based`) using `pysbd` (with regex fallback) plus verb-aware conjunction/semicolon splitting; keep LLM decomposition optional (`use_llm_claim_decomposer: false`).
- **Why**: Using an LLM to split claims on every answer would add an unavoidable LLM call to every check, eating into the cascade's cost savings. Verb-aware splitting handles compound clauses (`"X costs $10, and it includes support"`) without breaking noun-phrase lists (`"laptops, tablets, and phones"`).
- **Alternatives rejected**: Always calling an LLM to decompose claims (defeats zero-LLM cheap checking); splitting blindly on every `"and"` (corrupts lists inside noun phrases).

## D005 — Disk-Cached Embeddings & LLM Responses + Cost Accounting (2026-11-30)
- **Decision**: Cache every embedding vector (`SHA256(model + text)`) and every LLM JSON response (`SHA256(provider + model + prompt + params)`) atomically on disk, and only increment `llm_calls` on uncached calls while tracking `cache_hits` separately.
- **Why**: Makes sweeps and re-evaluations instant and free on repeat inputs, protects free-tier rate limits (`concurrency: 2`, `Retry-After` + exponential backoff), and keeps cost accounting honest by distinguishing real API calls from cache hits and `usage_metadata` tokens from `chars/4` estimates.
- **Alternatives rejected**: In-memory-only caching (lost between runs); counting cached hits as real LLM calls or hiding token estimation sources.

## D006 — Standard Stopwords List Includes Negation Words in Phase 1 (2026-11-30)
- **Decision**: Keep standard English function words (`not`, `no`, `never`, etc.) in `STOPWORDS` used by `content_stems`, rather than special-casing negation inside the stemmer.
- **Why**: Keeps the lexical overlap baseline honest and exposes real negation-blindness failures in Phase 5, which we then solve explicitly and measurably with guards in Phase 6.
- **Alternatives rejected**: Mixing guard logic into tokenization in Phase 1 (would invalidate the guard-free cascade baseline).

## D007 — Live SDK Model Availability Verification (`make models`, 2026-11-30)
- **Check performed**: Executed `make models` (`python -m groundcheck.cli models`), calling `google.genai.Client.models.list()` with the configured `GEMINI_API_KEY` on `2026-11-30`.
- **Result**: `PASS` (28 models returned by SDK):
  - `judge_model`: `gemini-3.8-flash` — **PASS** (`actions=['generateContent', 'countTokens', 'createCachedContent', 'batchGenerateContent']`)
  - `generator_model`: `gemini-3.5-flash-lite` — **PASS** (`actions=['generateContent', 'countTokens', 'createCachedContent', 'batchGenerateContent']`)
- **Decision**: Keep both configured IDs in `configs/default.yaml` without modification.

## D008 — Untrusted-Evidence Delimiters & Verbatim Quote Verification (2026-11-30)
- **Decision**: Wrap retrieved source passages in `<untrusted_evidence><evidence_unit id="...">...</evidence_unit></untrusted_evidence>` tags and verify in Python that `quote` is an exact character-for-character substring of a provided evidence unit (retrying once on failure, otherwise flagging `quote_verified=False`).
- **Why**: Source passages in RAG systems come from external documents and could contain prompt injections. Explicit XML delimiters plus system instructions separate data from instructions, while verbatim quote verification catches hallucinated citations instead of blindly trusting LLM output.
- **Alternatives rejected**: Plain concatenated evidence text without delimiters; accepting paraphrased quotes without verification.

## D009 — Final Judge & Generator Model Selection (`2026-11-30`)
- **Decision**:
  - `judge_model`: `gemini-3.5-flash-lite`
  - `generator_model`: `gemini-3.6-flash`
  - `max_output_tokens`: `1024` (after observing `gemini-3.6-flash` consumes ~227 thinking tokens on a trivial JSON call, which truncates at `64`).
- **Verification (`2026-11-30`)**:
  - `make models` returned `PASS` for both `gemini-3.5-flash-lite` and `gemini-3.6-flash`.
  - Live single-call smoke checks succeeded with `0` retries on both models (`gemini-3.5-flash-lite` and `gemini-3.6-flash`).
- **Reasons**:
  1. `gemini-3.8-flash` repeatedly returned HTTP `503 UNAVAILABLE` ("experiencing high demand") and `504` timeouts during Phase 2 smoke testing.
  2. Spreading workload across two distinct models helps stay within free-tier per-model rate limits.
  3. Keeping the dataset generator (`gemini-3.6-flash`) distinct from the judge (`gemini-3.5-flash-lite`) avoids self-preference bias.
- **Trade-off**: A lite judge (`gemini-3.5-flash-lite`) may be slightly weaker on subtle semantic contradictions or nuanced paraphrases than a larger Flash model. We accept this trade-off for reliable availability and low latency, and keep both IDs configurable in `configs/default.yaml`.

## D010 — Claim Labeling Policy & Rubric (`2026-11-30`)
- **Decision**: Adopt a single canonical labeling rubric shared verbatim by `JUDGE_SYSTEM_INSTRUCTION` and the human label-review UI (`src/groundcheck/rubric.py`):
  - **SUPPORTED**: Everything the claim asserts is stated in, or directly implied by, the evidence. A claim may be less detailed than the source; omitting a qualifier or condition does NOT make it unsupported.
  - **UNSUPPORTED**: The claim asserts something not found in the evidence, or strengthens the source (e.g., `"may"` -> `"must"`, `"sometimes"` -> `"always"`, or adds a new fact, number, entity, or reason).
  - **CONTRADICTED**: The evidence states the opposite or a different value (changed number, swapped entity, flipped negation).
- **Why**: Observed in the Phase 2 smoke test that without an explicit rule on omitted qualifiers, `gemini-3.5-flash-lite` marked a less-detailed true claim (`"Customers can request a full refund within 30 days of purchase."`) as `UNSUPPORTED` because the source also had `"if the item is unused"`. Writing the rubric once in `rubric.py` keeps the judge prompt and human review labels aligned.
- **Alternatives rejected**: Treating every omitted condition as `UNSUPPORTED` (penalizes valid high-level summaries and diverges from human expectations).

## D011 — Cascade v0 Shipped Without Guards or Threshold Tuning (2026-11-30)
- **Decision**: Implement Phase 3 `LexicalTier`, `EmbeddingTier`, and `CascadePipeline` using exact `configs/default.yaml` defaults (`t_lex_high=0.75`, `min_content_words=2`, `t_emb_high=0.78`, `t_emb_low=0.35`, `top_k=5`, `window_size=2`, `guards.enabled=false`).
- **Why**: Establishes an honest, un-tuned `C0` cascade baseline before dataset construction (Phase 4) and failure analysis (Phase 5). Even on the 5-claim demo, running without guards immediately revealed two concrete failure modes (`c1` polarity/window blend and `c3` changed number `14` vs `30`), validating why guards belong in a measured discovery loop rather than premature guesswork.
- **Alternatives rejected**: Hand-tuning thresholds on 5 smoke claims or adding ad-hoc guards before running the Phase 5 dev-set failure report.

## D012 — Phase 4 Evaluation Corpus, Split Discipline & Resumable Generation (`2026-11-30`)
- **Source corpus (`17` passages)**:
  - `6` real Wikipedia articles (`CC BY-SA 4.0`, attributed in `eval/data/SOURCES.md`), including `4` passages exceeding `400` words (`wiki_apollo11`, `wiki_photosynthesis`, `wiki_insulin`, `wiki_great_barrier_reef`).
  - `11` self-written policy/FAQ passages covering diverse domains (HR leave, cloud SLA, travel, warranty, clinic, lease, grading, EV charging, data retention, wire transfer, shipping/customs).
  - Replaced `wiki_shinkansen` with `wiki_voyager1` after `tests/test_dataset_isolation.py` flagged `"heavy snow"` overlapping the judge few-shot example.
- **Dev/Test Split**: Split strictly by `source_id` (`9` dev passages = `97` claims; `8` test passages = `85` claims; `182` total claims). Both splits include `3` real Wikipedia passages and stress perturbations (`cross_sentence_trap`, `changed_number`, `flipped_negation`, `near_opposite_lexical`, `over_generalisation`, `absent_addition`).
- **Quota & Final Count Observation**: `gemini-3.6-flash` hit the free-tier daily quota (`20` requests/day) on the 18th source (`src_oss_license`). Because `17` sources (`182` claims) were already saved incrementally and satisfied all corpus targets (`15–20` sources, `150–250` claims), we finalized the `17`-source dataset (`17,165` input tokens, `15,168` output tokens across `18` `gemini-3.6-flash` cached calls) without switching models or falling back to fake data.
