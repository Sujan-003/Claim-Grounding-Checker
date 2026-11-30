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
