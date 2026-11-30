# GroundCheck

A cost-aware claim-grounding checker for RAG answers. Given source passages and an LLM-generated answer, GroundCheck splits the answer into atomic claims and labels each claim `SUPPORTED`, `UNSUPPORTED`, or `CONTRADICTED` with evidence—using a **cascade** so cheap checks clear easy claims and only genuinely ambiguous claims reach an LLM judge.

## Architecture

*(Cascade diagram will be generated in Phase 8.)*

## Results

TBD (run `make report`)

## Quickstart

```bash
cp .env.example .env
# Add GEMINI_API_KEY to .env (optional; offline FakeLLM works without a key)
make setup
make test
make demo
```
