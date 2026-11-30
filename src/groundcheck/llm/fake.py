"""Deterministic offline FakeLLMClient for tests and offline runs."""

from __future__ import annotations

import json
import re
from typing import Any

from groundcheck.cost import CostTracker, estimate_tokens
from groundcheck.llm.base import LLMClient, LLMResponse
from groundcheck.llm.cache import DiskLLMCache
from groundcheck.text.normalize import content_stems, extract_numbers_and_units

_CLAIM_BLOCK_RE = re.compile(r"<claim>\s*(.*?)\s*</claim>", re.DOTALL)
_EVIDENCE_LINE_RE = re.compile(r"<evidence_unit\s+id=\"([^\"]+)\">\s*(.*?)\s*</evidence_unit>", re.DOTALL)
_NEGATION_RE = re.compile(
    r"\b(not|no|never|nor|neither|cannot|can't|won't|didn't|doesn't|isn't|aren't|without|none|non-[a-z]+)\b",
    re.IGNORECASE,
)


class FakeLLMClient(LLMClient):
    """Deterministic offline LLM client labeled OFFLINE / FAKE LLM."""

    provider_name = "fake"
    is_fake = True

    def __init__(
        self,
        *,
        cache: DiskLLMCache | None = None,
        cost_tracker: CostTracker | None = None,
        scripted_outputs: list[str] | None = None,
    ) -> None:
        super().__init__(cache=cache, cost_tracker=cost_tracker)
        self._scripted_outputs = list(scripted_outputs) if scripted_outputs else []

    def _call_api(
        self,
        *,
        model: str,
        prompt: str,
        system_instruction: str | None = None,
        response_schema: Any = None,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> LLMResponse:
        if self._scripted_outputs:
            output_text = self._scripted_outputs.pop(0)
        elif "Return ONLY a JSON object with key 'claims'" in prompt:
            output_text = self._fake_decompose(prompt)
        else:
            output_text = self._fake_judge(prompt)

        in_tokens = estimate_tokens((system_instruction or "") + prompt)
        out_tokens = estimate_tokens(output_text)
        return LLMResponse(
            text=output_text,
            model=f"fake/{model}",
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            token_source="estimated_chars_div_4",
            latency_ms=1.0,
            cached=False,
            is_fake=True,
        )

    @staticmethod
    def _fake_decompose(prompt: str) -> str:
        marker = "Answer:\n"
        answer = prompt.split(marker, 1)[1].strip() if marker in prompt else prompt.strip()
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
        return json.dumps({"claims": parts})

    @staticmethod
    def _fake_judge(prompt: str) -> str:
        claim_match = _CLAIM_BLOCK_RE.search(prompt)
        claim_text = claim_match.group(1).strip() if claim_match else ""
        ev_matches = _EVIDENCE_LINE_RE.findall(prompt)

        if not ev_matches:
            payload = {
                "verdict": "UNSUPPORTED",
                "evidence_ids": [],
                "quote": "",
                "reason": "OFFLINE / FAKE LLM: no evidence units provided.",
            }
            return json.dumps(payload)

        claim_stems = set(content_stems(claim_text))
        claim_nums = {(m.normalized_value, m.unit) for m in extract_numbers_and_units(claim_text)}
        claim_neg = bool(_NEGATION_RE.search(claim_text))

        best_id, best_text, best_overlap = ev_matches[0][0], ev_matches[0][1].strip(), -1.0
        for eid, etext in ev_matches:
            estems = set(content_stems(etext))
            overlap = len(claim_stems & estems) / max(1, len(claim_stems))
            if overlap > best_overlap:
                best_overlap = overlap
                best_id = eid
                best_text = etext.strip()

        ev_nums = {(m.normalized_value, m.unit) for m in extract_numbers_and_units(best_text)}
        ev_neg = bool(_NEGATION_RE.search(best_text))

        if best_overlap < 0.25:
            verdict = "UNSUPPORTED"
            reason = "OFFLINE / FAKE LLM: low lexical overlap with provided evidence."
            evidence_ids: list[str] = []
            quote = ""
        elif (claim_nums and ev_nums and not claim_nums.issubset(ev_nums)) or (claim_neg != ev_neg):
            verdict = "CONTRADICTED"
            reason = "OFFLINE / FAKE LLM: number or negation mismatch against closest evidence."
            evidence_ids = [best_id]
            quote = best_text
        else:
            verdict = "SUPPORTED"
            reason = "OFFLINE / FAKE LLM: claim aligns with closest evidence unit."
            evidence_ids = [best_id]
            quote = best_text

        return json.dumps(
            {
                "verdict": verdict,
                "evidence_ids": evidence_ids,
                "quote": quote,
                "reason": reason,
            }
        )
