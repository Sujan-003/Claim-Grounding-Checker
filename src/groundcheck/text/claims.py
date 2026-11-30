"""Atomic claim decomposition.

Default mode is strictly rule-based (zero LLM calls): splits sentences, then
splits semicolons and coordinating conjunctions only when both sides exhibit a
verb-like clause structure so noun-phrase lists ("X and Y") stay intact.
An optional LLM decomposer is available behind config and counts its calls.
"""

from __future__ import annotations

import json
import re
from typing import Any

from groundcheck.schemas import Claim
from groundcheck.text.segment import split_sentences

_AUX_OR_MODAL_VERBS: frozenset[str] = frozenset(
    {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "can", "could", "will", "would", "shall", "should",
        "may", "might", "must", "cannot",
    }
)

_COMMON_VERBS: frozenset[str] = frozenset(
    {
        "accept", "accepts", "accepted",
        "allow", "allows", "allowed",
        "apply", "applies", "applied",
        "appear", "appears", "appeared",
        "become", "becomes", "became",
        "charge", "charges", "charged",
        "contain", "contains", "contained",
        "cost", "costs",
        "cover", "covers", "covered",
        "earn", "earns", "earned",
        "enable", "enables", "enabled",
        "end", "ends", "ended",
        "exceed", "exceeds", "exceeded",
        "exclude", "excludes", "excluded",
        "expire", "expires", "expired",
        "fail", "fails", "failed",
        "get", "gets", "got",
        "give", "gives", "gave",
        "guarantee", "guarantees", "guaranteed",
        "hold", "holds", "held",
        "include", "includes", "included",
        "increase", "increases", "increased",
        "keep", "keeps", "kept",
        "last", "lasts", "lasted",
        "limit", "limits", "limited",
        "list", "lists", "listed",
        "make", "makes", "made",
        "mean", "means", "meant",
        "need", "needs", "needed",
        "offer", "offers", "offered",
        "pay", "pays", "paid",
        "prevent", "prevents", "prevented",
        "provide", "provides", "provided",
        "receive", "receives", "received",
        "reduce", "reduces", "reduced",
        "remain", "remains", "remained",
        "require", "requires", "required",
        "return", "returns", "returned",
        "run", "runs", "ran",
        "send", "sends", "sent",
        "set", "sets",
        "ship", "ships", "shipped",
        "show", "shows", "showed",
        "start", "starts", "started",
        "state", "states", "stated",
        "store", "stores", "stored",
        "support", "supports", "supported",
        "take", "takes", "took",
        "use", "uses", "used",
        "want", "wants", "wanted",
        "work", "works", "worked",
    }
)

_NON_VERB_PREV: frozenset[str] = frozenset(
    {"a", "an", "the", "my", "your", "our", "their", "this", "that", "these", "those", "of", "in", "for", "to", "with", "by", "from", "on", "at"}
)

_CONJUNCTION_RE = re.compile(r"(?:,\s*(?:and|but|while|whereas|yet)\s+|\s+(?:and|but|while|whereas)\s+)", re.IGNORECASE)
_TRIVIAL_PRONOUN_RE = re.compile(r"^(it|this)\s+([a-z].*)$", re.IGNORECASE)
_LEADING_SUBJECT_DETS = frozenset({"the", "a", "an", "each", "every"})


def has_verb_structure(span: str) -> bool:
    """Return True if a text span appears to contain a finite/clause verb."""
    words = re.findall(r"[A-Za-z']+", span)
    if len(words) < 2:
        return False

    for idx, raw in enumerate(words):
        lower = raw.lower()
        if lower in _AUX_OR_MODAL_VERBS or lower in _COMMON_VERBS:
            return True
        if lower.endswith(("n't", "’t")):
            return True

        # Heuristic for inflected verbs not in the common list (skipping first word or noun modifiers).
        prev = words[idx - 1].lower() if idx > 0 else ""
        if idx > 0 and prev not in _NON_VERB_PREV and not raw[0].isupper():
            if len(lower) >= 5 and lower.endswith("ed"):
                return True
            if len(lower) >= 5 and lower.endswith(("izes", "ises", "ates", "ifies")):
                return True
    return False


def _split_on_conjunctions(clause: str) -> list[str]:
    """Recursively split a clause on coordinating conjunctions only when both halves are clausal."""
    for match in _CONJUNCTION_RE.finditer(clause):
        left = clause[: match.start()].strip(" ,")
        right = clause[match.end() :].strip(" ,")
        if has_verb_structure(left) and has_verb_structure(right):
            return _split_on_conjunctions(left) + _split_on_conjunctions(right)
    return [clause]


def _extract_simple_subject(clause: str) -> str | None:
    """Extract a simple leading noun-phrase subject before the first verb, if unambiguous."""
    tokens = clause.rstrip(".!?").split()
    subject_tokens: list[str] = []
    for tok in tokens:
        clean = tok.strip(",;:")
        lower = clean.lower()
        if lower in _AUX_OR_MODAL_VERBS or lower in _COMMON_VERBS or lower.endswith(("ed", "n't", "’t")):
            break
        subject_tokens.append(clean)
        if len(subject_tokens) > 3:
            return None

    if not subject_tokens:
        return None
    first = subject_tokens[0]
    if first.lower() in _LEADING_SUBJECT_DETS and len(subject_tokens) >= 2:
        return " ".join(subject_tokens)
    if first[0].isupper() and len(subject_tokens) <= 2:
        return " ".join(subject_tokens)
    return None


def _resolve_trivial_pronoun(prev_claim: str, next_claim: str) -> str:
    """Replace leading 'it '/'this ' only when the previous claim has an unmistakable simple subject."""
    pron_match = _TRIVIAL_PRONOUN_RE.match(next_claim)
    if not pron_match:
        return next_claim
    subject = _extract_simple_subject(prev_claim)
    if not subject:
        return next_claim
    return f"{subject} {pron_match.group(2)}"


def _ensure_period(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return stripped
    if stripped[-1] not in ".!?":
        return stripped + "."
    return stripped


def split_claims_rule_based(answer: str, *, sentence_splitter: str = "pysbd") -> list[Claim]:
    """Decompose an answer into atomic claims using deterministic rules (0 LLM calls)."""
    sentences = split_sentences(answer, method=sentence_splitter)
    claims: list[Claim] = []
    idx = 0
    prev_text: str | None = None

    for sentence in sentences:
        semi_parts = [p.strip() for p in sentence.split(";") if p.strip()]
        # Only accept semicolon split if every part has verb-like structure.
        if len(semi_parts) > 1 and all(has_verb_structure(p) for p in semi_parts):
            candidate_clauses = semi_parts
        else:
            candidate_clauses = [sentence.strip()]

        for clause in candidate_clauses:
            for sub in _split_on_conjunctions(clause):
                text = sub.strip()
                if not text:
                    continue
                if prev_text is not None:
                    text = _resolve_trivial_pronoun(prev_text, text)
                text = _ensure_period(text)
                claims.append(
                    Claim(
                        claim_id=f"c{idx}",
                        text=text,
                        source_sentence=sentence,
                        claim_index=idx,
                        decomposed_by="rule",
                    )
                )
                prev_text = text
                idx += 1

    return claims


def split_claims(
    answer: str,
    *,
    sentence_splitter: str = "pysbd",
    use_llm: bool = False,
    llm_client: Any = None,
    llm_model: str | None = None,
) -> list[Claim]:
    """Split an answer into atomic claims via rule-based logic or optional LLM decomposer."""
    if not use_llm:
        return split_claims_rule_based(answer, sentence_splitter=sentence_splitter)

    if llm_client is None or llm_model is None:
        raise ValueError("use_llm=True requires llm_client and llm_model so calls are accounted.")

    prompt = (
        "Split the following answer into concise, self-contained atomic claims.\n"
        "Return ONLY a JSON object with key 'claims' containing a list of strings.\n\n"
        f"Answer:\n{answer}"
    )
    response = llm_client.generate_json(model=llm_model, prompt=prompt)
    try:
        parsed = json.loads(response.text)
        raw_claims = parsed.get("claims", [])
        if isinstance(raw_claims, list) and all(isinstance(x, str) and x.strip() for x in raw_claims):
            return [
                Claim(
                    claim_id=f"c{i}",
                    text=_ensure_period(item),
                    source_sentence=answer.strip(),
                    claim_index=i,
                    decomposed_by="llm",
                )
                for i, item in enumerate(raw_claims)
            ]
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    return split_claims_rule_based(answer, sentence_splitter=sentence_splitter)
