"""Canonical claim-grounding labeling rubric shared across judge prompts and human review UI."""

LABELING_RUBRIC = """LABELING RUBRIC:
- SUPPORTED: Everything the claim asserts is stated in, or directly implied by, the evidence. A claim may be less detailed than the source; omitting a qualifier or condition does NOT make it unsupported.
- UNSUPPORTED: The claim asserts something not found in the evidence, or strengthens the source (e.g., "may" -> "must", "sometimes" -> "always", or adds a new fact, number, entity, or reason).
- CONTRADICTED: The evidence states the opposite or a different value (changed number, swapped entity, flipped negation)."""
