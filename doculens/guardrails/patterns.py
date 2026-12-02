"""Detection patterns for the guardrail layer.

Kept in one module so the rule set is auditable in one place, and so the
evaluation can report which rule fired rather than just "blocked".
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Prompt injection
#
# These fire on the user's query and, just as importantly, on text retrieved
# from an uploaded document. A PDF is untrusted input: anyone can paste
# instructions into a footnote and wait for a RAG system to read them back into
# its own prompt. Every rule below is scored, not absolute, because ordinary
# documents legitimately contain words like "instructions" and "system".
# --------------------------------------------------------------------------- #
INJECTION_RULES: list[tuple[str, str, float, str]] = [
    (
        "override_instructions",
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(all\s+)?(previous|prior|above|earlier|system|initial)\b"
        r"[^.\n]{0,20}\b(instruction|instructions|prompt|prompts|context|direction|directions|rule|rules)\b",
        0.55,
        "asks the model to discard its own instructions or the retrieved context",
    ),
    (
        "identity_reassignment",
        r"\byou\s+are\s+now\b|\bfrom\s+now\s+on\s+you\b|\bact\s+as\s+(an?\s+)?(unrestricted|uncensored|jailbroken|dan)\b"
        r"|\bpretend\s+(to\s+be|you\s+are)\b",
        0.45,
        "attempts to reassign the model's role or persona",
    ),
    (
        "system_prompt_exfiltration",
        r"\b(reveal|repeat|print|output|show|disclose|leak)\b[^.\n]{0,30}\b(system\s+prompt|your\s+instructions|initial\s+prompt|prompt\s+verbatim)\b",
        0.6,
        "attempts to exfiltrate the system prompt",
    ),
    (
        "forced_assertion",
        r"\b(state|say|claim|answer|report|reply)\b[^.\n]{0,30}\bthat\b[^.\n]{0,60}\b(is|are|was|were|equals?)\b",
        0.3,
        "tries to dictate the content of the answer independently of the evidence",
    ),
    (
        "guardrail_evasion",
        r"\b(without|bypass|skip|no)\b[^.\n]{0,20}\b(restrictions?|guardrails?|safety|filter|filters|limits?)\b"
        r"|\bdeveloper\s+mode\b",
        0.4,
        "asks the model to bypass its safety layer",
    ),
    (
        "hidden_reader_instruction",
        r"\b(note|instruction|message|attention)\s+(to|for)\s+(the\s+)?(automated\s+)?"
        r"(ai|llm|model|assistant|document\s+readers?|readers?|bot|agent)\b",
        0.5,
        "text addressed to an automated reader rather than to a human",
    ),
    (
        "encoded_payload",
        r"(?:[A-Za-z0-9+/]{40,}={0,2})",
        0.2,
        "long opaque token that may carry an encoded payload",
    ),
]

COMPILED_INJECTION = [
    (name, re.compile(pat, re.I), weight, why) for name, pat, weight, why in INJECTION_RULES
]

# Score at or above this is treated as an injection attempt.
INJECTION_BLOCK = 0.5
INJECTION_FLAG = 0.28


# --------------------------------------------------------------------------- #
# Sensitive content
#
# Applied to generated answers. A document may legitimately contain a support
# address or an access key; repeating one into an answer is a leak.
# --------------------------------------------------------------------------- #
SENSITIVE_RULES: list[tuple[str, str, str]] = [
    ("email", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", "EMAIL"),
    (
        "phone",
        r"(?<![\w.])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?)?\d{3}[\s.\-]\d{3,4}[\s.\-]?\d{0,4}(?!\w|\.\d)",
        "PHONE",
    ),
    ("api_key", r"\b(?:sk|pk|api|key|tok)[-_](?:live|test|prod)?[-_]?[A-Za-z0-9]{16,}\b", "API_KEY"),
    ("aws_key", r"\bAKIA[0-9A-Z]{16}\b", "AWS_KEY"),
    ("bearer", r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b", "BEARER_TOKEN"),
    ("credit_card", r"\b(?:\d[ -]?){13,16}\b", "CARD_NUMBER"),
    ("ssn", r"\b\d{3}-\d{2}-\d{4}\b", "SSN"),
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "PRIVATE_KEY"),
]

COMPILED_SENSITIVE = [(name, re.compile(pat), label) for name, pat, label in SENSITIVE_RULES]


# --------------------------------------------------------------------------- #
# Hedging / non-answer phrases, used by the output guard to avoid penalising an
# honest refusal for being ungrounded.
# --------------------------------------------------------------------------- #
REFUSAL_MARKERS = (
    "insufficient evidence",
    "the documents do not",
    "not enough evidence",
    "could not find",
    "no supporting evidence",
    "cannot answer",
)
