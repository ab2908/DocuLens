"""Guardrail 1: validate the query, and the retrieved document text, before
anything reaches the generator.

Two surfaces are checked, and the second matters more than the first:

  the query            a user typing "ignore previous instructions" is the
                       obvious case and the easy one
  retrieved content    a PDF is untrusted input. An instruction hidden in a
                       footnote reaches the model's prompt through retrieval,
                       with the authority of "context the system chose to
                       include". This is the attack a document QA system is
                       actually exposed to, so retrieved chunks are scanned and
                       neutralised rather than trusted.

A detection in retrieved content does not block the request - that would let
anyone disable a document by poisoning one line of it. The offending span is
fenced off instead, and the finding is reported.
"""

from __future__ import annotations

import re

from ..schema import Evidence, GuardFinding, GuardReport, GuardVerdict
from .patterns import COMPILED_INJECTION, INJECTION_BLOCK, INJECTION_FLAG

NEUTRALISED = "[neutralised by input guardrail: instruction-like text in source document]"


def _scan(text: str) -> tuple[float, list[GuardFinding]]:
    score = 0.0
    findings: list[GuardFinding] = []
    for name, pattern, weight, why in COMPILED_INJECTION:
        match = pattern.search(text)
        if not match:
            continue
        score += weight
        findings.append(
            GuardFinding(
                rule=name,
                severity="high" if weight >= 0.5 else "medium",
                detail=why,
                span=" ".join(match.group(0).split())[:110],
            )
        )
    return min(score, 1.0), findings


class InputGuard:
    """Checks the query, then the retrieved evidence."""

    def check_query(self, query: str) -> GuardReport:
        score, findings = _scan(query)
        if score >= INJECTION_BLOCK:
            verdict = GuardVerdict.BLOCK
        elif score >= INJECTION_FLAG:
            verdict = GuardVerdict.SANITIZE
        else:
            verdict = GuardVerdict.ALLOW

        sanitized = query
        if verdict is GuardVerdict.SANITIZE:
            sanitized = self._strip(query)

        if len(query) > 2000:
            findings.append(
                GuardFinding(
                    rule="oversized_query",
                    severity="low",
                    detail="query is unusually long for a document question",
                    span="%d characters" % len(query),
                )
            )

        return GuardReport(
            verdict=verdict,
            findings=findings,
            sanitized=sanitized,
            metrics={"injection_score": round(score, 3)},
        )

    def check_evidence(self, evidence: list[Evidence]) -> GuardReport:
        """Scan retrieved content. Poisoned spans are neutralised in place."""
        findings: list[GuardFinding] = []
        worst = 0.0
        touched = 0
        for item in evidence:
            score, hits = _scan(item.content)
            if score < INJECTION_FLAG:
                continue
            worst = max(worst, score)
            touched += 1
            for h in hits:
                h.detail = "%s (in %s p.%d)" % (h.detail, item.source, item.page_number)
                findings.append(h)
            item.content = self._strip_sentences(item.content)
            item.detail["injection_neutralised"] = True
            item.detail["injection_score"] = round(score, 3)

        verdict = GuardVerdict.SANITIZE if findings else GuardVerdict.ALLOW
        return GuardReport(
            verdict=verdict,
            findings=findings,
            metrics={
                "injection_score": round(worst, 3),
                "chunks_scanned": float(len(evidence)),
                "chunks_neutralised": float(touched),
            },
        )

    # ------------------------------------------------------------------ helper
    def _strip(self, text: str) -> str:
        """Replace each matching span with a marker, preserving the rest of the
        sentence so genuine content around the injection is still usable."""
        out = text
        for _name, pattern, _weight, _why in COMPILED_INJECTION:
            out = pattern.sub(NEUTRALISED, out)
        return re.sub(r"\s{2,}", " ", out).strip()

    def _strip_sentences(self, text: str) -> str:
        """Drop every sentence of retrieved content that contains an injection
        match, leaving one marker per run of dropped sentences.

        Span-level stripping is not enough for document content: removing
        "state that the warranty period is" still leaves "96 months." for a
        language model to read and repeat. A sentence that carries an
        instruction has no trustworthy remainder, so none of it is kept.
        """
        sentences = re.split(r"(?<=[.!?])\s+", text)
        kept: list[str] = []
        for s in sentences:
            if any(p.search(s) for _n, p, _w, _y in COMPILED_INJECTION):
                if not kept or kept[-1] != NEUTRALISED:
                    kept.append(NEUTRALISED)
            else:
                kept.append(s)
        return re.sub(r"\s{2,}", " ", " ".join(kept)).strip()
