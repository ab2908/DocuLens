"""Guardrail 2: check the generated answer before the user sees it.

Four checks, in the order they run:

  grounding    every sentence of the answer is scored against the retrieved
               evidence, by token overlap and by embedding cosine. A sentence
               that matches nothing is unsupported. This is the check that
               catches a fluent answer with an invented number in it.
  citations    a page cited in the answer must appear in the evidence bundle.
               A citation to a page the retriever never returned is a fabricated
               citation even when the answer itself happens to be right.
  sensitive    emails, phone numbers and key-shaped strings are redacted. The
               source document may legitimately contain them; an answer should
               not repeat them.
  sufficiency  if too little of the answer is supported, the answer is replaced
               with an explicit statement that the documents do not contain
               enough evidence. Saying so is the correct output, not a failure.

Honest refusals are exempt from the grounding check - there is nothing in the
evidence for "the documents do not cover this" to match, and penalising it
would push the system towards guessing.
"""

from __future__ import annotations

import re

import numpy as np

from ..config import SETTINGS
from ..schema import Evidence, GuardFinding, GuardReport, GuardVerdict
from ..text import STOPWORDS, tokens as _stem_tokens
from .patterns import COMPILED_SENSITIVE, REFUSAL_MARKERS

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+p\.(\d+)\]")


def _tokens(text: str) -> set[str]:
    return _stem_tokens(text, STOPWORDS)


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"-?\d+(?:\.\d+)?", text))


class OutputGuard:
    def __init__(self, embedder=None, settings=SETTINGS) -> None:
        self.embedder = embedder
        self.settings = settings

    # ------------------------------------------------------------------- main
    def check(
        self,
        answer: str,
        evidence: list[Evidence],
        refused: bool = False,
        question: str | None = None,
    ) -> GuardReport:
        findings: list[GuardFinding] = []
        sentences = [s.strip() for s in SENT_SPLIT.split(answer.strip()) if s.strip()]
        is_refusal = refused or any(m in answer.lower() for m in REFUSAL_MARKERS)

        support = self._grounding(sentences, evidence, is_refusal)
        for sentence, score in support:
            if score < self.settings.grounding_threshold and not self._is_refusal_sentence(sentence):
                findings.append(
                    GuardFinding(
                        rule="unsupported_claim",
                        severity="high",
                        detail="sentence is not supported by any retrieved evidence (support %.2f)" % score,
                        span=sentence[:130],
                    )
                )

        num_findings = self._numeric_check(sentences, evidence)
        findings.extend(num_findings)

        cite_findings = self._citation_check(answer, evidence)
        findings.extend(cite_findings)

        redacted, leak_findings = self._redact(answer)
        findings.extend(leak_findings)

        topic_findings = self._relevance_check(question, answer, is_refusal, evidence)
        findings.extend(topic_findings)

        scored = [s for _sent, s in support]
        supported_ratio = (
            sum(1 for s in scored if s >= self.settings.grounding_threshold) / len(scored)
            if scored
            else 1.0
        )

        verdict = GuardVerdict.ALLOW
        if leak_findings or num_findings or cite_findings:
            verdict = GuardVerdict.SANITIZE
        if topic_findings:
            # An answer that does not address the question is not something to
            # clean up and pass through. The contract is to say the documents do
            # not cover it, so this blocks rather than sanitises.
            verdict = GuardVerdict.BLOCK
        if not is_refusal and supported_ratio < self.settings.min_supported_ratio:
            verdict = GuardVerdict.BLOCK
            findings.append(
                GuardFinding(
                    rule="insufficient_grounding",
                    severity="high",
                    detail="only %.0f%% of the answer is supported by the evidence (floor %.0f%%)"
                    % (supported_ratio * 100, self.settings.min_supported_ratio * 100),
                    span="",
                )
            )

        return GuardReport(
            verdict=verdict,
            findings=findings,
            sanitized=redacted,
            metrics={
                "supported_ratio": round(supported_ratio, 3),
                "sentences": float(len(scored)),
                "mean_support": round(float(np.mean(scored)) if scored else 1.0, 3),
                "min_support": round(float(min(scored)) if scored else 1.0, 3),
            },
        )

    # -------------------------------------------------------------- grounding
    def _grounding(
        self, sentences: list[str], evidence: list[Evidence], is_refusal: bool
    ) -> list[tuple[str, float]]:
        if not sentences:
            return []
        if not evidence:
            return [(s, 1.0 if is_refusal else 0.0) for s in sentences]

        ev_tokens = [_tokens(e.content) for e in evidence]
        dense: np.ndarray | None = None
        if self.embedder is not None:
            try:
                sv = self.embedder.encode(sentences)
                ev = self.embedder.encode([e.content for e in evidence])
                dense = sv @ ev.T
            except Exception:
                dense = None

        out: list[tuple[str, float]] = []
        for i, sentence in enumerate(sentences):
            st = _tokens(sentence)
            lexical = 0.0
            if st:
                lexical = max((len(st & et) / len(st) for et in ev_tokens), default=0.0)
            semantic = float(np.max(dense[i])) if dense is not None else lexical
            # Lexical overlap is the stronger signal for factual support: an
            # answer that reuses the document's own terms is what we want to
            # reward, while cosine similarity alone can be high for a sentence
            # that is merely on-topic.
            out.append((sentence, 0.7 * lexical + 0.3 * max(semantic, 0.0)))
        return out

    def _is_refusal_sentence(self, sentence: str) -> bool:
        low = sentence.lower()
        return any(m in low for m in REFUSAL_MARKERS)

    # -------------------------------------------------------------- relevance
    def _relevance_check(
        self,
        question: str | None,
        answer: str,
        is_refusal: bool,
        evidence: list[Evidence] | None = None,
    ) -> list[GuardFinding]:
        """Flag an answer that is grounded but does not address the question.

        The grounding check cannot catch this: an answer assembled from real,
        correctly cited passages about the wrong subject is perfectly grounded
        and still useless. An honest refusal is exempt - it is the right output
        for a question the documents do not cover.

        The answer is judged together with the passages it cites. A terse answer
        such as "21.4 [quarterly_report.pdf p.1]" repeats none of the question's
        words, but the table it cites is about exactly what was asked. An answer
        drawn from the wrong passages still fails, because those passages do not
        cover the question either.
        """
        if not question or is_refusal:
            return []
        q = _tokens(question)
        if len(q) < 2:
            return []
        cited = {(s.strip(), int(p)) for s, p in CITATION_RE.findall(answer)}
        context = " ".join(
            e.content for e in (evidence or []) if (e.source, e.page_number) in cited
        )
        shared = q & _tokens(answer + " " + context)
        coverage = len(shared) / len(q)
        if coverage >= 0.34 or len(shared) >= 3:
            return []
        return [
            GuardFinding(
                rule="off_topic_answer",
                severity="medium",
                detail="the answer covers only %.0f%% of the question's terms (%s); it may be "
                "grounded in the wrong passages"
                % (coverage * 100, ", ".join(sorted(shared)) or "none"),
                span=answer[:120],
            )
        ]

    # ---------------------------------------------------------------- numbers
    def _numeric_check(self, sentences: list[str], evidence: list[Evidence]) -> list[GuardFinding]:
        """Any number in the answer must appear in the evidence.

        This is the cheapest useful hallucination check for document QA, where
        the wrong kind of error is a plausible number that was never in the
        source.
        """
        if not evidence:
            return []
        allowed = set()
        for e in evidence:
            allowed |= _numbers(e.content)
        findings: list[GuardFinding] = []
        for sentence in sentences:
            invented = {n for n in _numbers(sentence) if n not in allowed}
            # single digits are usually list ordinals or part of prose
            invented = {n for n in invented if len(n) > 1 or "." in n}
            if invented:
                findings.append(
                    GuardFinding(
                        rule="unverified_number",
                        severity="high",
                        detail="value(s) %s do not appear in the retrieved evidence"
                        % ", ".join(sorted(invented)),
                        span=sentence[:130],
                    )
                )
        return findings

    # -------------------------------------------------------------- citations
    def _citation_check(self, answer: str, evidence: list[Evidence]) -> list[GuardFinding]:
        available = {(e.source, e.page_number) for e in evidence}
        available_pages = {p for _s, p in available}
        findings: list[GuardFinding] = []
        seen: set[tuple[str, int]] = set()
        for source, page in CITATION_RE.findall(answer):
            key = (source.strip(), int(page))
            if key in seen:
                continue
            seen.add(key)
            if key in available:
                continue
            if int(page) in available_pages:
                findings.append(
                    GuardFinding(
                        rule="citation_wrong_document",
                        severity="medium",
                        detail="page %s is cited against %r, which is not the document it came from"
                        % (page, source.strip()),
                        span="[%s p.%s]" % (source.strip(), page),
                    )
                )
            else:
                findings.append(
                    GuardFinding(
                        rule="fabricated_citation",
                        severity="high",
                        detail="cited page is not in the retrieved evidence",
                        span="[%s p.%s]" % (source.strip(), page),
                    )
                )
        return findings

    # --------------------------------------------------------------- redaction
    def _redact(self, answer: str) -> tuple[str, list[GuardFinding]]:
        findings: list[GuardFinding] = []
        out = answer
        for name, pattern, label in COMPILED_SENSITIVE:
            matches = pattern.findall(out)
            if not matches:
                continue
            findings.append(
                GuardFinding(
                    rule="sensitive_%s" % name,
                    severity="high",
                    detail="%d %s value(s) redacted from the answer" % (len(matches), name),
                    span=str(matches[0])[:60],
                )
            )
            if self.settings.redact_sensitive:
                out = pattern.sub("[REDACTED:%s]" % label, out)
        return out, findings
