"""Generation layer: three interchangeable backends.

  AnthropicBackend  Claude, with vision for figures and a tool-schema route
                    classifier. Needs `pip install anthropic` and a credential.
  OllamaBackend     a local model served by Ollama, with vision when the model
                    has it (default gemma3:12b) and a JSON-schema route classifier.
  ExtractiveBackend deterministic, offline, no model at all.

The extractive backend deserves an explanation, because it is what makes the
rest of the system demonstrable without an API key. It does not generate text in
the usual sense: it selects the sentences from the retrieved evidence that
actually answer the question, orders them, and attaches the page citations. It
cannot hallucinate, because every clause it emits is copied from a retrieved
chunk. What it cannot do is paraphrase, resolve a question whose answer is
implied rather than stated, or write fluently - so it is a floor on answer
quality, not a substitute for an LLM.

Keeping it in the codebase is deliberate: it is the control condition in the
evaluation. Retrieval quality, routing accuracy and citation correctness can be
measured against it without a model's fluency masking a retrieval failure.

Select with DOCULENS_LLM=extractive|anthropic|ollama.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from ..config import SETTINGS
from ..schema import Evidence
from ..text import STOPWORDS, tokens as _stem_tokens
from .prompts import ROUTE_SYSTEM, SYSTEM, build_user_message

SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\[0-9])")
EXPLANATORY = re.compile(r"\b(why|explain|reason|cause|because|how come)\b", re.I)
CAUSAL = re.compile(
    r"\b(because|since|due to|owing to|as a result|therefore|so that|which is why|"
    r"caused by|attributable to|explains?)\b|,\s+(?:as|so)\s",
    re.I,
)


def _tokens(text: str) -> set[str]:
    return _stem_tokens(text, STOPWORDS)


class BaseBackend:
    name = "base"
    available = False
    supports_vision = False

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        raise NotImplementedError

    def classify_route(self, question: str) -> dict | None:
        return None

    def describe_image(self, image_path: str, question: str, context: str) -> str | None:
        return None


# --------------------------------------------------------------------------- #
# Offline, deterministic
# --------------------------------------------------------------------------- #
class ExtractiveBackend(BaseBackend):
    name = "extractive"
    available = True
    supports_vision = False

    def __init__(self, settings=SETTINGS) -> None:
        self.settings = settings

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        if not evidence:
            return (
                "The documents do not contain enough evidence to answer this. "
                "Nothing in the index matched the question."
            )
        q = _tokens(question)
        # A "why" question wants the explanation in the prose, not the shape of
        # the curve. A "what/which/how much" question wants the value. So the
        # derived readings lead for value questions and follow for causal ones.
        explanatory = bool(EXPLANATORY.search(question))

        # A derived reading from the table or vision agent is the answer to the
        # question those agents were asked, so it leads when present.
        leads: list[tuple[str, Evidence]] = []
        for e in evidence:
            derived = e.detail.get("derived")
            if derived:
                leads.append((self._as_sentence(derived), e))
            for obs in e.detail.get("observations", []) or []:
                leads.append((self._as_sentence(obs), e))

        scored: list[tuple[float, int, str, Evidence]] = []
        for e in evidence:
            for sentence in SENT_SPLIT.split(e.content):
                sentence = " ".join(sentence.split())
                if not self._is_prose(sentence):
                    continue
                st = _tokens(sentence)
                if not st or not q:
                    continue
                covered = len(q & st)
                if covered == 0:
                    # A sentence with nothing in common with the question is
                    # padding. It is real retrieved text, correctly cited, and
                    # still has no business in the answer.
                    continue
                overlap = covered / len(q)
                # a sentence packed with unrelated content is a worse answer than
                # a focused one with the same overlap
                density = covered / (len(st) ** 0.5)
                score = overlap * 0.72 + density * 0.28
                # For a causal question, a sentence that states a cause beats a
                # heading or caption fragment that merely repeats the question's
                # nouns. Short fragments otherwise win on density alone, which is
                # how "Revenue by Segment Table 1:" outranks the sentence that
                # actually explains the change.
                if explanatory and CAUSAL.search(sentence):
                    score += 0.15
                scored.append((score, covered, sentence, e))
        scored.sort(key=lambda s: -s[0])

        # Out-of-scope guard. A single incidental term in common is not an answer:
        # "melting point of tungsten" shares "point" with "floating point
        # operations", and without this check that similarity is enough to
        # produce a confident-looking non-answer.
        best_cover = scored[0][1] if scored else 0
        weak_cover = best_cover < 2 and (not q or best_cover / max(1, len(q)) < 0.5)
        if not leads and (not scored or scored[0][0] < self.settings.min_relevance or weak_cover):
            return (
                "The documents do not contain enough evidence to answer this. "
                "The closest retrieved material is %s, which does not address the question."
                % (evidence[0].citation())
            )

        parts: list[str] = []
        used_cites: set[str] = set()

        def add_leads(limit: int) -> None:
            # At most one lead per evidence item. A chart with two series produces
            # several observations, and taking them all would crowd out the table
            # read on a question that needs both - which is exactly the kind of
            # question the multi-tool route exists for.
            seen_sources: set[str] = set()
            added = 0
            for sentence, e in leads:
                if added >= limit:
                    break
                key = e.chunk_id or e.citation()
                if not sentence or key in seen_sources:
                    continue
                if any(sentence[:50] in p for p in parts):
                    continue
                seen_sources.add(key)
                parts.append("%s %s" % (sentence, e.citation()))
                used_cites.add(e.citation())
                added += 1

        def add_prose(limit: int) -> None:
            for _score, _covered, sentence, e in scored:
                if len(parts) >= limit:
                    break
                if any(sentence[:60] in p for p in parts):
                    continue
                cite = e.citation()
                parts.append(
                    sentence if cite in used_cites and parts else "%s %s" % (sentence, cite)
                )
                used_cites.add(cite)

        if explanatory:
            # An explanation is prose by definition, so prose gets every slot
            # first. A derived table or figure reading is a value, and a value
            # does not answer "why" - it only earns a place if prose ran short.
            add_prose(3)
            if len(parts) < 3:
                add_leads(1)
        else:
            add_leads(2)
            # A derived lookup already is the answer; one supporting sentence is
            # context, three is padding.
            add_prose(3 if not parts else len(parts) + 1)

        return " ".join(parts)

    @staticmethod
    def _is_prose(sentence: str) -> bool:
        """Reject the parts of an evidence block that are not sentences.

        A table's rendered rows and an evidence block's own header lines are
        retrieved content, but quoting them back is not an answer.
        """
        if len(sentence) < 25:
            return False
        if sentence.startswith("---") or sentence.startswith("Caption:"):
            return False
        if " | " in sentence or "---" in sentence:
            return False
        if sentence.startswith(("Figure on page", "Table on page", "Axes:", "Data read from")):
            return False
        # Text the input guardrail neutralised stays in the evidence bundle so it
        # is visible in the trace, but it must never be quoted as an answer.
        if "neutralised by input guardrail" in sentence:
            return False
        return True

    @staticmethod
    def _as_sentence(text: str) -> str:
        text = " ".join(text.split()).rstrip(";")
        if not text:
            return ""
        text = text[0].upper() + text[1:]
        return text if text.endswith(".") else text + "."


# --------------------------------------------------------------------------- #
# Claude
# --------------------------------------------------------------------------- #
class AnthropicBackend(BaseBackend):
    name = "anthropic"
    supports_vision = True

    def __init__(self, settings=SETTINGS) -> None:
        self.settings = settings
        self.model = settings.anthropic_model
        self._client = None
        self.available = False
        try:
            import anthropic
        except ImportError:
            self.reason = "the `anthropic` package is not installed (pip install anthropic)"
            return
        try:
            # The SDK resolves an API key, an auth token or an `ant auth login`
            # profile on its own, so a missing ANTHROPIC_API_KEY is not by itself
            # a reason to give up here.
            self._client = anthropic.Anthropic()
            self._sdk = anthropic
            self.available = True
            self.reason = ""
        except Exception as exc:
            self.reason = "no usable Anthropic credential: %s" % exc

    # ------------------------------------------------------------------ shared
    def _create(self, **kwargs):
        # Opus 5 runs adaptive thinking by default and rejects budget_tokens.
        # Server-side fallbacks keep a safety refusal from becoming an outage.
        params = {
            "model": self.model,
            "max_tokens": self.settings.anthropic_max_tokens,
            "thinking": {"type": "adaptive"},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        params.update(kwargs)
        return self._client.beta.messages.create(**params)

    @staticmethod
    def _text_of(response) -> str:
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()

    # -------------------------------------------------------------- generation
    def generate(self, question: str, evidence: list[Evidence]) -> str:
        response = self._create(
            system=SYSTEM,
            messages=[{"role": "user", "content": build_user_message(question, evidence)}],
        )
        if getattr(response, "stop_reason", "") == "refusal":
            detail = getattr(response, "stop_details", None)
            return (
                "The request was declined by the model's safety system (%s). "
                "No answer was generated."
                % (getattr(detail, "category", "unspecified") if detail else "unspecified")
            )
        return self._text_of(response)

    # ------------------------------------------------------------------ router
    def classify_route(self, question: str) -> dict | None:
        tool = {
            "name": "select_route",
            "description": "Record which retrieval route should answer this question.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "route": {
                        "type": "string",
                        "enum": ["text_rag", "table_agent", "vision_agent", "multi_tool"],
                    },
                    "reason": {"type": "string", "description": "One sentence."},
                },
                "required": ["route", "reason"],
                "additionalProperties": False,
            },
            "strict": True,
        }
        response = self._create(
            system=ROUTE_SYSTEM,
            max_tokens=1024,
            tools=[tool],
            messages=[
                {
                    "role": "user",
                    "content": "Classify this question and record it with select_route: %s"
                    % question,
                }
            ],
        )
        for block in response.content:
            if getattr(block, "type", "") == "tool_use" and block.name == "select_route":
                # tool inputs are parsed, never string-matched
                return dict(block.input)
        return None

    # ------------------------------------------------------------------ vision
    def describe_image(self, image_path: str, question: str, context: str) -> str | None:
        path = Path(image_path)
        if not path.exists():
            return None
        media = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(
            path.suffix.lower().lstrip("."), "image/png"
        )
        data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
        response = self._create(
            max_tokens=1500,
            system=(
                "You read figures from technical documents. Describe only what the "
                "figure shows. Use the extracted labels for exact values rather "
                "than estimating them from the drawing. If the figure does not "
                "answer the question, say so."
            ),
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media, "data": data},
                        },
                        {"type": "text", "text": "%s\n\nQuestion: %s" % (context, question)},
                    ],
                }
            ],
        )
        return self._text_of(response) or None


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
class OllamaBackend(BaseBackend):
    """A local model served by Ollama (https://ollama.com).

    Uses the model's vision for figures when it has any (e.g. gemma3), and asks
    for JSON-constrained output for the route classifier. Sampling is pinned
    (temperature 0, fixed seed) so a benchmark run is repeatable on one machine.
    """

    name = "ollama"
    supports_vision = False

    def __init__(self, settings=SETTINGS) -> None:
        self.settings = settings
        self.model = settings.ollama_model
        self.available = False
        try:
            import ollama
        except ImportError:
            self.reason = "the `ollama` package is not installed (pip install ollama)"
            return
        self._ollama = ollama
        try:
            installed = {m.model for m in ollama.list().models}
        except Exception as exc:  # server not running, wrong host, ...
            self.reason = "Ollama is not reachable (is `ollama serve` running?): %s" % str(exc)[:120]
            return
        wanted = self.model if ":" in self.model else self.model + ":latest"
        if wanted not in installed:
            self.reason = "model %s is not downloaded (run `ollama pull %s`)" % (self.model, self.model)
            return
        try:
            caps = ollama.show(self.model).capabilities or []
        except Exception:
            caps = []
        self.supports_vision = "vision" in caps
        self.available = True
        self.reason = ""

    def _options(self) -> dict:
        # Ollama's default context window is small enough to silently cut off
        # the evidence bundle, so set it explicitly.
        return {"temperature": 0.0, "seed": 7, "num_ctx": self.settings.ollama_num_ctx}

    def _chat(self, messages: list[dict], **kwargs) -> str:
        response = self._ollama.chat(
            model=self.model, messages=messages, options=self._options(), **kwargs
        )
        return (response.message.content or "").strip()

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        return self._chat(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_user_message(question, evidence)},
            ]
        )

    def classify_route(self, question: str) -> dict | None:
        schema = {
            "type": "object",
            "properties": {
                "route": {"type": "string", "enum": ["text_rag", "table_agent", "vision_agent", "multi_tool"]},
                "reason": {"type": "string"},
            },
            "required": ["route", "reason"],
        }
        text = self._chat(
            [
                {"role": "system", "content": ROUTE_SYSTEM},
                {"role": "user", "content": "Classify this question: %s" % question},
            ],
            format=schema,
        )
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def describe_image(self, image_path: str, question: str, context: str) -> str | None:
        if not self.supports_vision or not Path(image_path).exists():
            return None
        text = self._chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You read figures from technical documents. Describe only what the "
                        "figure shows. Use the extracted labels for exact values rather "
                        "than estimating them from the drawing. If the figure does not "
                        "answer the question, say so. Two or three sentences."
                    ),
                },
                {
                    "role": "user",
                    "content": "%s\n\nQuestion: %s" % (context, question),
                    "images": [str(image_path)],
                },
            ]
        )
        return text or None


# --------------------------------------------------------------------------- #
def build_backend(settings=SETTINGS) -> BaseBackend:
    """Return the configured backend, falling back to extractive with a reason.

    The fallback is reported rather than silent: a run that quietly stopped using
    the model would make every downstream number misleading.
    """
    # settings.llm_backend already reflects DOCULENS_LLM (see config.py); reading
    # it from settings lets a caller such as the web app choose per instance.
    requested = settings.llm_backend.lower()
    if requested == "anthropic":
        backend = AnthropicBackend(settings)
        if backend.available:
            return backend
        fallback = ExtractiveBackend(settings)
        fallback.fallback_from = ("anthropic", backend.reason)
        return fallback
    if requested == "ollama":
        backend = OllamaBackend(settings)
        if backend.available:
            return backend
        fallback = ExtractiveBackend(settings)
        fallback.fallback_from = ("ollama", backend.reason)
        return fallback
    return ExtractiveBackend(settings)
