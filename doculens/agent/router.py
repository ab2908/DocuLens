"""Query router: decide where the answer is likely to live.

This is the component the proposal names as the project's main uncertainty, and
the one a wrong decision is most expensive in - route a table question to text
retrieval and no amount of model quality recovers the answer.

Three modes:

  heuristic  scored lexical evidence. Each modality accumulates a score from
             signal words, question shapes and explicit references ("Figure 4",
             "Table 2"). Deterministic, free, and auditable - the decision comes
             with the signals that produced it, which matters when the routing
             is the thing under evaluation.
  llm        ask the model to classify, via a strict tool schema. Better on
             paraphrases the lexicon does not cover ("what happened to accuracy
             later in training").
  hybrid     the heuristic decides; the model is consulted only when the
             heuristic's margin is small. This keeps the cost of routing near
             zero for the clear cases and spends a call only on the ambiguous
             ones.

A question that needs more than one modality routes to MULTI_TOOL rather than
picking a winner - "how does the revenue in Table 1 compare with Figure 1" is
not a table question or a figure question.
"""

from __future__ import annotations

import re

from ..config import SETTINGS
from ..schema import Route, RouteDecision
from ..text import tokens as _stem_tokens

FIGURE_SIGNALS: list[tuple[str, float]] = [
    (r"\bfigure\b|\bfig\.?\s*\d", 0.85),
    (r"\bchart\b|\bgraph\b|\bplot\b|\bcurve\b", 0.7),
    (r"\bdiagram\b|\bschematic\b|\billustration\b|\bimage\b|\bphoto", 0.65),
    (r"\bshown in\b|\baccording to (?:the )?(?:figure|chart|graph|plot)\b|\bdepicted\b", 0.6),
    (r"\btrend\b|\bpeaks?\b|\bpeaked\b|\bslope\b|\bincreas\w+ after\b|\bdecreas\w+ after\b", 0.5),
    (r"\bx[- ]axis\b|\by[- ]axis\b|\blegend\b|\baxis\b", 0.55),
    (r"\bover time\b|\bacross epochs\b|\bby mode\b|\bby region\b|\bby quarter\b", 0.3),
    (r"\bvisual\w*\b", 0.4),
]

TABLE_SIGNALS: list[tuple[str, float]] = [
    (r"\btable\b|\btbl\.?\s*\d", 0.85),
    (r"\brow\b|\bcolumn\b|\bcell\b|\bheader\b", 0.6),
    (r"\bhow (?:much|many)\b", 0.45),
    (r"\blowest\b|\bhighest\b|\bsmallest\b|\blargest\b|\bmaximum\b|\bminimum\b|\bmost\b|\bleast\b", 0.55),
    (r"\baverage\b|\bmean\b|\btotal\b|\bsum\b|\bcombined\b", 0.5),
    (r"\bcompare\b|\bcomparison\b|\bversus\b|\bvs\.?\b|\bdifference\b", 0.45),
    (r"\bspecification\b|\bspec\b|\brating\b|\bvalue of\b|\bfigures? for\b", 0.4),
    (r"\bper cent\b|\bpercent\b|\b%\b|\$|\bmargin\b|\brevenue\b|\blatency\b|\baccuracy\b", 0.22),
    (r"\bwhich\b\s+\w+\s+(?:has|have|had|is|are|shows?)\b", 0.35),
]

TEXT_SIGNALS: list[tuple[str, float]] = [
    (r"\bwhy\b|\bexplain\b|\breason\b|\bbecause\b|\bcause\b", 0.5),
    (r"\bwhat is\b|\bwhat are\b|\bdefine\b|\bdefinition\b|\bmeaning\b", 0.35),
    (r"\bsummar\w+\b|\boverview\b|\bdescribe\b|\bdiscuss\w*\b", 0.45),
    (r"\bprocedure\b|\bsteps?\b|\bhow (?:do|to|should)\b|\binstall\w*\b", 0.5),
    (r"\bwarning\b|\bsafety\b|\bcaution\b|\bmust not\b|\brecommend\w*\b", 0.45),
    (r"\bconclusion\b|\blimitation\w*\b|\bmethod\w*\b|\bsetup\b|\boutlook\b|\bpolicy\b", 0.4),
    (r"\baccording to the (?:text|document|report|paper|manual|section)\b", 0.5),
]

EXPLICIT_FIGURE = re.compile(r"\b(?:figure|fig\.?)\s*(\d+)", re.I)
EXPLICIT_TABLE = re.compile(r"\btable\s*(\d+)", re.I)
EXPLANATORY = re.compile(r"\b(why|explain|reason|cause|because|how come)\b", re.I)

# Below this margin between the best and second-best modality the question is
# treated as genuinely mixed rather than narrowly won.
MULTI_MARGIN = 0.18
# A winning score below this is noise, not a signal; query all modalities.
WEAK_SIGNAL = 0.3
# In hybrid mode, a margin under this is escalated to the model.
ESCALATE_MARGIN = 0.25


AFFINITY_STOP = {
    "the", "a", "an", "of", "in", "is", "are", "what", "which", "how", "does", "do", "and", "or",
    "for", "to", "on", "at", "by", "with", "that", "this", "it", "from", "be", "was", "were",
    "why", "when", "who", "much", "many", "according", "did", "has", "have", "had",
}
# (per-bucket weights live on QueryRouter)


def _score(query: str, signals: list[tuple[str, float]]) -> tuple[float, list[str]]:
    total = 0.0
    matched: list[str] = []
    for pattern, weight in signals:
        m = re.search(pattern, query, re.I)
        if m:
            total += weight
            matched.append(m.group(0).strip().lower())
    return total, matched


def _q_tokens(text: str) -> set[str]:
    return _stem_tokens(text, AFFINITY_STOP, min_len=3)


class QueryRouter:
    def __init__(self, llm=None, settings=SETTINGS, corpus=None) -> None:
        self.llm = llm
        self.settings = settings
        self.corpus = corpus
        self._affinity_cache: dict[str, set[str]] | None = None

    # ------------------------------------------------------------- affinity
    def _modality_vocab(self) -> dict[str, set[str]]:
        """Terms that actually occur in the corpus' tables and figures.

        A lexicon of signal words only knows how questions are usually phrased.
        It cannot know that "burst" is a category on a bar chart in this
        particular corpus and appears nowhere in any table. That is what this
        adds: a cheap check of where the question's distinctive terms live.

        Structural terms - a column header, a row label, an axis category, a
        legend entry - are kept apart from caption prose, because they are worth
        much more. A question that names a row of a table or a category on a
        chart has effectively told us which object holds the answer, whereas a
        word that merely appears in a caption is weak evidence.
        """
        if self._affinity_cache is not None:
            return self._affinity_cache
        vocab: dict[str, set[str]] = {
            "table_struct": set(), "table_prose": set(),
            "figure_struct": set(), "figure_prose": set(),
        }
        if self.corpus is not None:
            for t in self.corpus.tables.values():
                vocab["table_struct"] |= _q_tokens(
                    " ".join(t.header) + " " + " ".join(r[0] for r in t.rows if r)
                )
                vocab["table_prose"] |= _q_tokens(t.caption)
            for f in self.corpus.figures.values():
                el = f.elements or {}
                vocab["figure_struct"] |= _q_tokens(
                    " ".join(el.get("x_ticks", []) + el.get("above", []) + el.get("axis_labels", []))
                )
                vocab["figure_prose"] |= _q_tokens(f.caption + " " + " ".join(f.inner_text))
        self._affinity_cache = vocab
        return vocab

    STRUCT_WEIGHT = 0.6
    PROSE_WEIGHT = 0.18
    AFFINITY_CAP = 0.9

    def _affinity(self, query: str) -> dict[str, float]:
        q = _q_tokens(query)
        if not q or self.corpus is None:
            return {"table": 0.0, "figure": 0.0}
        v = self._modality_vocab()
        table_all = v["table_struct"] | v["table_prose"]
        figure_all = v["figure_struct"] | v["figure_prose"]

        def side(struct: set[str], prose: set[str], other: set[str]) -> float:
            # Terms present in both modalities say nothing about where to look.
            s = len((q & struct) - other)
            p = len((q & prose) - other - struct)
            return min(self.AFFINITY_CAP, s * self.STRUCT_WEIGHT + p * self.PROSE_WEIGHT)

        return {
            "table": round(side(v["table_struct"], v["table_prose"], figure_all), 3),
            "figure": round(side(v["figure_struct"], v["figure_prose"], table_all), 3),
        }

    # ------------------------------------------------------------------ public
    def route(self, query: str) -> RouteDecision:
        mode = self.settings.router_mode
        decision = self.route_heuristic(query)
        if mode == "heuristic":
            return decision
        margin = self._margin(decision.scores)
        if mode == "llm" or (mode == "hybrid" and margin < ESCALATE_MARGIN):
            llm_decision = self.route_llm(query, decision)
            if llm_decision is not None:
                return llm_decision
        return decision

    # --------------------------------------------------------------- heuristic
    def route_heuristic(self, query: str) -> RouteDecision:
        fig, fig_hits = _score(query, FIGURE_SIGNALS)
        tab, tab_hits = _score(query, TABLE_SIGNALS)
        txt, txt_hits = _score(query, TEXT_SIGNALS)

        affinity = self._affinity(query)
        # Corpus affinity says where an entity is tabulated or plotted. It does
        # not say where an explanation of that entity lives, and an explanation
        # is almost always prose - so a causal question damps the signal rather
        # than letting "margin appears in a table header" outvote "why".
        if EXPLANATORY.search(query):
            affinity = {k: round(v * 0.4, 3) for k, v in affinity.items()}
        if affinity["table"]:
            tab += affinity["table"]
            tab_hits.append("corpus affinity +%.2f" % affinity["table"])
        if affinity["figure"]:
            fig += affinity["figure"]
            fig_hits.append("corpus affinity +%.2f" % affinity["figure"])

        explicit = {
            "figures": EXPLICIT_FIGURE.findall(query),
            "tables": EXPLICIT_TABLE.findall(query),
        }
        # An explicit cross-modal reference is the one case where the question
        # itself states that two sources are needed.
        both_explicit = bool(explicit["figures"]) and bool(explicit["tables"])

        scores = {"text": round(txt, 3), "table": round(tab, 3), "figure": round(fig, 3)}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best, best_score = ranked[0]
        second, second_score = ranked[1]
        margin = best_score - second_score

        if both_explicit:
            route = Route.MULTI_TOOL
            why = "the question refers to a table and a figure explicitly"
        elif best_score == 0.0:
            route = Route.TEXT_RAG
            why = "no modality signal at all, defaulting to text retrieval"
        elif best_score < WEAK_SIGNAL:
            # A winning score this low is a hint, not a decision. Committing to
            # one specialist on it narrows retrieval to a modality chosen by
            # noise, and a wrong narrowing loses the answer outright; querying
            # everything costs one extra tool call. The asymmetry favours
            # widening, so a weak signal routes to all modalities.
            route = Route.MULTI_TOOL
            why = "best signal (%s %.2f) is below the %.2f confidence floor, querying all modalities" % (
                best, best_score, WEAK_SIGNAL,
            )
        elif margin < MULTI_MARGIN and second_score > 0.3:
            route = Route.MULTI_TOOL
            why = "%s (%.2f) and %s (%.2f) score within %.2f, so both are needed" % (
                best, best_score, second, second_score, MULTI_MARGIN
            )
        else:
            route = {
                "text": Route.TEXT_RAG,
                "table": Route.TABLE_AGENT,
                "figure": Route.VISION_AGENT,
            }[best]
            why = "%s leads by %.2f on signals: %s" % (
                best,
                margin,
                ", ".join({"text": txt_hits, "table": tab_hits, "figure": fig_hits}[best][:4])
                or "none",
            )

        return RouteDecision(
            route=route,
            scores=scores,
            rationale=why,
            decided_by="heuristic",
            explicit_refs={k: v for k, v in explicit.items() if v},
        )

    # --------------------------------------------------------------------- llm
    def route_llm(self, query: str, fallback: RouteDecision) -> RouteDecision | None:
        """Ask the model to classify the question. Returns None if unavailable."""
        if self.llm is None or not getattr(self.llm, "available", False):
            return None
        try:
            choice = self.llm.classify_route(query)
        except Exception:
            return None
        if not choice:
            return None
        try:
            route = Route(choice.get("route", ""))
        except ValueError:
            return None
        return RouteDecision(
            route=route,
            scores=fallback.scores,
            rationale=choice.get("reason", "model classification")[:220],
            decided_by="llm:%s" % getattr(self.llm, "name", "model"),
            explicit_refs=fallback.explicit_refs,
        )

    # ------------------------------------------------------------------ helper
    @staticmethod
    def _margin(scores: dict[str, float]) -> float:
        ordered = sorted(scores.values(), reverse=True)
        return (ordered[0] - ordered[1]) if len(ordered) > 1 else ordered[0]
