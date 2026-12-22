"""Parse recognised drafting text into a kind and a value, with context and with doubt.

Input is *not* a string but one probability vector per character slot (the full softmax of
:class:`~sketch2cad.annotate.recognise.CharRecogniser`, last class = "not a character").
Output is a :class:`ParsedText`.

Grammar (what ``synthetic/annotate.py`` writes; spaces are not part of the grammar, they are put
back in the canonical text)::

    length      NUM                       120    37.5
    diameter    [COUNT x] Ø NUM          Ø6     2x Ø6
    radius      R NUM                     R3
    angle       NUM °                     90°
    bend_note   (UP|DN|DOWN) NUM ° [R NUM]    UP 90°    DN 90° R2
    thickness   T = NUM                   T=1.5

``NUM`` has no leading zero ("0.8" and "5" are numbers, "05" is not) and must be above zero; COUNT is a positive integer.
The multiplier ``x`` and the lookalike ``×`` are the same symbol; ``,`` is read as ``.``.

Method (context resolution). Every slot is either a character from its top-k classes (with its
probability) or *dropped* (probability of the reject class, never below ``skip_floor``, so one stray
mark inside a word does not make it unreadable). A beam search over the slots keeps the best
``beam`` partial strings *that are still a valid prefix of the grammar*; identical strings reached
by different paths add their probabilities. At the end the complete, grammar-valid strings are the
candidate readings, ranked by probability. Because the grammar only allows ``O`` inside ``DOWN`` and
only allows digits after ``Ø``, ``R``, ``T=`` and inside numbers, "Ø6O" cannot be read with a
letter O, and the classifier's 0/O and x/× confusions are resolved by position, not by luck.

Doubt is explicit:

* ``confidence`` = probability of the best reading divided by the probability mass of all complete
  grammar-valid readings found, scaled by how much of the classifier's mass lands on the grammar
  at all (``grammar_mass ** mass_power``). Class probabilities are first softened by a temperature
  (``temperature``) because the CNN is over-confident; the temperature and the thresholds below were
  tuned on development seeds 1000-1099 only.
* ``status == "ok"`` the best reading is clear; ``"ambiguous"`` the runner-up with a *different
  meaning* (kind/value/count) has at least ``ambiguity_ratio`` of the best probability, and the top
  readings are listed in ``alternatives``; ``"unreadable"`` nothing grammar-valid has a meaningful
  probability (``grammar_mass < min_mass`` or the best reading below ``min_prob``).
  An ambiguous reading still carries the best guess in ``text``/``value`` so a caller can show it,
  but a solver must not use it as a hard constraint.
* ``context_changed`` tells whether the best reading differs from the plain argmax string.

Numbers are all synthetic-data numbers until real sketches exist (see docs/annotate_baseline.txt).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .recognise import CHARSET, REJECT_INDEX

KINDS = ("length", "diameter", "radius", "angle", "bend_note", "thickness", "unknown")
STATUSES = ("ok", "ambiguous", "unreadable")

# --------------------------------------------------------------------------- #
# Grammar
# --------------------------------------------------------------------------- #

_NUM = r"(?:0|[1-9]\d*)(?:\.\d+)?"
_NUMP = r"(?:(?:0|[1-9]\d*)(?:\.\d*)?)?"  # prefix of a number (may be empty or end in ".")
_CNT = r"[1-9]\d*"


def _prefix_of_sequence(elems: list[tuple[str, str]]) -> str:
    """Prefix regex of a concatenation; each element is (full regex, prefix regex incl. empty)."""
    alts, head = [], ""
    for full, pre in elems:
        alts.append(head + pre)
        head += full
    return "(?:" + "|".join(alts) + ")"


def _lit(c: str) -> tuple[str, str]:
    return re.escape(c), f"(?:{re.escape(c)})?"


def _word(w: str) -> tuple[str, str]:
    return re.escape(w), "(?:" + "|".join(re.escape(w[:i]) for i in range(len(w) + 1)) + ")"


_NUM_E = (_NUM, _NUMP)
_RADIUS_TAIL = [_lit("R"), _NUM_E]

_PRODUCTIONS: dict[str, list[tuple[str, str]]] = {
    "length": [_NUM_E],
    "diameter": [(rf"(?:{_CNT}x)?", rf"(?:{_CNT}x?)?"), _lit("Ø"), _NUM_E],
    "radius": [_lit("R"), _NUM_E],
    "angle": [_NUM_E, _lit("°")],
    "bend_note": [(r"(?:UP|DN|DOWN)", r"(?:U|UP|D|DN|DO|DOW|DOWN)?"), _NUM_E, _lit("°"),
                  (rf"(?:R{_NUM})?", rf"(?:R{_NUMP})?")],
    "thickness": [_word("T"), _lit("="), _NUM_E],
}
_FULL = {k: re.compile("".join(f for f, _ in v)) for k, v in _PRODUCTIONS.items()}
_PRE = {k: re.compile(_prefix_of_sequence(v)) for k, v in _PRODUCTIONS.items()}
# "D" alone could start DN or DOWN; "DO" only DOWN. Both are covered by the prefix list above.


def _symbol(ch: str) -> str:
    """Grammar symbol of a recogniser class: lookalikes collapse (x/× multiplier, ,/. decimal point)."""
    return {"\u00d7": "x", ",": "."}.get(ch, ch)


_PREFIX_CACHE: dict[str, bool] = {}


def valid_prefix(s: str) -> bool:
    ok = _PREFIX_CACHE.get(s)
    if ok is None:
        ok = any(p.fullmatch(s) for p in _PRE.values())
        if len(_PREFIX_CACHE) < 200_000:
            _PREFIX_CACHE[s] = ok
    return ok


def classify(s: str) -> str | None:
    """Production a complete string belongs to, or None."""
    for kind, rx in _FULL.items():
        if rx.fullmatch(s):
            return kind
    return None


_PARTS = re.compile(rf"^(?:(?P<count>{_CNT})x)?(?P<head>UP|DN|DOWN|T=|Ø|R)?(?P<n1>{_NUM})?(?P<deg>°)?(?:R(?P<n2>{_NUM}))?$")


def interpret(s: str, kind: str) -> tuple[float, int | None, dict]:
    """(value, count, extra) of a complete string of production ``kind``."""
    m = _PARTS.fullmatch(s)
    assert m is not None, s
    count = int(m["count"]) if m["count"] else None
    value = float(m["n1"])
    extra: dict = {}
    if kind == "bend_note":
        extra = {"direction": "up" if m["head"] == "UP" else "down", "angle": value,
                 "inner_radius": float(m["n2"]) if m["n2"] else None}
    return value, count, extra


def canonical_text(s: str, kind: str) -> str:
    """The drafting-style string with its spaces ("2x Ø6", "UP 90°", "DN 90° R2")."""
    m = _PARTS.fullmatch(s)
    if kind == "diameter" and m["count"]:
        return f"{m['count']}x Ø{m['n1']}"
    if kind == "bend_note":
        return f"{m['head']} {m['n1']}°" + (f" R{m['n2']}" if m["n2"] else "")
    return s


def normalise_text(s: str) -> str:
    """Ground-truth text in the grammar's own alphabet: no spaces, x for the multiplier."""
    return _symbol_string(s.replace(" ", ""))


def _symbol_string(s: str) -> str:
    return "".join(_symbol(c) for c in s)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass
class Reading:
    """One grammar-valid reading of the slots."""

    text: str  # canonical, with spaces
    kind: str
    value: float
    count: int | None
    extra: dict
    prob: float  # probability of this string under the (softened) slot distributions
    raw: str = ""  # grammar string without spaces

    def to_dict(self) -> dict:
        return {"text": self.text, "kind": self.kind, "value": self.value, "count": self.count,
                "extra": self.extra, "prob": self.prob}

    @classmethod
    def from_dict(cls, d: dict) -> Reading:
        return cls(d["text"], d["kind"], d["value"], d.get("count"), d.get("extra", {}), d["prob"], d.get("raw", ""))

    def meaning(self) -> tuple:
        return (self.kind, round(self.value, 6), self.count, self.extra.get("direction"), self.extra.get("inner_radius"))


@dataclass
class ParsedText:
    text: str
    kind: str
    value: float | None
    count: int | None = None
    extra: dict = field(default_factory=dict)
    confidence: float = 0.0
    status: str = "unreadable"
    alternatives: list[Reading] = field(default_factory=list)
    argmax_text: str = ""  # plain argmax of the slots (reject slots dropped), spaces removed
    context_changed: bool = False
    grammar_mass: float = 0.0
    best_prob: float = 0.0

    def to_dict(self) -> dict:
        return {"text": self.text, "kind": self.kind, "value": self.value, "count": self.count, "extra": self.extra,
                "confidence": self.confidence, "status": self.status,
                "alternatives": [a.to_dict() for a in self.alternatives], "argmax_text": self.argmax_text,
                "context_changed": self.context_changed, "grammar_mass": self.grammar_mass,
                "best_prob": self.best_prob}

    @classmethod
    def from_dict(cls, d: dict) -> ParsedText:
        return cls(d["text"], d["kind"], d.get("value"), d.get("count"), d.get("extra", {}), d.get("confidence", 0.0),
                   d.get("status", "unreadable"), [Reading.from_dict(a) for a in d.get("alternatives", [])],
                   d.get("argmax_text", ""), d.get("context_changed", False), d.get("grammar_mass", 0.0),
                   d.get("best_prob", 0.0))


@dataclass
class ParseParams:
    top_k: int = 5
    beam: int = 48
    temperature: float = 1.0
    skip_floor: float = 0.01
    ambiguity_ratio: float = 0.2
    min_mass: float = 0.05
    min_prob: float = 0.02
    mass_power: float = 0.5
    n_alternatives: int = 3


DEFAULT = ParseParams()


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #


def argmax_string(probs: np.ndarray) -> str:
    """Plain argmax reading: reject slots dropped, lookalikes collapsed, spaces absent."""
    out = []
    for row in np.asarray(probs):
        i = int(np.argmax(row))
        if i != REJECT_INDEX:
            out.append(_symbol(CHARSET[i]))
    return "".join(out)


def _soften(probs: np.ndarray, temperature: float) -> np.ndarray:
    p = np.clip(np.asarray(probs, np.float64), 1e-9, 1.0)
    if abs(temperature - 1.0) > 1e-9:
        p = p ** (1.0 / temperature)
    return p / p.sum(axis=1, keepdims=True)


def decode(probs: np.ndarray, params: ParseParams = DEFAULT) -> list[Reading]:
    """All complete grammar-valid readings found, best first (probabilities not normalised)."""
    p = _soften(probs, params.temperature)
    hyps: dict[str, float] = {"": 1.0}
    for row in p:
        options: dict[str, float] = {}
        for c in np.argsort(row[:REJECT_INDEX])[::-1][: params.top_k]:
            sym = _symbol(CHARSET[int(c)])
            options[sym] = options.get(sym, 0.0) + float(row[c])
        skip = max(float(row[REJECT_INDEX]), params.skip_floor)
        nxt: dict[str, float] = {}
        for s, pr in hyps.items():
            nxt[s] = nxt.get(s, 0.0) + pr * skip
            for sym, po in options.items():
                t = s + sym
                if valid_prefix(t):
                    nxt[t] = nxt.get(t, 0.0) + pr * po
        hyps = dict(sorted(nxt.items(), key=lambda kv: -kv[1])[: params.beam])
        if not hyps:
            return []
    out = []
    for s, pr in hyps.items():
        kind = classify(s)
        if kind is None:
            continue
        value, count, extra = interpret(s, kind)
        if value <= 0:  # a dimension, radius, thickness or angle of zero is not a reading
            continue
        out.append(Reading(canonical_text(s, kind), kind, value, count, extra, pr, s))
    out.sort(key=lambda r: -r.prob)
    return out


def parse_probs(probs: np.ndarray, params: ParseParams = DEFAULT) -> ParsedText:
    """Parse one text box from its slot probabilities (n_slots, N_CLASSES)."""
    probs = np.asarray(probs, np.float64)
    if probs.ndim != 2 or len(probs) == 0:
        return ParsedText("", "unknown", None, status="unreadable")
    am = argmax_string(probs)
    readings = decode(probs, params)
    mass = float(sum(r.prob for r in readings))
    if not readings or mass < params.min_mass or readings[0].prob < params.min_prob:
        return ParsedText(am, "unknown", None, 0.0, status="unreadable", argmax_text=am, grammar_mass=mass,
                          best_prob=readings[0].prob if readings else 0.0,
                          alternatives=readings[: params.n_alternatives])
    best = readings[0]
    # runner-up with a different meaning (two strings with the same meaning are not a doubt)
    rival = next((r for r in readings[1:] if r.meaning() != best.meaning()), None)
    conf = best.prob / mass * mass ** params.mass_power
    status = "ok"
    alts: list[Reading] = []
    if rival is not None and rival.prob >= params.ambiguity_ratio * best.prob:
        status = "ambiguous"
    if status != "ok":
        seen = {best.meaning()}
        for r in readings[1:]:
            if r.meaning() not in seen:
                seen.add(r.meaning())
                alts.append(r)
            if len(alts) >= params.n_alternatives:
                break
        conf = min(conf, 1.0 - rival.prob / (best.prob + rival.prob) if rival else conf)
    return ParsedText(best.text, best.kind, best.value, best.count, best.extra, float(min(max(conf, 0.0), 1.0)), status,
                      alts, am, best.raw != am, mass, best.prob)


def parse_string(text: str) -> ParsedText:
    """Parse an exact string (a noise-free reading), e.g. a ground-truth text. Status "ok", confidence 1."""
    raw = normalise_text(text)
    kind = classify(raw)
    if kind is None:
        return ParsedText(text, "unknown", None, status="unreadable", argmax_text=raw)
    value, count, extra = interpret(raw, kind)
    return ParsedText(canonical_text(raw, kind), kind, value, count, extra, 1.0, "ok", [], raw, False, 1.0, 1.0)
