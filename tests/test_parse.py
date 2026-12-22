"""Parsing recognised text: grammar, context resolution, ambiguity, calibration of the status words."""

import numpy as np
import pytest

from sketch2cad.annotate.parse import ParsedText, classify, normalise_text, parse_probs, parse_string, valid_prefix
from sketch2cad.annotate.recognise import CHARSET, N_CLASSES, REJECT_INDEX


def probs(s: str, conf: float = 0.999) -> np.ndarray:
    """Slot probabilities of a string: ``conf`` on each character, the rest spread evenly."""
    rows = []
    for ch in s:
        v = np.full(N_CLASSES, (1 - conf) / (N_CLASSES - 1))
        v[CHARSET.index(ch)] = conf
        rows.append(v)
    return np.array(rows)


def set_slot(P, slot, **chars):
    row = P[slot]
    row[:] = 1e-5
    for ch, p in chars.items():
        row[CHARSET.index({"O": "O", "zero": "0", "times": "\u00d7"}.get(ch, ch))] = p
    P[slot] = row / row.sum()


@pytest.mark.parametrize("text,kind,value,count", [
    ("120", "length", 120.0, None), ("37.5", "length", 37.5, None), ("0.8", "length", 0.8, None),
    ("\u00d86", "diameter", 6.0, None), ("2x \u00d86", "diameter", 6.0, 2), ("R3", "radius", 3.0, None),
    ("UP 90\u00b0", "bend_note", 90.0, None), ("DN 90\u00b0 R2", "bend_note", 90.0, None),
    ("T=1.5", "thickness", 1.5, None), ("45\u00b0", "angle", 45.0, None)])
def test_exact_strings(text, kind, value, count):
    p = parse_string(text)
    assert (p.kind, p.value, p.count, p.status) == (kind, value, count, "ok")
    assert p.text == text


def test_bend_note_details():
    p = parse_string("DN 90\u00b0 R2")
    assert p.extra == {"direction": "down", "angle": 90.0, "inner_radius": 2.0}
    assert parse_string("UP 45\u00b0").extra["inner_radius"] is None


@pytest.mark.parametrize("bad", ["", "05", "1.", ".5", "6O", "Ø", "UP", "T=", "12x", "R", "3..4", "OP 9"])
def test_not_in_grammar(bad):
    assert classify(normalise_text(bad)) is None


def test_prefixes():
    for ok in ("U", "UP9", "2x", "2x\u00d8", "T=", "0.", "DO", "DOW"):
        assert valid_prefix(ok), ok
    for bad in ("x", "UPU", "00", "R=", "O"):
        assert not valid_prefix(bad), bad


@pytest.mark.parametrize("text", ["120", "37.5", "\u00d86", "2x \u00d86", "R3", "UP 90\u00b0", "DN 90\u00b0 R2", "T=1.5"])
def test_clean_probabilities_read_ok(text):
    p = parse_probs(probs(text.replace(" ", "")))
    assert p.status == "ok" and p.text == text and p.confidence > 0.7
    assert not p.context_changed


def test_zero_o_resolved_by_context_in_a_number():
    P = probs("UP90\u00b0")
    set_slot(P, 3, O=0.6, zero=0.39)  # the 0 of 90 looks like an O
    p = parse_probs(P)
    assert p.argmax_text == "UP9O\u00b0"
    assert p.text == "UP 90\u00b0" and p.context_changed and p.status == "ok"


def test_o_inside_a_word_is_kept():
    P = probs("DOWN45\u00b0")
    set_slot(P, 1, O=0.5, zero=0.49)
    p = parse_probs(P)
    assert p.text == "DOWN 45\u00b0" and p.kind == "bend_note"


def test_times_sign_is_a_multiplier():
    P = probs("2\u00d7\u00d86")
    p = parse_probs(P)
    assert p.text == "2x \u00d86" and p.count == 2


def test_digit_inside_a_number_not_a_letter():
    P = probs("120")
    set_slot(P, 1, O=0.7, **{"2": 0.29})  # letter O would be argmax; grammar forbids it
    p = parse_probs(P)
    assert p.text == "120" and p.context_changed


def test_ambiguous_lists_both_readings():
    P = probs("12")
    set_slot(P, 1, **{"2": 0.5, "7": 0.49})
    p = parse_probs(P)
    assert p.status == "ambiguous"
    assert {p.text, *[a.text for a in p.alternatives]} >= {"12", "17"}
    assert p.confidence < 0.6


def test_unreadable():
    P = probs("\u00b0\u00b0=")  # no grammar-valid reading
    p = parse_probs(P)
    assert p.status == "unreadable" and p.kind == "unknown" and p.value is None and p.confidence == 0.0


def test_reject_slot_is_skipped():
    P = np.vstack([probs("12"), np.eye(N_CLASSES)[REJECT_INDEX] * 0.98 + 0.001, probs("0")])
    p = parse_probs(P / P.sum(axis=1, keepdims=True))
    assert p.text == "120" and p.status == "ok"


def test_confidence_in_unit_interval_and_roundtrip():
    P = probs("37.5")
    p = parse_probs(P)
    assert 0.0 <= p.confidence <= 1.0
    q = ParsedText.from_dict(p.to_dict())
    assert (q.text, q.kind, q.value, q.status) == (p.text, p.kind, p.value, p.status)


def test_empty_input():
    assert parse_probs(np.zeros((0, N_CLASSES))).status == "unreadable"


def test_zero_is_not_a_dimension():
    assert parse_probs(probs("0")).status == "unreadable"
    assert parse_probs(probs("0.5")).value == 0.5
