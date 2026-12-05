"""Hermetic gates for the NoveltyEnforcer."""
from __future__ import annotations

import numpy as np
import pytest

from novelty_enforcer import BOILERPLATE, Candidate, NoveltyEnforcer, hash_embed


NOVEL_TEXT = "the eigenvalues of the transition matrix cluster near unity"


def test_hash_embed_deterministic_and_normalized():
    a = hash_embed("hello world", 64)
    b = hash_embed("hello world", 64)
    assert np.array_equal(a, b)
    assert a.shape == (64,)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5


def test_hash_embed_empty_text_is_zero_vector():
    v = hash_embed("", 64)
    assert float(np.linalg.norm(v)) == 0.0


def test_boilerplate_is_deleted_at_default_floor():
    gate = NoveltyEnforcer()
    for text in BOILERPLATE:
        c = Candidate(vector=gate.embed(text), validity=0.9)
        survivors, deleted = gate.enforce([c])
        assert not survivors, f"boilerplate survived: {text!r}"
        assert deleted == [c]


def test_novel_coherent_candidate_survives():
    gate = NoveltyEnforcer()
    c = Candidate(vector=gate.embed(NOVEL_TEXT), validity=0.9)
    survivors, deleted = gate.enforce([c])
    assert survivors == [c]
    assert not deleted


def test_incoherent_novel_candidate_is_deleted():
    gate = NoveltyEnforcer()
    c = Candidate(vector=gate.embed(NOVEL_TEXT), validity=0.2)
    survivors, deleted = gate.enforce([c])
    assert not survivors
    assert deleted == [c]


def test_constraint_pair_both_axes_bind():
    gate = NoveltyEnforcer()
    boiler = Candidate(vector=gate.embed(BOILERPLATE[0]), validity=0.9)
    incoherent = Candidate(vector=gate.embed(NOVEL_TEXT), validity=0.1)
    good = Candidate(vector=gate.embed(NOVEL_TEXT), validity=0.8)
    survivors, deleted = gate.enforce([boiler, incoherent, good])
    assert len(survivors) == 1 and survivors[0] is good
    assert len(deleted) == 2


def test_zero_vector_distance_zero_and_deleted():
    gate = NoveltyEnforcer()
    assert gate.semantic_distance(np.zeros(64)) == 0.0
    c = Candidate(vector=np.zeros(64), validity=0.9)
    survivors, _ = gate.enforce([c])
    assert not survivors


def test_dim_mismatch_raises():
    gate = NoveltyEnforcer()
    with pytest.raises(ValueError):
        gate.semantic_distance(np.zeros(32))


def test_modulate_floor_raises_and_records():
    gate = NoveltyEnforcer(delta_min=0.15, grammar_gain=0.02)
    assert gate.modulate_floor(10.0) == pytest.approx(0.35)
    assert gate.modulation_history[-1]["delta_min"] == pytest.approx(0.35)


def test_default_floor_is_calibrated_inside_the_measured_band():
    """The default threshold is a MEASURED claim: every corpus item
    below it, novel probes above it (shipped embedder, dim=64)."""
    gate = NoveltyEnforcer()
    corpus_max = max(gate.semantic_distance(gate.embed(t)) for t in BOILERPLATE)
    novel_min = min(gate.semantic_distance(gate.embed(t)) for t in (
        NOVEL_TEXT,
        "a sparse certificate chain verifies the bound in linear time"))
    assert corpus_max < gate.delta_min < novel_min


def test_modulate_floor_never_drops_below_base():
    gate = NoveltyEnforcer(delta_min=0.15, grammar_gain=0.02)
    assert gate.modulate_floor(-50.0) == pytest.approx(0.15)


def test_pluggable_embedder():
    calls = []

    def custom(text, dim):
        calls.append(text)
        return hash_embed(text, dim)

    gate = NoveltyEnforcer(embedder=custom)
    assert len(calls) == len(BOILERPLATE)
    c = Candidate(vector=gate.embed(NOVEL_TEXT), validity=0.9)
    survivors, _ = gate.enforce([c])
    assert survivors == [c]


def test_enforce_returns_original_objects():
    gate = NoveltyEnforcer()
    c = Candidate(vector=gate.embed(NOVEL_TEXT), validity=0.9, payload="x")
    survivors, _ = gate.enforce([c])
    assert survivors[0] is c