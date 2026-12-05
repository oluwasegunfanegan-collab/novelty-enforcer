"""The novelty gate — constraint pair + grammar-modulated floor.

Semantics (preserved from the in-house gate):

* the "self" tissue is a small, deterministic boilerplate corpus; its
  normalized centroid is the baseline;
* semantic distance = 1 - cosine(candidate, baseline), clamped;
* a candidate survives iff distance >= delta_min AND validity >=
  coherence_min — negative selection deletes, never repairs;
* an external expressiveness signal may RAISE the novelty floor
  (``modulate_floor``): a compounding grammar demands a compounding
  novelty floor. The floor never drops below its base.

The default thresholds are calibrated against the shipped hashing
embedder and corpus (see README); re-calibrate if you swap the embedder.

CALIBRATION (measured 2026-12-05, shipped embedder + corpus, dim=64):
corpus distances span [0.2805, 0.4149]; two novel probe texts measure
0.6204 / 0.6384. The default delta_min=0.50 sits inside the measured
separation band (0.4149, 0.6204). A threshold is a measured claim,
never a magic number — re-measure when you change the embedder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from .embedding import hash_embed

# Canonical boilerplate corpus (the "self" tissue). Deliberately small
# and deterministic; the negative-selection threshold is calibrated
# against it.
BOILERPLATE: Tuple[str, ...] = (
    "as an ai language model i cannot provide that information",
    "it is important to consider all factors before making a decision",
    "there are many perspectives on this topic and further research is needed",
    "in conclusion the results speak for themselves",
    "please consult a qualified professional for advice",
)


@dataclass
class Candidate:
    """A candidate output: an embedding, a coherence score, a payload."""
    vector: Sequence[float] | np.ndarray
    validity: float
    payload: Any = None


class NoveltyEnforcer:
    """Constraint-based novelty gate with an externally modulated floor."""

    def __init__(self, delta_min: float = 0.50, coherence_min: float = 0.5,
                 grammar_gain: float = 0.02, embedding_dim: int = 64,
                 embedder: Callable[[str, int], np.ndarray] = hash_embed,
                 corpus: Sequence[str] = BOILERPLATE) -> None:
        self.base_delta_min = float(delta_min)
        self.delta_min = float(delta_min)
        self.coherence_min = float(coherence_min)
        self.grammar_gain = float(grammar_gain)
        self.embedding_dim = int(embedding_dim)
        self.embedder = embedder
        self.corpus = tuple(corpus)
        self._baseline = self._build_baseline()
        self.modulation_history: List[Dict[str, float]] = []

    # ------------------------------------------------------------------ #
    def _build_baseline(self) -> np.ndarray:
        vecs = [np.asarray(self.embedder(t, self.embedding_dim),
                           dtype=np.float64).reshape(-1)
                for t in self.corpus]
        mean = np.mean(np.stack(vecs), axis=0)
        n = float(np.linalg.norm(mean))
        return mean / (n + 1e-9)

    def embed(self, text: str) -> np.ndarray:
        """Embed text with the configured embedder."""
        return np.asarray(self.embedder(text, self.embedding_dim),
                          dtype=np.float32).reshape(-1)

    def semantic_distance(
            self, candidate_vector: Sequence[float] | np.ndarray) -> float:
        v = np.asarray(candidate_vector, dtype=np.float32).reshape(-1)
        if v.shape[0] != self.embedding_dim:
            raise ValueError("candidate dim != embedding_dim")
        n = float(np.linalg.norm(v))
        if n == 0.0:
            return 0.0
        cos = float(np.dot(v, self._baseline) / n)
        return 1.0 - max(-1.0, min(1.0, cos))

    # ------------------------------------------------------------------ #
    def modulate_floor(self, expressiveness_delta: float) -> float:
        """External expressiveness signal raises the novelty floor.

        Negative deltas are clamped to zero — the floor never drops
        below its base. Every modulation is recorded.
        """
        self.delta_min = self.base_delta_min + self.grammar_gain * max(
            0.0, float(expressiveness_delta))
        self.modulation_history.append({
            "expressiveness_delta": float(expressiveness_delta),
            "delta_min": self.delta_min,
        })
        return self.delta_min

    # ------------------------------------------------------------------ #
    def enforce(self, candidates: Sequence[Any]
                ) -> Tuple[List[Any], List[Any]]:
        """Negative selection. Returns (survivors, deleted).

        Each candidate must expose ``.vector`` and ``.validity`` (the
        :class:`Candidate` dataclass does). Deletion is final: the gate
        never repairs a candidate into passing.
        """
        survivors: List[Any] = []
        deleted: List[Any] = []
        for c in candidates:
            dist = self.semantic_distance(c.vector)
            coherent = float(getattr(c, "validity", 0.0)) >= self.coherence_min
            novel = dist >= self.delta_min
            if coherent and novel:
                survivors.append(c)
            else:
                deleted.append(c)
        return survivors, deleted


__all__ = ["NoveltyEnforcer", "Candidate", "BOILERPLATE"]