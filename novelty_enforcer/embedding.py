"""Deterministic feature-hashing embedder — the pluggable default.

No model downloads, no network, no randomness: lowercase word unigrams
and bigrams are hashed (SHA-256) into a fixed number of buckets and the
count vector is L2-normalized. Identical text always embeds identically,
on every machine, forever.

This is a STAND-IN for a semantic embedder. It captures lexical overlap,
not deep semantics — for production use, pass your own ``embedder`` to
:class:`~novelty_enforcer.core.NoveltyEnforcer` (any callable
``(text, dim) -> vector``).
"""
from __future__ import annotations

import hashlib
import re

import numpy as np


def hash_embed(text: str, dim: int = 64) -> np.ndarray:
    """Embed ``text`` into ``dim`` buckets deterministically."""
    if dim < 1:
        raise ValueError("dim must be >= 1")
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    v = np.zeros(dim, dtype=np.float64)
    for feat in features:
        h = int.from_bytes(hashlib.sha256(feat.encode("utf-8")).digest()[:8],
                           "big")
        v[h % dim] += 1.0
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v = v / norm
    return v.astype(np.float32)