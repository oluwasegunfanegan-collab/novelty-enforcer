"""NoveltyEnforcer — algorithmic boilerplate suppression by negative selection.

A constraint PAIR, not an objective: a candidate survives only if it is
both semantically distant from the boilerplate corpus (novelty floor)
AND coherent (validity floor). Negative selection deletes; it never
repairs. The coherence floor guards against autoimmunity — the gate
must not reject everything.

Public, self-contained extraction of an in-house novelty gate. The
default embedder is a deterministic feature-hashing stand-in (no model
downloads); plug in your own embedder for production semantics.
"""
from .core import Candidate, NoveltyEnforcer, BOILERPLATE
from .embedding import hash_embed

__version__ = "0.1.0"
__all__ = ["NoveltyEnforcer", "Candidate", "BOILERPLATE", "hash_embed"]