"""Example: filter a batch of candidate outputs through the gate.

Run from the repo root:  python examples/filter_candidates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from novelty_enforcer import Candidate, NoveltyEnforcer, BOILERPLATE


def main() -> None:
    gate = NoveltyEnforcer()

    texts = [
        BOILERPLATE[0],                                   # boilerplate
        "the eigenvalues of the transition matrix cluster near unity",
        "it is important to consider all factors before making a decision",
        "a sparse certificate chain verifies the bound in linear time",
    ]
    candidates = [
        Candidate(vector=gate.embed(t), validity=0.9, payload=t)
        for t in texts
    ]
    # one novel-but-incoherent candidate: deleted by the coherence floor
    candidates.append(Candidate(vector=gate.embed(texts[1]), validity=0.2,
                                payload="incoherent draft"))

    survivors, deleted = gate.enforce(candidates)
    print(f"survivors: {len(survivors)} · deleted: {len(deleted)}")
    for c in survivors:
        d = gate.semantic_distance(c.vector)
        print(f"  KEEP  dist={d:.3f} validity={c.validity:.2f} :: {c.payload}")
    for c in deleted:
        d = gate.semantic_distance(c.vector)
        print(f"  DROP  dist={d:.3f} validity={c.validity:.2f} :: {c.payload}")

    # an external expressiveness signal raises the floor
    new_floor = gate.modulate_floor(10.0)
    print(f"modulated novelty floor: {new_floor:.3f}")


if __name__ == "__main__":
    main()