# NoveltyEnforcer — algorithmic boilerplate suppression

> A constraint **pair**, not an objective: a candidate survives only if
> it is both **novel** (semantically distant from the boilerplate
> corpus) AND **coherent** (validity above the floor). Negative
> selection deletes; it never repairs.

NoveltyEnforcer is a small, self-contained Python gate extracted from an
in-house cognitive stack. It treats boilerplate as "self" tissue and
novel coherent output as tolerated "non-self" — an immunological
negative-selection semantics. The coherence floor guards against
*autoimmunity*: the gate must never degenerate into rejecting
everything.

## The mechanism

1. **Baseline ("self").** A small deterministic boilerplate corpus is
   embedded; the normalized centroid is the baseline vector.
2. **Semantic distance.** `1 − cosine(candidate, baseline)`, clamped to
   `[0, 2]`. A zero vector has distance 0 (nothing to say = not novel).
3. **Constraint pair.** Survive iff `distance ≥ delta_min` **and**
   `validity ≥ coherence_min`. Both axes bind independently.
4. **Modulated floor.** An external expressiveness signal can raise the
   novelty floor: `delta_min = base + grammar_gain · max(0, Δ)`. A
   compounding grammar demands a compounding novelty floor. The floor
   never drops below its base; every modulation is recorded.

## The embedder

The shipped default is a **deterministic feature-hashing embedder**
(SHA-256 bucketing of lowercase word unigrams + bigrams, L2-normalized):
no model downloads, no network, no randomness — identical text embeds
identically on every machine. It captures lexical overlap, not deep
semantics.

**Plug in your own** for production semantics:

```python
gate = NoveltyEnforcer(embedder=my_embedder)  # (text, dim) -> vector
```

The default thresholds are calibrated against the shipped embedder and
corpus; **re-calibrate `delta_min` if you swap the embedder** (measure
the corpus distances first — the gate's tests show how).

Measured calibration (shipped embedder, dim=64, 2026-12-05): corpus
distances span **[0.2805, 0.4149]**; novel probe texts measure
**0.6204 / 0.6384**. The default `delta_min=0.50` sits inside that
separation band. A threshold is a measured claim, never a magic number.

## Install

```bash
pip install -e .            # requires numpy, Python >= 3.10
pip install -e ".[dev]"     # with pytest
```

## Quickstart

```python
from novelty_enforcer import Candidate, NoveltyEnforcer

gate = NoveltyEnforcer()  # delta_min=0.50 (calibrated), coherence_min=0.5, dim=64

candidates = [
    Candidate(vector=gate.embed("as an ai language model i cannot provide that information"),
              validity=0.9),                                  # boilerplate -> deleted
    Candidate(vector=gate.embed("the eigenvalues of the transition matrix cluster near unity"),
              validity=0.9),                                  # novel + coherent -> survives
    Candidate(vector=gate.embed("a fresh idea, badly formed"),
              validity=0.2),                                  # incoherent -> deleted
]
survivors, deleted = gate.enforce(candidates)

gate.modulate_floor(10.0)   # external expressiveness signal raises the floor
```

Run the worked example:

```bash
python examples/filter_candidates.py
```

## API

| surface | role |
|---|---|
| `NoveltyEnforcer(delta_min, coherence_min, grammar_gain, embedding_dim, embedder, corpus)` | the gate |
| `.embed(text)` | embed with the configured embedder |
| `.semantic_distance(vector)` | clamped cosine distance to the baseline |
| `.modulate_floor(expressiveness_delta)` | raise (never lower) the novelty floor |
| `.enforce(candidates)` | `(survivors, deleted)` — original objects, deletion final |
| `Candidate(vector, validity, payload)` | the candidate protocol |
| `hash_embed(text, dim)` | the deterministic default embedder |

## Tests

```bash
python -m pytest tests -q
```

The gates pin: boilerplate deletion at the default floor, novel-coherent
survival, the coherence floor on novel-but-incoherent candidates, the
zero-vector and dimension-mismatch terminals, floor modulation
monotonicity + history, embedder pluggability, and object identity
through `enforce`.

## Provenance & scope

Public extraction of an in-house novelty gate; the mechanism (constraint
pair, negative selection, modulated floor) is preserved, the internal
wiring and codenames are not. This repo is fully self-contained — no
other repository or private stack is required.

## License

MIT — see [LICENSE](LICENSE).