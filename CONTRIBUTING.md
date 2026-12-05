# Contributing

## Ground rules

1. **The constraint pair is the contract.** Novelty alone never admits;
   coherence alone never admits. Changes that collapse the pair into a
   single objective will not be accepted.
2. **Deletion is final.** The gate never repairs a candidate into
   passing.
3. **Every behavior change ships a gate** in `tests/`; run
   `python -m pytest tests -q` before opening a PR.
4. **Determinism.** The default embedder must stay deterministic and
   offline. No network calls, no unseeded randomness.
5. **Thresholds are measured claims.** If you change the embedder or
   corpus, re-calibrate `delta_min` against measured corpus distances
   and document the measurement.

## Development setup

```bash
pip install -e ".[dev]"
python -m pytest tests -q
python examples/filter_candidates.py