# Freeze review

Review baseline: `HEAD` at `eadffff`.

Pre-cleanup snapshot: `C:\Users\nguye\AppData\Local\Temp\opencode\covxplore-freeze-backup-20261019-015136` (`working-tree.patch` and `untracked.zip`).

## Disposition

- **Keep — prompts and contracts:** treatment-specific batch schemas and prompts, CFG path IDs attached to server-side expected-path metadata, and strict JSON parsing with candidate-array normalization and corrective retry. Regression coverage checks exact C++ source bytes survive JSON round-trip.
- **Keep — runtime safety:** executor synchronization, bounded namespace compiler-suggestion retry, conservative coverage safeguards, and actual-coverage redundancy handling.
- **Keep — CFG trace:** CFG-derived path targets and execution trace scoring; this is not evidence of empirical prompt quality.
- **Keep — results:** preserve successful rows while recording failures in summaries, with reproducibility metadata.
- **Removed:** permissive JSON-repair dependency and the isolated `structured_driver.py` prototype and its test.
- **Disabled, not implemented:** `mi_steered` is excluded from defaults and rejects explicit invocation before an LLM call. No activation intervention or real MI treatment is claimed.
- **Local only:** `selected_50_paths.txt` and generated result artifacts; do not stage as code changes.
- **Pending provenance:** deletion of `scripts/run-covxplore.sh` is unresolved. Do not stage that deletion until provenance is established.

## Suggested commit groups (not committed)

1. Prompt/schema and strict parsing: `src/covxplore/agents/schemas.py`, `src/covxplore/prompts/`, `src/covxplore/reasoning/schemas.py`, `src/covxplore/reasoning/strategies.py`, `src/covxplore/structured_llm.py`, `pyproject.toml`, `uv.lock`, and related prompt/schema/gateway tests.
2. Runtime safety and trace: `src/covxplore/coverage/state.py`, `src/covxplore/driver/executor.py`, `src/covxplore/generation/path_guidance.py`, `src/covxplore/tools/execute_testcase.py`, `src/covxplore/generator.py`, and related safety tests.
3. Result preservation and reproducibility: `src/covxplore/pipeline.py`, `src/covxplore/main.py`, `src/covxplore/config.py`, `src/covxplore/llm.py`, `src/covxplore/ablation.py`, and pipeline/integration tests.

## Validation and limits

Full test suite: **204 passed** (`.venv\Scripts\python.exe -m pytest -q`). `git diff --check` passed. No real generation run or MI validation was performed.
