# CLAUDE.md

## Project overview

Covxplore is a Python 3.10+ statement/branch coverage-driven C/C++ test-generation experiment. A LangGraph workflow generates typed candidate batches, executes them through AkaUT, and feeds coverage gaps and execution feedback into the next batch.

Generation requires AkaUT's Java API process, defaulting to `http://localhost:8080`.

## Common commands

```bash
uv sync
uv run pytest
uv build

# One function and one reasoning treatment
uv run covxplore-gen --path "<absolute-function-node-path>" --variant none --out results

# All three reasoning treatments (none, cot, path_guided) for one function
uv run covxplore-ablate --path "<absolute-function-node-path>" --repeat 3 --out results

# Many functions listed one per line
uv run covxplore-pipeline --paths-file functions.txt --workers 3 --repeat 3 --out results
```

For complete system architecture and data flows, see [ARCHITECTURE.md](ARCHITECTURE.md).  
For agent operational guidelines, invariants, and troubleshooting, see [AGENTS.md](AGENTS.md).

No dedicated lint, format, or type-check tool is configured.

## Runtime configuration

Settings come from environment variables or `.env` via `covxplore.config.Settings`.

- `AKAUT_BASE_URL` — AkaUT API URL, default `http://localhost:8080`.
- `LLM_PROVIDER` — `deepseek` or `local`.
- `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`.
- `LOCAL_API_KEY`, `LOCAL_BASE_URL`, `LOCAL_MODEL`.
- `MAX_BATCHES`, `REDUNDANT_STREAK_LIMIT`, `FAIL_STREAK_LIMIT`, `REQUEST_TIMEOUT_SEC`.
- `LLM_TEMPERATURE`, `LLM_TIMEOUT_SEC`, `LLM_MAX_RETRIES` (DeepSeek retries). Token cap, thinking mode and seed use provider defaults.

## Architecture notes

- `covxplore.main` owns `covxplore-gen`, `covxplore-ablate`, and `covxplore-pipeline`.
- `covxplore.generation.graph` loads context, generates a batch through the chosen `ReasoningStrategy`, executes it, and routes by `StopPolicy`.
- `covxplore.llm` builds `ChatDeepSeek` or `ChatOpenAI` for the configured endpoint.
- `covxplore.tools.execute_testcase.execute_batch` validates untrusted test bodies, executes them through AkaUT, and merges structural coverage.
- `covxplore.prompts` keeps infrastructure fixed and varies only `none`, `cot`, or `path_guided`.
- `covxplore.generator.GenerationResult` freezes experiment metadata and emits JSON; `covxplore.experiment.flat_row` emits router-training CSV rows.
- `covxplore.ablation` and `covxplore.pipeline` run repeated treatment matrices.

## Development cautions

- Keep generated-test validation in `covxplore.driver` and `covxplore.tools.execute_testcase`; LLM-generated C++ is untrusted.
- Keep all non-reasoning infrastructure identical across treatments.
- Tests must not require a live AkaUT server.
- Exclude `.venv` and generated result directories from broad searches.
