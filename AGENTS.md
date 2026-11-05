# Agent Operational Guide: AkaUT + Covxplore

This document serves as the operational handbook for AI agents (Claude, DeepSeek, Antigravity, etc.) working on the **AkaUT** + **Covxplore** workspace (`E:\Workspace`). Read this document before making code changes or running commands.

---

## 1. Mental Model & Repository Layout

The workspace `E:\Workspace` contains two interconnected systems:
1. **`akautauto/` (Java)**: The backend desktop and REST agent server for AkaUT. Compiles, runs C/C++ harnesses, instruments coverage with GCC/Clang, and provides AST/CFG services.
   - `com.dse.api`: REST endpoints on port 8080 (`/api/search`, `/api/context`, `/api/context-v2`, `/api/node/source`, `/api/node/conditions`, `/api/testcase/execute`).
   - `com.dse.parser`: Eclipse CDT-based AST parser (`ProjectNode`, `SourcecodeFileNode`, `ClassNode`, `EnumNode`, `FunctionNode`).
   - `com.dse.testcase_execution`: Wraps `test_body` into `void test_harness() { ... }`, compiles with gcov, runs binary, extracts traces.
   - `com.dse.cfg`: Constructs Control Flow Graphs and execution path sequences.
2. **`covxplore-rw/` (Python 3.10+)**: The LLM-driven test generation and ablation experiment framework.
3. **`thucnghiem/` (C/C++ Subjects)**: Real-world benchmark libraries evaluated by AkaUT (e.g., `allhjson`, `alljson`, `allxml`, `tinyxml2`).

```
E:\Workspace/
├── akautauto/            # Java backend
│   ├── start-agent-server.ps1 # Starts AkaUT AgentServer on http://localhost:8080
│   └── target/classes    # Compiled Java classes and agent classpath
├── covxplore-rw/         # Python agent package
│   ├── .venv/            # Python virtual environment (use this Python!)
│   ├── .env              # Local runtime configuration (ignored by git)
│   ├── pyproject.toml    # Hatchling project definition & CLI entry points
│   ├── src/covxplore/    # Core package source code
│   └── tests/            # Test suite (204 tests)
└── thucnghiem/           # Subject C/C++ testbeds
```

---

## 2. Environment & CLI Quickstart

### Python Environment
Always use the virtual environment in `covxplore-rw`:
```powershell
# In PowerShell (Windows)
cd E:\Workspace\covxplore-rw
.venv\Scripts\python -m pytest tests
# OR with uv
uv run pytest
```
> [!IMPORTANT]
> Never run `pytest` directly from `E:\Workspace\` root! The root contains C/C++ build directories in `akautauto` that contain Python files named `test_*.py` which will fail collection. Always run inside `E:\Workspace\covxplore-rw`.

### Starting the AkaUT Backend Server
To run live test executions, AkaUT must be active:
```powershell
# In PowerShell
cd E:\Workspace\akautauto
.\start-agent-server.ps1 -Port 8080
```
Verify the server is up:
```powershell
curl http://localhost:8080/api/search?q=test
```

### Common Covxplore Commands
```powershell
cd E:\Workspace\covxplore-rw

# 1. Run single function test generation
.venv\Scripts\covxplore-gen --path "/path/to/file.cpp::functionName(args)" --variant none --out results

# 2. Run ablation study (matrix of none, cot, path_guided)
.venv\Scripts\covxplore-ablate --path "/path/to/file.cpp::functionName(args)" --repeat 3 --out results

# 3. Run parallel pipeline for multiple functions from file
.venv\Scripts\covxplore-pipeline --paths-file functions.txt --workers 3 --repeat 3 --out results
```

---

## 3. Strict Architectural Invariants

When modifying `covxplore`, adhere to the following rules:

1. **Only 3 Canonical Reasoning Variants**:
   - `ReasoningTechnique.NONE = "none"`
   - `ReasoningTechnique.COT = "cot"`
   - `ReasoningTechnique.PATH_GUIDED = "path_guided"`
   - **Do NOT** re-add `mi_steered` or any placeholder MI treatments.
   - **Do NOT** add `_ALIASES` dictionaries back into [`registry.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/prompts/registry.py). Hyphenated variants (`path-guided`) are normalized directly via `replace("-", "_")`.

2. **Never Bypass Tree-Sitter Validation**:
   - Every generated test body must pass through [`DriverContractValidator`](file:///e:/Workspace/covxplore-rw/src/covxplore/driver/validator.py).
   - Generated code is untrusted LLM output. Never disable the syntax check, markdown fence check, or `int main()` prohibition.

3. **Coverage Accounting Integrity**:
   - [`CoverageState`](file:///e:/Workspace/covxplore-rw/src/covxplore/coverage/state.py) computes set differences of statement and branch IDs.
   - Never mark a test redundant if it visited even one previously unvisited statement or branch.
   - Redundancy streak tracking must not be bypassed; it is the primary safeguard against infinite loops on saturated functions.

4. **Structured JSON Output Constraints**:
   - Generation results are validated by [`reasoning/schemas.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/reasoning/schemas.py): `GeneratedTestAction`, `ChainOfThoughtResult`, `PathGuidedGeneratedAction`, `PathGuidedPlanningResult`.
   - The LLM returns `test_body_lines` as a JSON array of raw C++ source lines; the strategy joins them with `\n` into a single `test_body` string before schema validation and execution.
   - Never put raw C++ string literals (`R"(...)")`) inside a single JSON string value — line arrays keep quotes and backslashes unescaped by construction.
   - `_json_object` strips markdown fences and isolates the JSON object; a fenced payload can never bypass pydantic validation.

5. **AkaUT Harness Structure**:
   - AkaUT wraps `test_body` inside a void function: `void test_harness() { <test_body> }`.
   - Never declare nested functions in `test_body` (invalid in C++). Use non-capturing lambdas if a local callback is required.
   - Do not use assertions (`assert(...)`, `EXPECT_TRUE`, etc.) or return values; the harness measures branch traversal, not boolean assertions.

6. **AkaUT `enum class` Context**:
   - AkaUT's `ContextExtractor.java` keeps the fully qualified name and states the storage class inside `### START OF AN ENUMERATION ###`:
     `Name (use this full qualified name to access enum): ::Foo`
     `Declaration: enum class (scoped)` (or `Declaration: enum (unscoped)`)
     `Access: ...` describing `Foo::BAR` qualification and `static_cast<int>(...)`.
   - `FunctionContextV2Service.java` returns `kind: "enum_class"` for scoped enums and `kind: "enum"` for unscoped ones.
   - Enumerators of scoped enums must always be written fully qualified (`Foo::BAR`); implicit integer conversion is not allowed.
   - If GCC still fails with `'BAR' was not declared in this scope` or `cannot convert 'int' to 'Foo'`, the declaration is a scoped enum whose context block was dropped — qualify via `Foo::BAR`.

---

## 4. Key Code Paths & Locations

| Component | File Path | What to know |
|---|---|---|
| **Variant Registry** | [`src/covxplore/prompts/registry.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/prompts/registry.py) | Source of truth for `get_variant()` and `get_reasoning_variants()`. |
| **Reasoning Strategies** | [`src/covxplore/reasoning/strategies.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/reasoning/strategies.py) | Contains `DirectStrategy`, `ChainOfThoughtStrategy`, `PathGuidedStrategy`. |
| **Contract Validator** | [`src/covxplore/driver/validator.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/driver/validator.py) | Tree-sitter C++ AST parser checks. |
| **AkaUT Client** | [`src/covxplore/api_client.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/api_client.py) | HTTP client for AkaUT endpoints. |
| **Coverage State** | [`src/covxplore/coverage/state.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/coverage/state.py) | Tracks cumulative covered statements & branches. |
| **Path Guidance** | [`src/covxplore/generation/path_guidance.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/generation/path_guidance.py) | Computes LCS ordered trace matches and branch diagnostics. |
| **Generation Flow** | [`src/covxplore/flows/generation_flow.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/flows/generation_flow.py) | CrewAI Flow controlling the execution batches. |
| **Execution Tool** | [`src/covxplore/tools/execute_testcase.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/tools/execute_testcase.py) | Tool executing batch testcases and raising `HardStop`. |

---

## 5. Troubleshooting & Debugging

### Issue: "AkaUTError: ... connection refused"
- **Cause**: AkaUT AgentServer is not running on `http://localhost:8080`.
- **Fix**: Launch `e:\Workspace\akautauto\start-agent-server.ps1` in a separate PowerShell session. For tests, monkeypatch `AkaUTClient` / `AkaUTExecutor` as done in `tests/test_generation_flow.py`.

### Issue: "HardStop: redundant_streak"
- **Cause**: The LLM produced `redundant_streak_limit` (default: 3) consecutive tests that added zero new statement or branch coverage.
- **Normal Behavior**: This is the expected termination condition when a function's reachable coverage is exhausted.

### Issue: "HardStop: fail_streak"
- **Cause**: All test candidates in `fail_streak_limit` (default: 3) consecutive batches failed compilation or crashed AkaUT.
- **Fix**: Check `execute_log` in the summary JSON to see GCC compiler diagnostics. Missing headers or types usually indicate `ContextAgent` or `context-v2` needs to provide additional declaration context.

### Issue: "Tree-sitter parse error / C++ syntax malformed"
- **Cause**: The LLM emitted truncated C++, unescaped quotes, or enclosed the body in markdown fences (` ```cpp `).
- **Fix**: Check prompt instructions in `prompts.yaml`. The validator immediately drops these candidates with severity `ERROR` to avoid wasting compilation cycles on the server.
