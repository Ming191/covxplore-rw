# Covxplore & AkaUT System Architecture

This document describes the end-to-end architecture of the **AkaUT** execution engine and the **Covxplore** test generation framework, detailing their internal designs, communication contracts, and known AST/context quirks.

---

## 1. High-Level System Overview

```
                      +---------------------------------------+
                      |               Developer               |
                      +---------------------------------------+
                                          |
                   CLI: covxplore-gen / covxplore-ablate / covxplore-pipeline
                                          v
                      +---------------------------------------+
                      |         covxplore-rw (Python)         |
                      |   LLM-in-the-loop Test Generation     |
                      +---------------------------------------+
                           |                             ^
                REST API   |                             | Coverage, Trace,
           (/api/testcase/ |                             | Compile/Execution Logs
                 execute)  v                             |
                      +---------------------------------------+
                      |            akautauto (Java)           |
                      |          AkaUT Agent Server           |
                      +---------------------------------------+
                                          |
                             Compile, Instrument & Run
                                          v
                      +---------------------------------------+
                      |       C/C++ Test Subject Project      |
                      |        (e.g., in thucnghiem/)         |
                      +---------------------------------------+
```

---

## 2. AkaUT Backend Architecture (`akautauto`)

AkaUT is a desktop and automated testing framework for C/C++ written in Java (using Eclipse CDT for AST analysis, GCC/Clang for compilation and coverage instrumentation). When run in headless agent mode via `start-agent-server.ps1`, it launches an embedded Spring REST server (`com.dse.api.server.AgentServerConfig`) on port 8080.

### 2.1 Core Subsystems & Packages

```
akautauto/src/main/java/
├── com/dse/api/
│   ├── server/AgentServerConfig.java   # Spring Boot/REST server bootstrap (port 8080)
│   ├── controller/                     # REST Controllers
│   │   ├── FunctionContextController.java   # POST /api/context (v1)
│   │   ├── FunctionContextV2Controller.java # POST /api/context-v2 (v2 AST JSON)
│   │   ├── FunctionConditionsController.java# GET  /api/node/conditions (CFG paths)
│   │   ├── FunctionSourceController.java    # GET  /api/node/source
│   │   ├── SearchController.java            # GET  /api/search
│   │   └── ExecuteTestcaseController.java   # POST /api/testcase/execute
│   └── service/                        # Context extraction, execution, and CFG services
│
├── com/dse/parser/                     # Eclipse CDT AST Parsing & Node Hierarchy
│   ├── ProjectParser.java              # Parses whole C/C++ codebase into an AST tree
│   └── object/                         # Typed AST nodes:
│       ├── ProjectNode.java            # Root of the project AST
│       ├── SourcecodeFileNode.java     # C/C++ source file (.cpp, .c, .h)
│       ├── NamespaceNode.java          # C++ namespace definition
│       ├── ClassNode / StructNode.java # C++ classes and structs
│       ├── EnumNode.java               # C/C++ enum and enum class declarations
│       └── FunctionNode.java           # Functions and member methods (ICommonFunctionNode)
│
├── com/dse/environment/                # Workspace & Toolchain State
│   └── Environment.java                # Singleton managing loaded project, compiler flags, sys includes
│
├── com/dse/ai_interfaces/context/      # Static Context Generation
│   ├── ContextExtractor.java           # Context v1: extracts surrounding types, prototypes, enums
│   └── CITYWALK_ContextExtractor.java  # Extended context extractor variant
│
├── com/dse/cfg/                        # Control Flow Graph & Branch Analysis
│   ├── CFG.java                        # Generates CFG nodes and edges
│   └── ExecutionPath.java              # Sequence of PathSteps leading to target branch outcomes
│
├── com/dse/testcase_execution/         # Compilation & Native Execution
│   ├── TestcaseExecution.java          # Injects test_body into harness, invokes gcc/g++, captures logs
│   └── DriverAutomationExecutor.java   # Automated batch execution runner
│
└── com/dse/coverage/                   # Structural Coverage Accounting
    ├── gcov/                           # Gcov runner & parser for line/branch coverage
    └── FunctionInstrumentation*.java   # AST marker injection for statement & branch decisions
```

### 2.2 AST Node Hierarchy & Absolute Paths
AkaUT identifies every code element by a unique `absolutePath` string:
- Root: `ProjectNode`
- File: `E:\Workspace\thucnghiem\allhjson\hjson_decode.cpp`
- Scope: `.../hjson_decode.cpp/Hjson` (Namespace or Class)
- Function: `.../hjson_decode.cpp/Hjson::Unmarshal(Value&, char const*, unsigned long long)`

`GET /api/search?q=<name>` searches this AST and returns the exact `absolutePath` needed for context, conditions, and test execution.

### 2.3 Context Extraction & `enum class` Reporting

AkaUT supports two context providers:
1. **Context v1 (`/api/context` via [`ContextExtractor.java`](file:///e:/Workspace/akautauto/src/main/java/com/dse/ai_interfaces/context/ContextExtractor.java))**:
   - Generates human-readable text blocks: `### START OF A STRUCTURE ###`, `### START OF AN ENUMERATION ###`, etc.
   - **Enum behavior**: `getEnum()` reads the CDT AST rather than the declaration text. The declaration's `IASTDeclSpecifier` must be an `IASTEnumerationSpecifier`; for C++ `enum class` / `enum struct` it is an `ICPPASTEnumerationSpecifier`, whose `isScoped()` reports the storage class. The rendered block states it:
     ```
     ### START OF AN ENUMERATION ###
     Name (use this full qualified name to access enum): ::Hjson::EncodeState
     Declaration: enum class (scoped)
     Access: scoped enum - enumerators must be qualified as ::Hjson::EncodeState::ValueBegin; implicit conversion to int is not allowed, use static_cast<int>(::Hjson::EncodeState::ValueBegin) instead
     Values:
     - ValueBegin
     - ValueEnd
     ### END OF AN ENUMERATION ###
     ```
     Unscoped enums render `Declaration: enum (unscoped)` and state that both `VALUE` and `EnumName::VALUE` are valid. `enumSpecifierName()` takes the bare name from `IASTEnumerationSpecifier.getName()` (falling back to the node name), so no `enum`/`class` keyword leaks into the qualified name.

2. **Context v2 (`/api/context-v2` via [`FunctionContextV2Service.java`](file:///e:/Workspace/akautauto/src/main/java/com/dse/api/service/FunctionContextV2Service.java))**:
   - Emits structured JSON containing AST declarations, types, callers, and headers.
   - `declarationKind(IBinding, IASTDeclaration)` inspects the enclosing declaration's AST:
     ```java
     IASTDeclSpecifier declSpecifier = ((IASTSimpleDeclaration) declaration).getDeclSpecifier();
     declSpecifier instanceof ICPPASTEnumerationSpecifier specifier && specifier.isScoped()
         ? "enum_class" : "enum"
     ```
     so consumers can tell `enum class` (`kind: "enum_class"`) from plain `enum` (`kind: "enum"`).

### 2.4 How AkaUT Executes a Test Body
1. AkaUT receives `{functionPath, testName, testBody}` via `POST /api/testcase/execute`.
2. It generates a C++ test file where `test_body` is inserted directly inside a `void` harness function:
   ```cpp
   void test_harness_xyz() {
       // ---> test_body inserted here <---
   }
   ```
3. It compiles the harness with GCC/Clang with gcov instrumentation (`-fprofile-arcs -ftest-coverage`).
4. If compilation succeeds, it runs the binary, monitors execution timeout, reads `.gcda` files, and extracts:
   - `statementCoverage`: `{visited: int, total: int}`
   - `branchCoverage`: `{visited: int, total: int}`
   - `unvisitedStatements`: list of `{nodeId, statement}`
   - `unvisitedBranches`: list of `{nodeId, condition, trueVisited, falseVisited}`
   - `targetFunctionConditionSteps`: ordered runtime trace of visited decisions `(nodeId, branchOutcome)`.

---

## 3. Covxplore Frontend Architecture (`covxplore-rw`)

Covxplore drives test synthesis iteratively using structural coverage gap feedback.

```
src/covxplore/
├── config.py             # Pydantic Settings (.env configuration)
├── api_client.py         # HTTP client communicating with AkaUT REST API
├── structured_llm.py     # OpenAI-compatible LLM adapter with JSON schema repair
├── llm.py                # LLM builder factory (supports deepseek & local OpenAI-compat)
├── main.py               # CLI entrypoints (covxplore-gen, covxplore-ablate, covxplore-pipeline)
├── generator.py          # High-level single-run generate() API and result serializer
├── ablation.py           # Ablation matrix runner (AblationRunner) across variants
├── pipeline.py           # Multi-worker parallel runner for bulk function evaluation
│
├── agents/schemas.py     # GenerateTestAction, PathGuidedTestAction, Batch action schemas
│
├── driver/
│   ├── contract.py       # ContractViolation data model
│   ├── validator.py      # Tree-sitter C++ AST parser validating test body syntax & safety
│   └── executor.py       # AkaUTExecutor with compiler namespace auto-retry logic
│
├── coverage/
│   ├── state.py          # CoverageState: cumulative statement & branch coverage tracker
│   ├── gap_analyzer.py   # GapAnalyzer: maps uncovered branches to human-readable gaps
│   ├── coverage_renderer.py # Formats coverage summaries for LLM prompt context
│   └── prompt_text.py    # Formatted prompt snippet generators
│
├── prompts/
│   ├── config.py         # ReasoningTechnique enum (NONE, COT, PATH_GUIDED)
│   ├── registry.py       # Variant registry: get_variant(), get_reasoning_variants()
│   ├── catalog.py        # YAML loader for prompt templates
│   ├── builder.py        # PromptBuilder: stitches task, context, source, gap & feedback
│   └── prompts.yaml      # Static template strings for system, task, and reasoning variants
│
├── reasoning/
│   ├── strategies.py     # DirectStrategy, ChainOfThoughtStrategy, PathGuidedStrategy
│   ├── schemas.py        # Pydantic models for structured LLM decoding & candidate extraction
│   ├── context_agent.py  # ContextAgent: dynamically searches AkaUT AST when declarations missing
│   └── context_tools.py  # AkaUTContextTools exposed to ContextAgent (search_nodes, get_node_source)
│
├── generation/
│   ├── runner.py         # StrategyRunner & build_crew factory
│   ├── runtime_session.py# GenerationRuntimeSession managing state persistence across batches
│   ├── prompt_context.py # StaticPromptData caching and retrieval
│   ├── stop_reasons.py   # StopReason definitions & terminal stop policy
│   ├── tokens.py         # TokenLedger tracking prompt, completion, and total tokens
│   └── path_guidance.py  # PathGuidance: LCS ordered trace matching and branch support scoring
│
├── flows/
│   └── generation_flow.py# GenerationFlow (CrewAI Flow) managing the multi-batch loop
│
├── tools/
│   └── execute_testcase.py# ExecuteTestcaseBatchTool: validates, executes, and triggers HardStop
│
└── types/                # Core DTOs (test_result, test_suite, coverage_metrics, path_prediction)
```

---

## 4. The Iterative Generation Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Runner as GenerationFlowRunner
    participant Flow as GenerationFlow
    participant Builder as PromptBuilder
    participant Strat as ReasoningStrategy
    participant LLM as LLM (DeepSeek / Local)
    participant Val as DriverContractValidator
    participant Tool as ExecuteTestcaseBatchTool
    participant AkaUT as AkaUT Agent Server
    participant State as CoverageState

    Runner->>Flow: kickoff(config)
    Flow->>Flow: initialize(): fetch static context & seed CoverageState
    loop For batch 1 to max_batches (until HardStop or terminal condition)
        Flow->>Builder: task_description(suite, gaps, prior_feedback)
        Builder->>Flow: formatted_prompt
        Flow->>Strat: generate_batch(reasoning_input)
        Strat->>LLM: JSON-structured generation request
        LLM-->>Strat: {candidates: [...]}
        Strat-->>Flow: GenerateTestBatchAction / PathGuidedTestBatchAction
        Flow->>Tool: execute_batch(candidates)
        loop For each candidate in batch
            Tool->>Val: validate(candidate.test_body)
            alt Tree-sitter syntax error or rule violation
                Val-->>Tool: ContractViolation (reject without running)
            else Valid C++ body
                Tool->>AkaUT: POST /api/testcase/execute
                AkaUT-->>Tool: ExecuteResult (status, coverage, trace)
                opt Compiler suggested namespace fix
                    Tool->>AkaUT: Retry with suggested qualified name
                end
            end
            Tool->>State: add_result(result)
            opt PathGuided candidate
                Tool->>Tool: PathGuidance.score(candidate, trace)
            end
        end
        Tool-->>Flow: execution_feedback for next batch
        Flow->>Flow: Check terminal conditions (Target reached / Redundant streak / Fail streak)
    end
    Flow-->>Runner: GenerationResult (metrics, test_suite, tokens, stop_reason)
```

---

## 5. Reasoning Techniques

Covxplore provides three canonical reasoning treatments configured in [`src/covxplore/prompts/config.py`](file:///e:/Workspace/covxplore-rw/src/covxplore/prompts/config.py):

| Technique | Enum Value | Implementation | Prompt & Output Format |
|---|---|---|---|
| **Direct** | `none` | [`DirectStrategy`](file:///e:/Workspace/covxplore-rw/src/covxplore/reasoning/strategies.py#L129) | No intermediate reasoning. LLM directly outputs JSON matching `{"candidates": [{"test_name": "...", "test_body": "..."}]}`. |
| **Chain of Thought** | `cot` | [`ChainOfThoughtStrategy`](file:///e:/Workspace/covxplore-rw/src/covxplore/reasoning/strategies.py#L152) | Prompts LLM to analyze condition feasibility and coverage plan first: `{"reasoning": "...", "candidates": [...]}`. Reasoning trace is captured. |
| **Path Guided** | `path_guided` | [`PathGuidedStrategy`](file:///e:/Workspace/covxplore-rw/src/covxplore/reasoning/strategies.py#L179) | Queries AkaUT CFG for execution paths targeting uncovered branches, formats a catalog of `p1`, `p2`... paths, and prompts LLM to generate tests targeting specific path IDs: `{"candidates": [{"path_id": "p1", "test_body": "..."}]}`. Traces are scored using LCS alignment. |

---

## 6. Safety & Contract Enforcement

Untrusted C++ code emitted by LLMs is guarded at multiple levels before touching the native compilation toolchain:

1. **Syntax Pre-Check ([`DriverContractValidator`](file:///e:/Workspace/covxplore-rw/src/covxplore/driver/validator.py))**:
   - Parses the test body as an isolated C++ translation unit using `tree-sitter-cpp`.
   - Rejects empty bodies (`EMPTY_BODY`), markdown code fences (`MARKDOWN_FENCE`), and malformed C++ grammar (`CPP_SYNTAX_ERROR`).
   - Forbids defining `int main()` or standalone top-level functions (since AkaUT wraps `test_body` inside a void harness function).
   - Project-specific guards (e.g., forbidding illegal direct constructions of `XMLDocument` in `tinyxml2`).

2. **Compiler Namespace Auto-Retry ([`AkaUTExecutor`](file:///e:/Workspace/covxplore-rw/src/covxplore/driver/executor.py))**:
   - When GCC/Clang fails with `"has not been declared"` or `"suggested alternative: 'xxx::yyy'"`, the executor automatically applies one deterministic qualification fix and retries compilation.

3. **Coverage Redundancy & Streak Protections ([`CoverageState`](file:///e:/Workspace/covxplore-rw/src/covxplore/coverage/state.py))**:
   - Tests that produce zero new statement or branch coverage (after `min_suite_size`) are flagged `is_redundant=True`.
   - Consecutive redundant tests increment `consecutive_redundant`. Reaching `redundant_streak_limit` terminates generation early (`StopReason.REDUNDANT_STREAK`).
   - Consecutive batches where all tests fail compile/execution terminate with `StopReason.FAIL_STREAK`.

---

## 7. Execution Trace Scoring ([`PathGuidance`](file:///e:/Workspace/covxplore-rw/src/covxplore/generation/path_guidance.py))

For `path_guided` runs:
1. Candidate tests specify `path_id` and carry `expected_path: list[ExpectedPathStep]`.
2. Upon test execution, AkaUT returns `targetFunctionConditionSteps` recording runtime branch decisions `(nodeId, branchOutcome)`.
3. `PathGuidance._ordered_matching_indices` computes the **Longest Common Subsequence (LCS)** between expected steps and observed trace events.
4. Loop iterations with extra events are handled cleanly without falsely inflating branch support.
5. If a branch divergence occurs, `mismatch_feedback` extracts runtime values at the decision node and includes them in the feedback prompt for subsequent attempts.
