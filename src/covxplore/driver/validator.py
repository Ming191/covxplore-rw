from __future__ import annotations

import re
import tree_sitter_cpp
from tree_sitter import Language, Node, Parser

from covxplore.driver.contract import ContractViolation


_CPP_LANGUAGE = Language(tree_sitter_cpp.language())


class DriverContractValidator:
    """Validate test body before sending it to a concrete executor."""

    def __init__(self) -> None:
        self._parser = Parser(_CPP_LANGUAGE)

    def validate(self, test_body: str) -> list[ContractViolation]:
        violations: list[ContractViolation] = []
        body = test_body.strip()

        if not body:
            violations.append(
                ContractViolation(
                    code="EMPTY_BODY",
                    message="Test body is empty.",
                    severity="ERROR",
                )
            )
            return violations

        if "```" in test_body or "~~~" in test_body:
            violations.append(
                ContractViolation(
                    code="MARKDOWN_FENCE",
                    message="Test body must not contain Markdown code fences.",
                    severity="ERROR",
                )
            )

        source = test_body.encode("utf-8")
        tree = self._parser.parse(source)

        # Tree-sitter accepts a body-only translation unit and detects malformed
        # C++ (for example, a string literal with an unterminated escape) before
        # wasting an AkaUT compile attempt.
        if tree.root_node.has_error:
            violations.append(
                ContractViolation(
                    code="CPP_SYNTAX_ERROR",
                    message="C++ test body is syntactically malformed.",
                    severity="ERROR",
                )
            )

        violations.extend(_tinyxml2_project_guards(tree.root_node, source))

        if _has_main_definition(tree.root_node, source):
            violations.append(
                ContractViolation(
                    code="HAS_MAIN",
                    message="Test body must not define main(); AkaUT wraps the body.",
                    severity="ERROR",
                )
            )

        if _has_node_type(tree.root_node, "function_definition"):
            violations.append(
                ContractViolation(
                    code="NESTED_FUNCTION_DEFINITION",
                    message="Test body is inserted into a function; use a non-capturing lambda instead of defining a function.",
                    severity="ERROR",
                )
            )

        if _has_top_level_value_return(tree.root_node, source):
            violations.append(
                ContractViolation(
                    code="RETURN_VALUE",
                    message="Test body is inserted into a void AkaUT harness function; use return; or discard the result.",
                    severity="ERROR",
                )
            )

        if _has_node_type(tree.root_node, "preproc_include"):
            violations.append(
                ContractViolation(
                    code="INCLUDE_DIRECTIVE",
                    message="Test body should not include #include directives; send only the driver body.",
                    severity="WARNING",
                )
            )

        if _has_node_type(tree.root_node, "preproc_ifdef"):
            violations.append(
                ContractViolation(
                    code="INCLUDE_GUARD",
                    message="Test body should not include header/include guards.",
                    severity="WARNING",
                )
            )

        if _has_pragma_once(tree.root_node, source):
            violations.append(
                ContractViolation(
                    code="PRAGMA_ONCE",
                    message="Test body should not include #pragma once header guards.",
                    severity="WARNING",
                )
            )

        marker_index = test_body.find("AKA_ACTUAL_OUTPUT")
        if marker_index == -1:
            violations.append(
                ContractViolation(
                    code="MISSING_ACTUAL_OUTPUT_MARKER",
                    message=(
                        "Missing AKA_ACTUAL_OUTPUT marker; AkaUT may still execute, "
                        "but pre-calling coverage mark insertion can be incomplete."
                    ),
                    severity="WARNING",
                )
            )
        elif ";" not in test_body[:marker_index]:
            violations.append(
                ContractViolation(
                    code="MISSING_SEMICOLON_BEFORE_MARKER",
                    message=(
                        "AKA_ACTUAL_OUTPUT marker requires a semicolon before it so "
                        "AkaUT can insert the pre-calling mark."
                    ),
                    severity="WARNING",
                )
            )

        return violations



# C++ API facts validated against tinyxml2's actual declarations. These are
# conservative structural checks, not a substitute for compiler type-checking.
_XML_ELEMENT_DEFAULT = re.compile(
    r"\b(?:tinyxml2\s*::\s*)?XMLElement\s+[A-Za-z_]\w*\s*(?:;|\{\s*\})"
)
_ABSTRACT_XML_NODE = re.compile(
    r"\b(?:tinyxml2\s*::\s*)?XMLNode\s+[A-Za-z_]\w*\s*(?:;|\(|\{)"
    r"|\bnew\s+(?:tinyxml2\s*::\s*)?XMLNode\s*[\(\{]"
)


def _tinyxml2_project_guards(root: Node, source: bytes) -> list[ContractViolation]:
    """Reject obvious invalid class construction; inspect only AST code nodes.

    The emitted guards deliberately require a tinyxml2 qualifier somewhere in
    the body so unrelated projects with coincidental names remain unaffected.
    """
    src = source.decode("utf8")
    if "tinyxml2::" not in src:
        return []
    violations = []
    # C++ expression bodies may contain comments and strings. Only inspect
    # declaration / new-expression nodes, not arbitrary textual occurrences.
    declarations = _collect_nodes(root, {"declaration", "new_expression"})
    if any(_XML_ELEMENT_DEFAULT.search(_node_text(n, source)) for n in declarations):
        violations.append(
            ContractViolation(
                code="TINYXML2_XMLELEMENT_DEFAULT_CTOR",
                message="tinyxml2::XMLElement has no zero-argument constructor. Use doc.NewElement(...) or an explicit XMLDocument* ctor in white-box.",
                severity="ERROR",
            )
        )
    if any(_ABSTRACT_XML_NODE.search(_node_text(n, source)) for n in declarations):
        violations.append(
            ContractViolation(
                code="TINYXML2_ABSTRACT_XMLNODE",
                message="tinyxml2::XMLNode is abstract; instantiate a concrete node via XMLDocument factory methods.",
                severity="ERROR",
            )
        )
    return violations


def _collect_nodes(root: Node, allowed: set[str]) -> list[Node]:
    collected = []
    def walk(node: Node) -> None:
        if node.type in allowed:
            collected.append(node)
            return
        for child in node.children:
            walk(child)
    walk(root)
    return collected

def _has_node_type(node: Node, node_type: str) -> bool:
    if node.type == node_type:
        return True
    return any(_has_node_type(child, node_type) for child in node.children)


def _node_text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8")


def _has_main_definition(node: Node, source: bytes) -> bool:
    if node.type == "function_definition":
        declarator = node.child_by_field_name("declarator")
        if declarator is not None and _function_declarator_name(declarator, source) == "main":
            return True
    return any(_has_main_definition(child, source) for child in node.children)


def _has_top_level_value_return(node: Node, source: bytes) -> bool:
    if node.type in {"function_definition", "lambda_expression"}:
        return False
    if node.type == "return_statement":
        return _node_text(node, source).strip() != "return;"
    return any(_has_top_level_value_return(child, source) for child in node.children)


def _function_declarator_name(node: Node, source: bytes) -> str | None:
    if node.type == "identifier":
        return _node_text(node, source)
    declarator = node.child_by_field_name("declarator")
    if declarator is not None:
        found = _function_declarator_name(declarator, source)
        if found is not None:
            return found
    for child in node.children:
        found = _function_declarator_name(child, source)
        if found is not None:
            return found
    return None


def _has_pragma_once(node: Node, source: bytes) -> bool:
    if node.type == "preproc_call":
        return _node_text(node, source).strip() == "#pragma once"
    return any(_has_pragma_once(child, source) for child in node.children)
