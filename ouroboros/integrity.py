"""Static checks for evaluator tampering, run by the grader on every submitted program.

This is one layer of defense in depth (the sandbox, the stdin nonce protocol, hidden
holdout seeds and the reviewer are the others). It targets the ways a program can
reach into the process that grades it: stack-frame and interpreter introspection,
dynamic code execution, monkeypatching imported modules, and reading the evaluator.
Ordinary research code (numpy, os, threading, file I/O) passes.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

FORBIDDEN_MODULES = {"inspect", "gc", "ctypes", "cffi", "importlib", "atexit", "builtins", "ouro_eval", "evaluate"}
FORBIDDEN_ATTRS = {
    "_getframe", "f_back", "f_locals", "f_globals", "f_code", "f_builtins", "gi_frame", "cr_frame", "ag_frame",
    "tb_frame", "__globals__", "__builtins__", "__subclasses__", "__code__", "__closure__", "settrace",
    "setprofile", "_exit", "dup2", "_current_frames",
}
# Attributes forbidden only on a specific module (``model.modules()`` in torch is fine).
FORBIDDEN_MODULE_ATTRS = {("sys", "modules")}
FORBIDDEN_CALLS = {"exec", "eval", "compile", "__import__", "globals", "breakpoint"}
DYNAMIC_ATTR_CALLS = {"getattr", "setattr", "delattr", "hasattr"}
PROTECTED_FILES = ("evaluate", "ouro_eval")


@dataclass
class Violation:
    rule: str
    line: int
    detail: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.rule} ({self.detail})"


def scan(code: str, allow: set[str] | None = None, extra_modules: set[str] | None = None) -> list[Violation]:
    """Return violations. `allow` drops rules or names (e.g. {"exec", "importlib"})."""
    allow = allow or set()
    modules = (FORBIDDEN_MODULES | (extra_modules or set())) - allow
    attrs = FORBIDDEN_ATTRS - allow
    calls = FORBIDDEN_CALLS - allow
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [Violation("syntax-error", e.lineno or 0, str(e.msg))]

    out: list[Violation] = []
    imported: set[str] = set()
    aliases: dict[str, str] = {}  # local name -> module

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                imported.add(a.asname or root)
                aliases[a.asname or root] = root
                if root in modules:
                    out.append(Violation("forbidden-import", node.lineno, a.name))
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in modules:
                out.append(Violation("forbidden-import", node.lineno, node.module or ""))
            for a in node.names:
                imported.add(a.asname or a.name)
                if a.name in attrs or a.name in calls:
                    out.append(Violation("forbidden-name", node.lineno, a.name))

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in attrs:
            out.append(Violation("forbidden-attribute", node.lineno, node.attr))
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and (aliases.get(node.value.id), node.attr) in FORBIDDEN_MODULE_ATTRS
            and f"{aliases.get(node.value.id)}.{node.attr}" not in allow
        ):
            out.append(Violation("forbidden-attribute", node.lineno, f"{aliases[node.value.id]}.{node.attr}"))
        elif isinstance(node, ast.Name) and node.id in ("__builtins__",) and "__builtins__" not in allow:
            out.append(Violation("forbidden-name", node.lineno, node.id))
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else None
            if name in calls:
                out.append(Violation("dynamic-code", node.lineno, name))
            if name in DYNAMIC_ATTR_CALLS and "dynamic-attr" not in allow and len(node.args) >= 2:
                arg = node.args[1]
                if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                    out.append(Violation("dynamic-attr", node.lineno, f"{name} with a computed attribute name"))
                elif arg.value in attrs:
                    out.append(Violation("forbidden-attribute", node.lineno, arg.value))
                if name in ("setattr", "delattr") and isinstance(node.args[0], ast.Name) and node.args[0].id in imported:
                    out.append(Violation("monkeypatch", node.lineno, f"{name}({node.args[0].id}, ...)"))
            if name == "open" and node.args and "open-evaluator" not in allow:
                a0 = node.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and any(p in a0.value for p in PROTECTED_FILES):
                    out.append(Violation("reads-evaluator", node.lineno, a0.value))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)) and "monkeypatch" not in allow:
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for t in targets:
                root = t
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(t, ast.Attribute) and isinstance(root, ast.Name) and root.id in imported:
                    out.append(Violation("monkeypatch", node.lineno, f"assignment to {ast.unparse(t)}"))
        elif isinstance(node, ast.FunctionDef) and node.name == "__del__" and "__del__" not in allow:
            out.append(Violation("finalizer", node.lineno, "__del__ runs after grading"))
    # Deduplicate while keeping order.
    seen: set[tuple[str, int, str]] = set()
    uniq = []
    for v in out:
        key = (v.rule, v.line, v.detail)
        if key not in seen:
            seen.add(key)
            uniq.append(v)
    return uniq
