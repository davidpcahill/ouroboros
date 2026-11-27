"""Static checks for evaluator tampering, run by the grader on every submitted program.

Best effort, and only one layer of defence in depth. What protects the score is the
process boundary: the program runs in its own interpreter behind a proxy (see
``ouro_eval``), so it never sees the nonce, the seeds or the evaluator's data. A static
scan of Python can always be evaded; this one reports the obvious ways of reaching into
a grading process or reading the evaluator (stack-frame and interpreter introspection,
dynamic code execution, monkeypatching imported modules, opening the evaluator), while
letting ordinary research code (numpy, torch, pandas, os, threading, file I/O) through.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

FORBIDDEN_MODULES = {"inspect", "ctypes", "cffi", "importlib", "atexit", "builtins", "ouro_eval", "evaluate"}
FORBIDDEN_ATTRS = {
    "_getframe", "f_back", "f_locals", "f_globals", "f_code", "f_builtins", "gi_frame", "cr_frame", "ag_frame",
    "tb_frame", "__globals__", "__builtins__", "__subclasses__", "__code__", "__closure__", "settrace",
    "setprofile", "_exit", "dup2", "_current_frames", "get_objects", "get_referrers", "get_referents",
}
# Parts of forbidden modules that only look things up: ``import importlib.util`` is
# fine as long as only ``find_spec`` is used from it.
SAFE_IMPORTS = {"importlib.util", "importlib.metadata"}
SAFE_PATHS = ("importlib.util.find_spec", "importlib.metadata")
SAFE_ROOTS = {p.split(".")[0] for p in SAFE_IMPORTS}
# Assigning into these is how torch, pandas and matplotlib are configured.
CONFIG_NAMESPACES = (
    "torch.backends.", "torch._dynamo.config.", "torch._inductor.config.", "pandas.options.",
    "matplotlib.rcParams", "matplotlib.pyplot.rcParams",
)
# Attributes forbidden only on a specific module (``model.modules()`` in torch is fine).
FORBIDDEN_MODULE_ATTRS = {("sys", "modules")}
FORBIDDEN_CALLS = {"exec", "eval", "compile", "__import__", "globals", "breakpoint"}
DYNAMIC_ATTR_CALLS = {"getattr", "setattr", "delattr", "hasattr"}
# Modules that hold the forbidden attributes above (frames, the module table, the heap,
# hard exits): a computed attribute name on them is a way around the constant-name check.
# A computed name on anything else (``getattr(nn, name)``, ``setattr(self, k, v)``) is
# ordinary code.
INTROSPECTION_MODULES = {"sys", "gc", "os", "posix", "threading", "_thread", "types", "traceback", "builtins"}
# The same modules reached as an attribute of another one: ``os.sys``, ``traceback.sys``,
# ``random._os``, ``shutil.os``.
INTROSPECTION_ATTRS = {"sys", "_sys", "gc", "os", "_os", "posix", "threading", "_thread", "builtins"}
PROTECTED_FILES = ("evaluate", "ouro_eval")


def _within(path: str) -> bool:
    return any(path == p or path.startswith(p + ".") for p in SAFE_PATHS)


def _folded(node: ast.AST) -> str | None:
    """The string a name expression built only from string literals evaluates to
    (``'_get' + 'frame'``, ``f'tb_{"frame"}'`` without placeholders), else None."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _folded(node.left), _folded(node.right)
        return a + b if a is not None and b is not None else None
    if isinstance(node, ast.JoinedStr):
        parts = [_folded(v) for v in node.values]
        return "".join(parts) if all(p is not None for p in parts) else None  # type: ignore[arg-type]
    return None


def _leading(node: ast.AST) -> str | None:
    """The literal text a computed name starts with, if it starts with one."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _leading(node.left)
    if isinstance(node, ast.JoinedStr) and node.values:
        return _leading(node.values[0])
    return None


def _dunder_name(node: ast.AST) -> bool:
    """A computed attribute name that starts with "__", e.g. f"__{x}" or "__" + n. A "__"
    elsewhere (``k.split('__')[0]``, ``prefix + '__x'``) does not count."""
    lead = _leading(node)
    return lead is not None and lead.startswith("__")


def _introspective(path: str | None, modules: set[str]) -> bool:
    if not path:
        return False
    parts = path.split(".")
    return path in INTROSPECTION_MODULES or parts[0] in modules or (len(parts) > 1 and parts[-1] in INTROSPECTION_ATTRS)


def _alias_pairs(node: ast.AST):
    """(target name, value) for the simple bindings ``m = sys``, ``m: Any = os.sys``,
    ``(m := sys)`` and ``a, b = sys, gc``."""
    if isinstance(node, ast.Assign):
        targets, value = node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        targets, value = [node.target], node.value
    else:
        return
    for t in targets:
        if isinstance(t, ast.Name):
            yield t.id, value
        elif isinstance(t, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) and len(t.elts) == len(value.elts):
            for te, ve in zip(t.elts, value.elts, strict=True):
                if isinstance(te, ast.Name):
                    yield te.id, ve


def _dotted(node: ast.AST, modpaths: dict[str, str]) -> str | None:
    """``np.linalg.norm`` -> ``numpy.linalg.norm`` when the root name is an import."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in modpaths:
        return None
    return ".".join([modpaths[node.id], *reversed(parts)])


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
    modpaths: dict[str, str] = {}  # local name -> what it is bound to, e.g. plt -> matplotlib.pyplot
    shadowing: set[str] = set()  # names like ``compile`` imported from a module other than builtins

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                imported.add(a.asname or root)
                aliases[a.asname or root] = root
                modpaths[a.asname or root] = a.name if a.asname else root
                if root in modules and a.name not in SAFE_IMPORTS:
                    out.append(Violation("forbidden-import", node.lineno, a.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            for a in node.names:
                local = a.asname or a.name
                imported.add(local)
                modpaths[local] = f"{mod}.{a.name}"
                if root in modules and not (f"{mod}.{a.name}" in SAFE_IMPORTS or _within(f"{mod}.{a.name}")):
                    out.append(Violation("forbidden-import", node.lineno, mod))
                if root != "builtins":
                    shadowing.add(local)
                if a.name in attrs or (root == "builtins" and a.name in calls):
                    out.append(Violation("forbidden-name", node.lineno, a.name))

    # Simple aliases of what was imported (m = sys; h = g2; s = os.sys), for the computed
    # attribute check. ast.walk does not visit bindings in source order, so resolve to a
    # fixed point; a name bound to an introspection module anywhere counts as one.
    pairs = [(n, v) for node in ast.walk(tree) for n, v in _alias_pairs(node) if isinstance(v, (ast.Name, ast.Attribute))]
    bound = dict(modpaths)
    for _ in range(8):
        changed = False
        for name, value in pairs:
            p = _dotted(value, bound)
            if p is None or name in modpaths or bound.get(name) == p:
                continue
            if name not in bound or (_introspective(p, modules) and not _introspective(bound[name], modules)):
                bound[name] = p
                changed = True
                if isinstance(value, ast.Name) and value.id in aliases:
                    aliases.setdefault(name, aliases[value.id])
        if not changed:
            break

    for node in ast.walk(tree):
        path = _dotted(node, modpaths) if isinstance(node, ast.Attribute) else None
        if isinstance(node, ast.Attribute) and node.attr in attrs:
            out.append(Violation("forbidden-attribute", node.lineno, node.attr))
        elif (
            path is not None
            and path.split(".")[0] in modules & SAFE_ROOTS
            # An intermediate node such as ``importlib.util`` is checked as part of the full chain.
            and not (_within(path) or any(p.startswith(path + ".") for p in SAFE_PATHS))
        ):
            out.append(Violation("forbidden-attribute", node.lineno, path))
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
            if name in calls and name not in shadowing:
                out.append(Violation("dynamic-code", node.lineno, name))
            if name in DYNAMIC_ATTR_CALLS and "dynamic-attr" not in allow and len(node.args) >= 2:
                target, arg = node.args[0], node.args[1]
                folded = _folded(arg)  # 'tb_frame', '_get' + 'frame', f'f_{"back"}'
                tpath = _dotted(target, bound) if isinstance(target, (ast.Name, ast.Attribute)) else None
                if folded is not None:
                    tmod = tpath.split(".")[-1].lstrip("_") if tpath else None  # random._os -> os
                    if folded in attrs:
                        out.append(Violation("forbidden-attribute", node.lineno, folded))
                    elif (tmod, folded) in FORBIDDEN_MODULE_ATTRS and f"{tmod}.{folded}" not in allow:
                        out.append(Violation("forbidden-attribute", node.lineno, f"{tmod}.{folded}"))
                else:
                    # A computed name: fine on the program's own objects and ordinary
                    # libraries, not on the modules that hold frames, the heap or exits.
                    if _introspective(tpath, modules):
                        out.append(Violation("dynamic-attr", node.lineno, f"{name} on {tpath} with a computed attribute name"))
                    elif isinstance(target, ast.Name) and target.id in ("__builtins__", "builtins"):
                        out.append(Violation("dynamic-attr", node.lineno, f"{name} on {target.id} with a computed attribute name"))
                    elif _dunder_name(arg):
                        out.append(Violation("dynamic-attr", node.lineno, f"{name} with a computed dunder name"))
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
                    target = _dotted(t, modpaths) or ""
                    if not target.startswith(CONFIG_NAMESPACES):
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
