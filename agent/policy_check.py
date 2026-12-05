"""Static check of an agent-written policy before it runs anywhere.

A policy runs inside the simulator and later inside vLLM on a shared cluster,
so it must be pure computation: no files, no network, no processes, no
reflection. This allowlist is the mechanical part of that guarantee.
"""
import ast

ALLOWED_IMPORTS = {"math", "heapq", "collections", "itertools", "bisect", "random", "statistics",
                   "functools", "dataclasses", "typing", "array", "operator", "__future__", "kvpolicy"}
FORBIDDEN_NAMES = {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "dir",
                   "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help",
                   "memoryview", "__builtins__", "__loader__", "__spec__", "__file__"}
# Of this project's own package a policy may import the two interfaces and the heap helper, nothing else:
# kvpolicy.entry reaches os and pickle, kvpolicy.policies.opt and kvpolicy.sched.oracle_sjf read the future.
KVPOLICY_MODULES = {"kvpolicy.api", "kvpolicy.sched_api", "kvpolicy.policies._heap"}
ALLOWED_DUNDERS = {"__init__", "__slots__", "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__",
                   "__hash__", "__len__", "__repr__", "__iter__", "__contains__", "__post_init__"}


def check(source: str, required: tuple = ("Policy",), methods: tuple = ()) -> list[str]:
    """Return a list of problems; empty means the policy may run.
    `required`: classes the file must define; `methods`: methods some class in the file must define."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS or (
                        alias.name.split(".")[0] == "kvpolicy" and alias.name not in KVPOLICY_MODULES):
                    problems.append(f"line {node.lineno}: import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[0] not in ALLOWED_IMPORTS or node.level or (
                    module.split(".")[0] == "kvpolicy" and module not in KVPOLICY_MODULES):
                problems.append(f"line {node.lineno}: import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"line {node.lineno}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
                problems.append(f"line {node.lineno}: attribute '{node.attr}' is not allowed")
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for name in required:
        if name not in classes:
            problems.append(f"the file must define a class named {name}")
    defined = {n.name for c in classes.values() for n in c.body if isinstance(n, ast.FunctionDef)}
    for name in methods:  # may be defined on a base class in the same file
        if name not in defined:
            problems.append(f"the file must define a method named {name}")
    return problems


if __name__ == "__main__":
    import sys

    found = check(open(sys.argv[1]).read())
    print("\n".join(found) or "ok")
    sys.exit(1 if found else 0)
