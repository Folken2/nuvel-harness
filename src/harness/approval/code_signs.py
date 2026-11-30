"""Signs that code the agent wrote tries to leave its sandbox, read from its syntax tree.

For code that runs where nothing it does is seen outside the conversation unless it gets
out: no network, its own files. There, ordinary code (a chart, a workbook, a helper class)
is the classifier's to judge, and this check asks only on what a classifier could be
argued past: a socket or a process, the environment, and the ways code hides what it runs
(``exec``, ``__import__``, ``getattr`` with a built name, Python's machinery under a dunder).

Its opposite is code_check, which lets code run only when every name it uses is listed.
That one fails closed and refuses much ordinary code; this one fails open on tricks it
doesn't know, so use it only with a sandbox that holds by itself and a classifier that
rates the rest. Code that doesn't parse is a sign.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable

__all__ = ["REACHING_MODULES", "found"]

# Standard-library modules that reach the network, another program, native code, the
# import machinery or a deserialiser that runs code. Not `sys` or a process pool: what
# they reach stays in the sandbox. A product adds the third-party ones its sandbox installs.
REACHING_MODULES: frozenset[str] = frozenset(
    {
        "socket", "ssl", "socketserver", "selectors", "http", "urllib", "ftplib", "smtplib",
        "imaplib", "poplib", "telnetlib", "xmlrpc", "webbrowser", "subprocess", "pty",
        "ctypes", "importlib", "builtins", "runpy", "code", "codeop", "pickle", "marshal",
        "shelve",
        # What the modules above are built on, under their own names.
        "_socket", "_ssl", "posix", "nt", "_posixsubprocess", "_winapi", "_ctypes", "_pickle",
    }
)
# Builtins that run a string as code or reach a name built at run time.
_RUNS = frozenset({"exec", "eval", "compile", "__import__", "globals", "locals", "vars", "breakpoint"})
_NAMED = frozenset({"getattr", "setattr", "delattr", "hasattr"})
# Names that start a process, open a connection or read the environment, on any object:
# `os.system`, `asyncio.open_connection`, a module reached under another name.
_REACHING_NAMES = frozenset(
    {
        "system", "popen", "fork", "forkpty", "kill", "killpg", "startfile", "environ",
        "environb", "getenv", "putenv", "unsetenv", "open_connection", "create_connection",
        "urlopen", "Popen", "check_output", "check_call", "getoutput", "getstatusoutput",
        "import_module", "CDLL", "PyDLL", "dlopen",
    }
)
_PROCESS_PREFIXES = ("exec", "spawn", "posix_spawn")
# `execute` is a database cursor's, run on a connection the code would need to open first.
_NOT_PROCESS = frozenset({"execute", "executemany", "executescript"})
# Python's machinery: from any object to its class, its module's globals or the builtins.
_MACHINERY = frozenset(
    {
        "__class__", "__subclasses__", "__bases__", "__base__", "__mro__", "__globals__",
        "__builtins__", "__code__", "__closure__", "__getattribute__", "__reduce__",
        "__reduce_ex__", "__loader__", "__spec__", "__dict__", "__import__", "__func__",
        "__self__", "__module__", "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
        "gi_frame", "cr_frame", "ag_frame", "tb_frame",
    }
)


def _reaching_name(name: str) -> bool:
    process = name.startswith(_PROCESS_PREFIXES) and name not in _NOT_PROCESS
    return process or name in _REACHING_NAMES or name in _MACHINERY or "pickle" in name.lower()


def _sign(node: ast.AST, modules: frozenset[str]) -> str | None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(".")[0] in modules:
                return f"imports {alias.name}"
    elif isinstance(node, ast.ImportFrom):
        root = (node.module or "").split(".")[0]
        if node.level == 0 and root in modules:
            return f"imports {node.module}"
        for alias in node.names:
            if alias.name == "*":
                return f"imports everything from {node.module}"
            if _reaching_name(alias.name):
                return f"imports {alias.name}"
    elif isinstance(node, ast.Name):
        if node.id in _RUNS or node.id in _MACHINERY:
            return f"uses {node.id}"
    elif isinstance(node, ast.Attribute):
        if _reaching_name(node.attr):
            return f"uses .{node.attr}"
    elif isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in _NAMED:
            # An attribute named literally reads as that name; one built at run time can't be read.
            name = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                return f"{func.id} with a name built at run time"
            if _reaching_name(name.value):
                return f"{func.id} of {name.value}"
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        # A format string reads attributes of its arguments (`"{0.__class__}"`).
        for name in _MACHINERY:
            if name.startswith("__") and name in node.value:
                return f"names {name} in a string"
    return None


def found(code: str, modules: Iterable[str] = REACHING_MODULES) -> list[str]:
    """The signs in ``code``, each in a few words, in the order they appear; none for code
    that shows none. ``modules`` are the top-level modules whose import is a sign."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return ["does not parse"]
    reaching = frozenset(modules)
    signs: list[str] = []
    for node in ast.walk(tree):
        sign = _sign(node, reaching)
        if sign and sign not in signs:
            signs.append(sign)
    return signs
