"""The source of a function as its file holds it NOW, found by name -- for tests that check what the code says.

`inspect.getsource` reads the file's current lines at the line numbers the code object got when its module was
imported. If the file changes after the import -- an edit while a long suite runs, a checkout under a running
xdist worker -- every function below the change comes back shifted, and a check of its text fails (or passes) on
whatever lines now sit there: test_search_ce's three source checks of `NashPGTrainer._train_step` failed this way
once, after two lines were inserted above it mid-run. Looking the function up by its qualified name in the file's
syntax tree reads one consistent version of the file, whatever happened since the import.
"""

from __future__ import annotations

import ast
import inspect
from typing import Any, List, Union

_Def = Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef]


def source_of(obj: Any) -> str:
    """`obj`'s (a function, method or class) source text in its file as it is now; KeyError if it is not there."""
    path = inspect.getsourcefile(obj)
    if path is None:
        raise KeyError(f"no source file for {obj!r}")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    names = obj.__qualname__.split(".")
    body: List[ast.stmt] = ast.parse(text).body
    node: _Def | None = None
    for name in names:
        node = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.name == name), None)
        if node is None:
            raise KeyError(f"{obj.__qualname__} not found in {path}")
        body = node.body
    assert node is not None
    seg = ast.get_source_segment(text, node, padded=True)
    if seg is None:
        raise KeyError(f"no source segment for {obj.__qualname__} in {path}")
    return seg
