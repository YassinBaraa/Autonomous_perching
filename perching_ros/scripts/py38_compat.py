"""Let the container's Python 3.8 load the vision code without editing it.

The code was written on the Pi host's newer Python and uses two things 3.8 does not have:
  - type hints such as list[int]: run with postponed evaluation of annotations (PEP 563);
  - merging dicts with `{...} | {...}` (live_view.py): compiled as {**a, **b}.
install() applies both to the source files below one directory only, while loading them; no file
is changed.
"""
import __future__
import ast
import importlib.machinery
import os
import sys


class _DictUnion(ast.NodeTransformer):
    """a | b -> {**a, **b} where one side is written as a dict (so it can not be a set or a number)."""

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.BitOr) and any(isinstance(n, (ast.Dict, ast.DictComp))
                                                  for n in (node.left, node.right)):
            return ast.copy_location(ast.Dict(keys=[None, None], values=[node.left, node.right]), node)
        return node


class _Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        # compiled from the source every time: a cached .pyc would not carry the flag
        path = self.get_filename(fullname)
        tree = ast.parse(self.get_data(path), path)
        if sys.version_info < (3, 9):
            tree = ast.fix_missing_locations(_DictUnion().visit(tree))
        return compile(tree, path, "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)


def install(root):
    """Apply to every module imported from below `root` from now on (no-op from Python 3.10)."""
    if sys.version_info >= (3, 10):
        return
    root = os.path.realpath(root) + os.sep
    finder = importlib.machinery.FileFinder.path_hook((_Loader, importlib.machinery.SOURCE_SUFFIXES))

    def hook(path):
        if not (os.path.realpath(path or os.getcwd()) + os.sep).startswith(root):
            raise ImportError("not below " + root)
        return finder(path)

    sys.path_hooks.insert(0, hook)
    sys.path_importer_cache.clear()
