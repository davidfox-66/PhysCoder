"""The store behind @step (physcoder.record): results kept by a key, and the keys.

A step's key is the step's source, the source of what else in its file it uses (directly or through another), the whole
text of every module of the method its file imports (`algorithm/...`), its arguments (every parameter, defaults
included), and the version of physcoder. Arguments are hashed by content, in a canonical form (`digest`); Z by its folder.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import pickle
from pathlib import Path

HARNESS = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.rglob("*.py")))).hexdigest()
"""The version of physcoder: its code can't change within a run, so it enters every key as one hash."""


class _Pickler(pickle.Pickler):
    """Pickles Z by name (its folder), not by content. Without the memo (`fast`), so equal values give equal bytes
    whichever objects they share."""

    def __init__(self, file):
        super().__init__(file, protocol=5)
        self.fast = True

    def persistent_id(self, obj):
        from .data import Z
        if isinstance(obj, Z):
            return ("Z", str(obj.root))
        return None


class _Unpickler(pickle.Unpickler):
    """Reads what _Pickler wrote, Z as its persistent id (its folder)."""

    def persistent_load(self, pid):
        return pid


def _pickled(parts) -> bytes:
    buffer = io.BytesIO()
    _Pickler(buffer).dump(parts)
    return buffer.getvalue()


def digest(*parts) -> str:
    """A content hash of picklable parts, taken of their canonical form: the parts pickled and read back once. A value
    computed in this run and the same value read back from the store can pickle differently (an array's memory layout),
    and both must give one key."""
    canonical = _Unpickler(io.BytesIO(_pickled(parts))).load()
    return hashlib.sha256(_pickled(canonical)).hexdigest()


class Store:
    """Results by key, one pickle each, under `root`."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.pkl"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        return pickle.loads(path.read_bytes()) if path.exists() else None

    def put(self, key: str, value: dict) -> bool:
        """Keep `value`; False if it can't be pickled."""
        try:
            data = pickle.dumps(value, protocol=5)
        except Exception:
            return False
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{id(data)}")
        tmp.write_bytes(data)
        tmp.replace(path)
        return True


def _defined(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    return []


def _imported_files(tree: ast.Module, path: Path) -> list[Path]:
    """The method's own files that a file imports: modules under the repository, outside physcoder/ (the harness, whose
    version enters every key whole)."""
    from . import config
    root, harness = config.REPO_ROOT.resolve(), (config.REPO_ROOT / "physcoder").resolve()
    found = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.ImportFrom):                 # relative: from the importing file's package
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            stem = base / Path(*node.module.split(".")) if node.module else base
            found += [p for p in [stem.with_suffix(".py"), stem / "__init__.py",
                                  *(stem / f"{a.name}.py" for a in node.names)] if p.exists()]
            continue
        else:
            continue
        for name in names:
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError, AttributeError):
                continue
            if spec is not None and spec.origin and spec.origin.endswith(".py"):
                found.append(Path(spec.origin))
    return [p.resolve() for p in found
            if p.resolve().is_relative_to(root) and not p.resolve().is_relative_to(harness)]


def _module_texts(path: Path, seen: set) -> list[str]:
    """The text of every file of the method `path` imports, directly or through another, in a fixed order."""
    out = []
    for p in sorted(set(_imported_files(ast.parse(path.read_text()), path))):
        if p not in seen:
            seen.add(p)
            out += [f"# {p.name}\n{p.read_text()}", *_module_texts(p, seen)]
    return out


def source_of(fn) -> str:
    """The code a function depends on: its file's imports, the function, every top-level definition of its file it uses
    (directly or through another), and the whole text of every file of the method its file imports."""
    path = Path(fn.__code__.co_filename)
    source = path.read_text()
    tree = ast.parse(source)
    imports = [ast.get_source_segment(source, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    nodes = {name: n for n in tree.body for name in _defined(n)}
    uses = {name: {m.id for m in ast.walk(n) if isinstance(m, ast.Name)} & set(nodes) for name, n in nodes.items()}
    seen, todo = set(), [fn.__name__]
    while todo:
        n = todo.pop()
        if n not in seen and n in nodes:
            seen.add(n)
            todo.extend(uses[n])
    return "\n".join([*imports, *(ast.get_source_segment(source, nodes[n]) for n in sorted(seen)),
                      *_module_texts(path.resolve(), {path.resolve()})])
