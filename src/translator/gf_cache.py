"""Content-addressed cache of successfully compiled GF lexicons."""

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import pgf

from .gf_runtime import GFError, compile_grammar
from .lexicon import LexicalRequest, render_grammar


def _environment_fingerprint(rgl_install: Path) -> str:
    compiler = shutil.which("gf")
    if compiler is None:
        raise GFError("GF compiler not found on PATH")
    compiler_path = Path(compiler).resolve()
    compiler_stat = compiler_path.stat()
    rgl_root = rgl_install.resolve()
    if not rgl_root.is_dir():
        raise GFError(f"GF RGL directory not found: {rgl_root}")
    digest = hashlib.sha256()
    for value in (
        "gf-runtime-v2",
        str(compiler_path),
        str(compiler_stat.st_size),
        str(compiler_stat.st_mtime_ns),
        str(rgl_root),
    ):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    # Fingerprint installed compiled modules, so an RGL update invalidates the cache.
    for path in sorted(rgl_root.rglob("*.gfo")):
        stat = path.stat()
        digest.update(
            f"{path.relative_to(rgl_root)}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode()
        )
    return digest.hexdigest()


def _key_for_environment(abstract: str, concrete: str, environment: str) -> str:
    digest = hashlib.sha256()
    for value in ("gf-cache-v2", abstract, concrete, environment):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _build_fingerprint(abstract: str, concrete: str, rgl_install: Path) -> str:
    return _key_for_environment(
        abstract, concrete, _environment_fingerprint(rgl_install)
    )


class GFCacheSession:
    """Cache a snapshot of GF dependencies and a bounded set of loaded PGFs.

    A long-lived inference worker treats the installed RGL and compiler as
    immutable. Restart it before modifying them or to pick up their changes.
    """

    def __init__(self, *, max_loaded: int = 16):
        if max_loaded < 1:
            raise ValueError("max_loaded must be positive")
        self.max_loaded = max_loaded
        self.environments = {}
        self.loaded = OrderedDict()

    def fingerprint(self, abstract: str, concrete: str, rgl_install: Path) -> str:
        root = rgl_install.resolve()
        if root not in self.environments:
            self.environments[root] = _environment_fingerprint(root)
        return _key_for_environment(abstract, concrete, self.environments[root])

    def get(self, key: str):
        grammar = self.loaded.get(key)
        if grammar is not None:
            self.loaded.move_to_end(key)
        return grammar

    def put(self, key: str, grammar):
        self.loaded[key] = grammar
        self.loaded.move_to_end(key)
        while len(self.loaded) > self.max_loaded:
            self.loaded.popitem(last=False)


def load_or_compile(
    requests: list[LexicalRequest],
    cache_dir: Path,
    rgl_install: Path,
    *,
    session: GFCacheSession | None = None,
):
    """Return (grammar, names, hit). Only complete, loadable builds are published."""
    names, abstract, concrete = render_grammar(requests)
    key = (
        session.fingerprint(abstract, concrete, rgl_install)
        if session is not None
        else _build_fingerprint(abstract, concrete, rgl_install)
    )
    if session is not None and (grammar := session.get(key)) is not None:
        return grammar, names, True
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_dir = cache_dir / key
    with (cache_dir / f"{key}.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        pgf_path = final_dir / "DynamicTranslator.pgf"
        if pgf_path.is_file():
            try:
                grammar = pgf.readPGF(str(pgf_path))
                if session is not None:
                    session.put(key, grammar)
                return grammar, names, True
            except Exception as exc:
                raise GFError(
                    f"Cached GF grammar cannot be loaded: {pgf_path}"
                ) from exc
        with tempfile.TemporaryDirectory(
            prefix=f".build-{key[:12]}-", dir=cache_dir
        ) as tmp:
            build = Path(tmp)
            (build / "DynamicTranslator.gf").write_text(abstract, encoding="utf-8")
            (build / "DynamicTranslatorSpa.gf").write_text(concrete, encoding="utf-8")
            grammar = compile_grammar(build, rgl_install)
            manifest = {
                "cache_key": key,
                "note": "Runtime literal expressions are example inputs; the compiled grammar can be reused for other words.",
                "entries": [
                    {"request": asdict(request), "function": name}
                    for request, name in sorted(names.items(), key=lambda item: item[1])
                ],
            }
            (build / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.rename(build, final_dir)
        if grammar is None:  # Supports compilers that only write the PGF file.
            grammar = pgf.readPGF(str(pgf_path))
        if session is not None:
            session.put(key, grammar)
        return grammar, names, False
