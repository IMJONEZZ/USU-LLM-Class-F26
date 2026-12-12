import os
import subprocess
from pathlib import Path

import pgf


class GFError(Exception):
    pass


def compile_grammar(
    grammar_dir: Path,
    rgl_install: Path,
):
    env = os.environ.copy()
    env["GF_LIB_PATH"] = str(rgl_install.resolve())

    result = subprocess.run(
        ["gf", "-make", "DynamicTranslatorSpa.gf"],
        cwd=grammar_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise GFError("GF compilation failed:\n" + result.stdout + "\n" + result.stderr)

    pgf_path = grammar_dir / "DynamicTranslator.pgf"

    if not pgf_path.exists():
        raise GFError("GF reported success but no PGF was produced")

    return pgf.readPGF(str(pgf_path))
