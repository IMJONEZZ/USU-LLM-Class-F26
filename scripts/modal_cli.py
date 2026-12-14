"""Modal CLI wrapper that honors SSL_CERT_FILE when behind an HTTPS inspection proxy."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def main() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    ca_extra = os.environ.get("SSL_CERT_FILE")
    if ca_extra and Path(ca_extra).exists():
        import certifi

        with tempfile.NamedTemporaryFile(
            "w", suffix=".pem", delete=False, encoding="utf-8"
        ) as bundle:
            bundle.write(Path(certifi.where()).read_text(encoding="utf-8"))
            bundle.write("\n")
            bundle.write(Path(ca_extra).read_text(encoding="utf-8"))
            bundle_path = bundle.name
        certifi.where = lambda: bundle_path

    from modal.__main__ import main as modal_main

    sys.argv = ["modal", *sys.argv[1:]]
    modal_main()


if __name__ == "__main__":
    main()
