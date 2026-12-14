"""CPU-only draft-vocabulary (t2d) coverage audit across public Qwen3-8B EAGLE-3 drafters.

Uses HTTP Range requests to read only the small `t2d` boolean mask (~152 KB) from each
Hugging Face checkpoint (`model.safetensors` or PyTorch zip `pytorch_model.bin`), avoiding
multi-GB downloads and requiring zero GPU compute.

Evaluates coverage of:
  - Our 12 matched English baseline outputs (results/eagle3_en_ur_samples.json)
  - Our 12 matched Urdu baseline outputs (all tokens + Arabic/Urdu-script tokens only)
  - All 80 English MT-bench baseline outputs (results/eagle3_mtbench_samples.json)

Outputs:
  - results/eagle3_vocab_audit.csv
  - results/figures/eagle3_vocab_audit.png

Usage:
  uv run --with httpx --with tokenizers --with matplotlib --with pandas scripts/audit_eagle3_vocabs.py
"""

from __future__ import annotations

import csv
import io
import json
import pickle
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import httpx
import matplotlib.pyplot as plt
import pandas as pd
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import is_arabic_script_char

RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

TARGET_MODEL = "Qwen/Qwen3-8B"
TARGET_VOCAB_SIZE = 151936

PUBLIC_DRAFTERS: tuple[tuple[str, str], ...] = (
    ("RedHatAI/Qwen3-8B-speculator.eagle3", "RedHatAI (32k)"),
    ("AngelSlim/Qwen3-8B_eagle3", "AngelSlim (32k, tested)"),
    ("Tengyunw/qwen3_8b_eagle3", "Tengyunw (32k)"),
    ("ernie-research/DCore-EAGLE3-Qwen3-8B", "ERNIE DCore (32k)"),
    ("thoughtworks/Qwen3-8B-Eagle3", "Thoughtworks (32k)"),
    ("naver-ai/EAGLE3-Qwen3-8B", "NAVER AI (32k)"),
    ("SwitchXDDD/multilingual-eagle3-qwen3-8b", "SwitchXDDD Multilingual (32k)"),
    (
        "samal92/Qwen3-8B-eagle3-multilingual-redhat-vocab",
        "samal92 Multilingual-RH (32k)",
    ),
    (
        "samal92/Qwen3-8B-eagle3-multilingual-language-vocab",
        "samal92 Multilingual-Lang (32k)",
    ),
    ("deepseek-ai/eagle3_qwen3_8b_ttt7", "DeepSeek TTT7 (full 152k)"),
)


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file backed by HTTP Range requests."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self._client = client
        self._url = url
        head = client.head(url)
        head.raise_for_status()
        self._size = int(head.headers["content-length"])
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        self._pos = max(0, min(self._size, self._pos))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            if size == 0:
                return b""
            end = min(self._size - 1, self._pos + size - 1)
        resp = self._client.get(
            self._url, headers={"Range": f"bytes={self._pos}-{end}"}
        )
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data


def _extract_t2d_from_safetensors(
    client: httpx.Client, repo_id: str, filename: str
) -> tuple[list[bool] | None, int]:
    """Read `t2d` bool tensor (or detect full lm_head vocab) via HTTP Range requests."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    h8 = client.get(url, headers={"Range": "bytes=0-7"}).content
    header_len = struct.unpack("<Q", h8)[0]
    header = json.loads(
        client.get(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"}).content
    )
    data_start = 8 + header_len

    for key in ("t2d", "model.t2d"):
        if key in header:
            info = header[key]
            start, end = info["data_offsets"]
            raw = client.get(
                url,
                headers={"Range": f"bytes={data_start + start}-{data_start + end - 1}"},
            ).content
            mask = [b != 0 for b in raw]
            return mask, sum(mask)

    lm_head = header.get("lm_head.weight")
    if lm_head and lm_head["shape"][0] == TARGET_VOCAB_SIZE:
        return None, TARGET_VOCAB_SIZE
    raise RuntimeError(f"Could not find t2d or full lm_head in {repo_id}/{filename}")


def _extract_t2d_from_pytorch_bin(
    client: httpx.Client, repo_id: str, filename: str
) -> tuple[list[bool] | None, int]:
    """Read `t2d` bool tensor from a zip-format PyTorch .bin without downloading weights."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    range_file = HttpRangeFile(client, url)
    with zipfile.ZipFile(range_file) as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name.rsplit("data.pkl", 1)[0]
        pkl_bytes = zf.read(pkl_name)

        class _TensorRef:
            def __init__(self, storage_key: str, dtype: str, shape: tuple[int, ...]):
                self.storage_key = storage_key
                self.dtype = dtype
                self.shape = shape

        def _rebuild_tensor(storage: Any, offset: int, size: tuple[int, ...], *_a: Any):
            _ = offset
            return _TensorRef(storage[0], storage[1], tuple(size))

        class _StubUnpickler(pickle.Unpickler):
            def persistent_load(self, pid: Any) -> Any:
                # ('storage', <class>, key, location, numel)
                dtype_name = getattr(pid[1], "__name__", str(pid[1]))
                return (str(pid[2]), dtype_name)

            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and name.startswith("_rebuild_tensor"):
                    return _rebuild_tensor
                if module == "collections" and name == "OrderedDict":
                    from collections import OrderedDict

                    return OrderedDict
                return type(name, (), {})

        state = _StubUnpickler(io.BytesIO(pkl_bytes)).load()
        t2d_ref = state.get("t2d")
        if t2d_ref is None:
            for k, v in state.items():
                if k.endswith(".t2d"):
                    t2d_ref = v
                    break
        if t2d_ref is None:
            lm_ref = state.get("lm_head.weight")
            if lm_ref is not None and lm_ref.shape[0] == TARGET_VOCAB_SIZE:
                return None, TARGET_VOCAB_SIZE
            raise RuntimeError(f"No t2d tensor found in {repo_id}/{filename}")

        raw = zf.read(f"{prefix}data/{t2d_ref.storage_key}")
        mask = [b != 0 for b in raw]
        return mask, sum(mask)


def _load_qwen3_tokenizer(client: httpx.Client) -> Tokenizer:
    cache_path = Path("/tmp/qwen3_8b_tokenizer.json")
    if not cache_path.exists():
        resp = client.get(
            f"https://huggingface.co/{TARGET_MODEL}/resolve/main/tokenizer.json"
        )
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)
    return Tokenizer.from_file(str(cache_path))


def _load_baseline_texts(path: Path, language: str) -> list[str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        r["text"]
        for r in rows
        if r.get("condition") == "baseline"
        and r.get("language") == language
        and r.get("text")
    ]


def _coverage(token_ids: list[int], mask: list[bool] | None) -> float:
    if not token_ids:
        return 0.0
    if mask is None:
        return 1.0
    covered = sum(1 for tid in token_ids if 0 <= tid < len(mask) and mask[tid])
    return covered / len(token_ids)


def _plot_audit(df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )

    ordered = df.iloc[::-1].reset_index(drop=True)
    y = list(range(len(ordered)))
    h = 0.26

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    b_en = ax.barh(
        [p + h for p in y],
        ordered["en_token_coverage"] * 100.0,
        height=h,
        color="#1f77b4",
        label="English outputs (12 prompts)",
        alpha=0.9,
    )
    b_ur = ax.barh(
        y,
        ordered["ur_token_coverage"] * 100.0,
        height=h,
        color="#d95f02",
        label="Urdu outputs — all tokens",
        alpha=0.9,
    )
    b_ur_script = ax.barh(
        [p - h for p in y],
        ordered["ur_arabic_script_coverage"] * 100.0,
        height=h,
        color="#e7298a",
        label="Urdu outputs — Arabic/Urdu script tokens only",
        alpha=0.85,
    )

    for bars, col in (
        (b_en, "#1f77b4"),
        (b_ur, "#d95f02"),
        (b_ur_script, "#e7298a"),
    ):
        for bar in bars:
            w = bar.get_width()
            ax.annotate(
                f"{w:.1f}%",
                (w, bar.get_y() + bar.get_height() / 2),
                textcoords="offset points",
                xytext=(4, 0),
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=col,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(ordered["label"])
    ax.set_xlim(0, 114)
    ax.set_xlabel("Output Token Coverage in Draft Head Vocabulary (%)")
    ax.set_title(
        "Draft-Vocabulary (t2d) Coverage Across Public Qwen3-8B EAGLE-3 Drafters"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=9.2)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        tok = _load_qwen3_tokenizer(client)

        en_texts = _load_baseline_texts(RESULTS_DIR / "eagle3_en_ur_samples.json", "en")
        ur_texts = _load_baseline_texts(RESULTS_DIR / "eagle3_en_ur_samples.json", "ur")
        mt_texts = _load_baseline_texts(
            RESULTS_DIR / "eagle3_mtbench_samples.json", "en"
        )

        en_ids = [tid for t in en_texts for tid in tok.encode(t).ids]
        ur_ids = [tid for t in ur_texts for tid in tok.encode(t).ids]
        mt_ids = [tid for t in mt_texts for tid in tok.encode(t).ids]

        # Separate Urdu tokens that actually contain Arabic/Urdu script characters
        # from shared ASCII spaces, digits, and punctuation.
        ur_script_ids = [
            tid
            for tid in ur_ids
            if any(is_arabic_script_char(ch) for ch in tok.decode([tid]))
        ]
        ur_unique_ids = sorted(set(ur_ids))
        en_unique_ids = sorted(set(en_ids))

        print(
            f"Token pools: EN={len(en_ids)} ({len(en_unique_ids)} unique), "
            f"UR={len(ur_ids)} ({len(ur_unique_ids)} unique, "
            f"{len(ur_script_ids)} Arabic-script tokens), MT-bench={len(mt_ids)}"
        )

        rows: list[dict[str, Any]] = []
        for repo_id, label in PUBLIC_DRAFTERS:
            info = client.get(f"https://huggingface.co/api/models/{repo_id}").json()
            downloads = int(info.get("downloads", 0))
            files = [s["rfilename"] for s in info.get("siblings", [])]
            st_files = [f for f in files if f.endswith(".safetensors")]
            bin_files = [f for f in files if f.endswith(".bin")]

            if st_files:
                mask, draft_vocab_size = _extract_t2d_from_safetensors(
                    client, repo_id, st_files[0]
                )
            elif bin_files:
                mask, draft_vocab_size = _extract_t2d_from_pytorch_bin(
                    client, repo_id, bin_files[0]
                )
            else:
                raise RuntimeError(f"No weights found for {repo_id}")

            en_cov = _coverage(en_ids, mask)
            ur_cov = _coverage(ur_ids, mask)
            ur_script_cov = _coverage(ur_script_ids, mask)
            mt_cov = _coverage(mt_ids, mask)
            ur_uniq_cov = _coverage(ur_unique_ids, mask)

            row = {
                "repo_id": repo_id,
                "label": label,
                "downloads_30d": downloads,
                "draft_vocab_size": draft_vocab_size,
                "uses_t2d_pruning": mask is not None,
                "en_token_coverage": round(en_cov, 4),
                "mtbench_token_coverage": round(mt_cov, 4),
                "ur_token_coverage": round(ur_cov, 4),
                "ur_arabic_script_coverage": round(ur_script_cov, 4),
                "ur_unique_type_coverage": round(ur_uniq_cov, 4),
            }
            rows.append(row)
            print(
                f"{repo_id:<52} | vocab={draft_vocab_size:6d} | "
                f"EN={en_cov * 100:5.1f}% | MT={mt_cov * 100:5.1f}% | "
                f"UR_all={ur_cov * 100:5.1f}% | UR_script={ur_script_cov * 100:5.1f}%"
            )

    csv_path = RESULTS_DIR / "eagle3_vocab_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _plot_audit(pd.DataFrame(rows), FIG_DIR / "eagle3_vocab_audit.png")
    print(f"\nSaved {csv_path} and {FIG_DIR / 'eagle3_vocab_audit.png'}")


if __name__ == "__main__":
    main()
