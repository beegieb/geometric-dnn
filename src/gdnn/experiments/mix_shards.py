"""Build interleaved FineWeb-Edu + Python Code + FineMath GPT-2 BPE binary shards.

Creates exact ``llm.c``-compatible ``uint16`` binary shards (magic ``20240520``, 256 int32 header):
  - ``mix_train_000001.bin .. mix_train_00000K.bin`` (100M tokens/shard, interleaved 30% Prose / 35% Code / 35% Math)
  - ``val_prose.bin`` (held-out FineWeb-Edu validation tokens)
  - ``val_code.bin``  (held-out Python from ``codeparrot/codeparrot-clean`` parquet 9, disjoint from train 0..8)
  - ``val_math.bin``  (held-out Math from ``HuggingFaceTB/finemath`` ``finemath-4plus`` parquet 63, disjoint from train 0..62)

All three sources are 100% open (non-gated) on HuggingFace and tokenize cleanly with ``tiktoken``
GPT-2 BPE in ~1–2 minutes on a Colab VM.
"""

from __future__ import annotations

import json
import math
import shutil
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .fineweb_gpt import (
    HEADER_INTS,
    HF_RESOLVE_BASE,
    SHARD_MAGIC,
    _download_file,
    list_remote_shards,
    load_bin_shard,
)

CODE_PARQUET_API = "https://huggingface.co/api/datasets/codeparrot/codeparrot-clean/parquet/default/train"
MATH_PARQUET_API = "https://huggingface.co/api/datasets/HuggingFaceTB/finemath/parquet/finemath-4plus/train"
EOT_TOKEN = 50256

_WORKER_ENC = None


def _init_tiktoken_worker() -> None:
    global _WORKER_ENC
    import tiktoken

    _WORKER_ENC = tiktoken.get_encoding("gpt2")


def _encode_batch(texts: list[str]) -> np.ndarray:
    assert _WORKER_ENC is not None
    chunks: list[int] = []
    for txt in texts:
        if not txt:
            continue
        toks = _WORKER_ENC.encode_ordinary(txt)
        if toks:
            chunks.extend(toks)
            chunks.append(EOT_TOKEN)
    return np.asarray(chunks, dtype=np.uint16)


def write_bin_shard(path: Path, tokens: np.ndarray) -> Path:
    """Write ``uint16`` tokens with exact 256-int32 ``llm.c`` header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    toks = np.ascontiguousarray(tokens, dtype=np.uint16)
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0] = SHARD_MAGIC
    header[1] = 1
    header[2] = int(toks.size)
    tmp = path.with_suffix(".bin.tmp")
    with tmp.open("wb") as f:
        f.write(header.tobytes())
        f.write(toks.tobytes())
    tmp.replace(path)
    return path


def _fetch_parquet_urls(api_url: str) -> list[str]:
    req = urllib.request.Request(api_url, headers={"User-Agent": "geometric-dnn/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        urls = json.loads(resp.read().decode("utf-8"))
    if not isinstance(urls, list) or not urls:
        raise RuntimeError(f"Expected non-empty parquet URL list from {api_url}")
    return urls


def _tokenize_parquets_to_array(
    urls: list[str],
    column: str,
    target_tokens: int,
    cache_dir: Path,
    prefix: str,
    workers: int = 4,
) -> np.ndarray:
    """Download parquets one-by-one and tokenize ``column`` in parallel until ``target_tokens`` reached."""
    import pyarrow.parquet as pq

    cache_dir.mkdir(parents=True, exist_ok=True)
    collected: list[np.ndarray] = []
    total = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_tiktoken_worker) as pool:
        for idx, url in enumerate(urls):
            if total >= target_tokens:
                break
            pq_path = _download_file(url, cache_dir / f"{prefix}_{idx:03d}.parquet")
            pf = pq.ParquetFile(pq_path)
            for rg in range(pf.num_row_groups):
                if total >= target_tokens:
                    break
                tbl = pf.read_row_group(rg, columns=[column])
                texts = [t for t in tbl.column(0).to_pylist() if isinstance(t, str) and len(t) >= 40]
                if not texts:
                    continue
                # Split into balanced chunks across worker processes
                step = max(64, math.ceil(len(texts) / max(workers * 4, 1)))
                batches = [texts[i : i + step] for i in range(0, len(texts), step)]
                for arr in pool.map(_encode_batch, batches):
                    if arr.size > 0:
                        collected.append(arr)
                        total += int(arr.size)
                        if total >= target_tokens:
                            break
            # Delete raw parquet right after tokenizing to keep Colab disk clean
            pq_path.unlink(missing_ok=True)
            print(
                f"  [{prefix}] tokenized {total / 1e6:.1f}M / {target_tokens / 1e6:.1f}M tokens "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if total < target_tokens:
        raise RuntimeError(f"Only tokenized {total:,} tokens for {prefix}, needed {target_tokens:,}")
    merged = np.concatenate(collected)[:target_tokens]
    return merged


def build_interleaved_shards(
    prose_tokens: np.ndarray,
    code_tokens: np.ndarray,
    math_tokens: np.ndarray,
    out_dir: Path,
    shard_size: int = 100_000_000,
    block_len: int = 1024,
    seed: int = 2026,
) -> list[Path]:
    """Interleave Prose, Code, and Math in shuffled 1024-token blocks into binary shards."""
    rng = np.random.default_rng(seed)

    def _to_blocks(arr: np.ndarray) -> np.ndarray:
        n_blk = arr.size // block_len
        return arr[: n_blk * block_len].reshape(n_blk, block_len)

    blocks = np.concatenate([_to_blocks(prose_tokens), _to_blocks(code_tokens), _to_blocks(math_tokens)], axis=0)
    perm = rng.permutation(blocks.shape[0])
    total_tokens = int(blocks.shape[0]) * block_len
    n_shards = max(1, math.ceil(total_tokens / shard_size))
    shard_paths: list[Path] = []
    # Stream shuffled blocks per shard to avoid duplicating the full multi-GB corpus in RAM.
    blk_cursor = 0
    carry = np.empty(0, dtype=np.uint16)
    for i in range(n_shards):
        chunks = [carry] if carry.size else []
        got = int(carry.size)
        if got < shard_size and blk_cursor < perm.size:
            need_blks = math.ceil((shard_size - got) / block_len)
            sel = perm[blk_cursor : blk_cursor + need_blks]
            blk_cursor += sel.size
            part = blocks[sel].reshape(-1)
            chunks.append(part)
            got += int(part.size)
        buf = np.concatenate(chunks) if len(chunks) > 1 else (chunks[0] if chunks else np.empty(0, dtype=np.uint16))
        sl = buf[:shard_size]
        carry = buf[shard_size:]
        if sl.size < block_len * 2:
            continue
        p = write_bin_shard(out_dir / f"mix_train_{i + 1:06d}.bin", sl)
        shard_paths.append(p)
        print(f"  wrote {p.name} ({sl.size / 1e6:.1f}M mixed tokens)", flush=True)
    return shard_paths


def ensure_codemath_shards(
    data_dir: Path,
    total_tokens: int = 500_000_000,
    val_tokens_per_domain: int = 4_000_000,
    ratios: tuple[float, float, float] = (0.30, 0.35, 0.35),
    workers: int = 4,
) -> tuple[list[Path], dict[str, Path]]:
    """Ensure local interleaved train shards and separate Prose, Code, and Math val shards."""
    data_dir.mkdir(parents=True, exist_ok=True)
    val_prose = data_dir / "val_prose.bin"
    val_code = data_dir / "val_code.bin"
    val_math = data_dir / "val_math.bin"
    need_shards = max(1, math.ceil(total_tokens / 100_000_000))
    existing_train = sorted(data_dir.glob("mix_train_*.bin"))

    if val_prose.exists() and val_code.exists() and val_math.exists() and len(existing_train) >= need_shards:
        return existing_train[:need_shards], {"prose": val_prose, "code": val_code, "math": val_math}

    r_prose, r_code, r_math = ratios
    # Add 4% buffer so block rounding + shard boundaries always cover total_tokens cleanly.
    buf_total = int(total_tokens * 1.04)
    n_prose = int(buf_total * r_prose)
    n_code = int(buf_total * r_code)
    n_math = int(buf_total * r_math)

    print(
        f"Building Phase 5B Code+Math+Prose dataset ({total_tokens / 1e6:.0f}M tokens: "
        f"{r_prose * 100:.0f}% FineWeb-Edu, {r_code * 100:.0f}% CodeParrot Python, {r_math * 100:.0f}% FineMath-4+)",
        flush=True,
    )

    # 1. FineWeb-Edu Prose (pre-tokenized .bin shards — super fast!)
    fw_cache = data_dir / "_cache_fw"
    remote_train, remote_val = list_remote_shards()
    fw_val_path = _download_file(f"{HF_RESOLVE_BASE}/{remote_val[0]}", fw_cache / Path(remote_val[0]).name)
    if not val_prose.exists():
        shutil.copy2(fw_val_path, val_prose)

    need_fw = max(1, math.ceil(n_prose / 100_000_000))
    fw_chunks = []
    for name in remote_train[:need_fw]:
        p = _download_file(f"{HF_RESOLVE_BASE}/{name}", fw_cache / Path(name).name)
        fw_chunks.append(np.asarray(load_bin_shard(p), dtype=np.uint16))
    prose_arr = np.concatenate(fw_chunks)[:n_prose]

    # 2. CodeParrot Clean Python (last parquet strictly held out for val_code)
    code_urls = _fetch_parquet_urls(CODE_PARQUET_API)
    if not val_code.exists():
        vc_arr = _tokenize_parquets_to_array(
            [code_urls[-1]], "content", val_tokens_per_domain, data_dir / "_cache_code", "val_code", workers=workers
        )
        write_bin_shard(val_code, vc_arr)
    code_arr = _tokenize_parquets_to_array(
        code_urls[:-1], "content", n_code, data_dir / "_cache_code", "train_code", workers=workers
    )

    # 3. FineMath-4+ Mathematics (last parquet strictly held out for val_math)
    math_urls = _fetch_parquet_urls(MATH_PARQUET_API)
    if not val_math.exists():
        vm_arr = _tokenize_parquets_to_array(
            [math_urls[-1]], "text", val_tokens_per_domain, data_dir / "_cache_math", "val_math", workers=workers
        )
        write_bin_shard(val_math, vm_arr)
    math_arr = _tokenize_parquets_to_array(
        math_urls[:-1], "text", n_math, data_dir / "_cache_math", "train_math", workers=workers
    )

    train_paths = build_interleaved_shards(prose_arr, code_arr, math_arr, data_dir)
    # Clean raw FineWeb cache to keep disk lean
    shutil.rmtree(fw_cache, ignore_errors=True)
    return train_paths[:need_shards], {"prose": val_prose, "code": val_code, "math": val_math}
