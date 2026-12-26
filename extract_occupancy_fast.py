#!/usr/bin/env python3
"""Fast HTTP/2 connection-pooled Range extractor for all 11 cartridges' exact [40, 256] kept-channel maps."""
from __future__ import annotations

import json
import pathlib
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
META_DIR = ROOT / "meta"
OUT_DIR = ROOT / "occupancy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CARTRIDGES = [
    "math_6b_k1",
    "6b_regex_sql",
    "6b_rust_borrow",
    "6b_socratic",
    "6b_philosophy",
    "6b_creative",
    "alg_6b_math_plus_py",
    "jev_shell_0p5",
    "jev_shell_0p1",
    "jev_router_0p5",
    "jev_legal_0p5",
]

DTYPE_MAP = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I32": np.int32,
    "U32": np.uint32,
    "I16": np.int16,
    "U16": np.uint16,
    "I64": np.int64,
}


def process_cartridge(c: str) -> str:
    out_p = OUT_DIR / f"{c}_kept_ch.npy"
    if out_p.exists():
        return f"CACHED {c}"
    t0 = time.time()
    meta = json.loads((META_DIR / f"{c}.json").read_text())
    shards = meta.get("moe_shards", ["packed_moe.safetensors"])
    tensors: dict[str, np.ndarray] = {}

    with httpx.Client(
        follow_redirects=True,
        timeout=30.0,
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
    ) as client:
        for s in shards:
            init_url = f"https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX/resolve/main/cartridges/{c}/{s}"
            # Resolve redirect ONCE so all range calls hit the CDN directly!
            r0 = client.get(init_url, headers={"Range": "bytes=0-7"})
            r0.raise_for_status()
            cdn_url = str(r0.url)
            hdr_len = struct.unpack("<Q", r0.content)[0]
            r1 = client.get(cdn_url, headers={"Range": f"bytes=8-{8 + hdr_len - 1}"})
            r1.raise_for_status()
            hdr = json.loads(r1.content.decode("utf-8"))
            data_start = 8 + hdr_len

            wanted = [
                (k, v)
                for k, v in hdr.items()
                if k != "__metadata__" and (k.endswith(".remap") or k.endswith(".active"))
            ]
            if not wanted:
                continue
            wanted.sort(key=lambda kv: kv[1]["data_offsets"][0])
            groups: list[list] = []
            for k, v in wanted:
                a, b = v["data_offsets"]
                if groups and a - groups[-1][1] < 32768:
                    groups[-1][1] = max(groups[-1][1], b)
                    groups[-1][2].append((k, v))
                else:
                    groups.append([a, b, [(k, v)]])

            def _fetch(g):
                a, b, items = g
                rr = client.get(cdn_url, headers={"Range": f"bytes={data_start + a}-{data_start + b - 1}"})
                rr.raise_for_status()
                raw = rr.content
                out = []
                for k, v in items:
                    s0, s1 = v["data_offsets"]
                    arr = np.frombuffer(raw[s0 - a : s1 - a], dtype=DTYPE_MAP[v["dtype"]]).reshape(v["shape"]).copy()
                    out.append((k, arr))
                return out

            with ThreadPoolExecutor(max_workers=12) as pool:
                for chunk in pool.map(_fetch, groups):
                    for k, arr in chunk:
                        tensors[k] = arr

    kept = np.zeros((40, 256), dtype=np.int32)
    for li in range(40):
        pref = f"L{li:02d}"
        for bi in range(meta["layers"][pref]["n_buckets"]):
            rm = tensors[f"{pref}.b{bi}.remap"].astype(np.int64)
            act = tensors[f"{pref}.b{bi}.active"].astype(np.bool_)
            e_live = act.shape[0] - 1
            counts = act.sum(axis=1)
            valid = rm < e_live
            kept[li, valid] += counts[rm[valid]]
    np.save(out_p, kept)
    return f"OK {c:22s} ({time.time() - t0:4.1f}s) | sum={int(kept.sum()):7d} | <=2ch={100*(kept<=2).mean():5.1f}%"


def main() -> None:
    for c in CARTRIDGES:
        print(process_cartridge(c), flush=True)


if __name__ == "__main__":
    main()
