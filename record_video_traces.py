#!/usr/bin/env python3
"""Record exact per-token 40x8 router traces on math_6b_k1 (In-Domain Calculus vs OOD Midnight Bakery) for the 1080p Glowing Bookshelf video."""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
OCC_DIR = ROOT / "occupancy"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WEIGHTS_DIR))

from exp3_librarian import DOMAIN_CARTRIDGES, compute_shelf_scores, install_router_probe, load_domain_occupancies


def record_single_trace(
    model: Any,
    tok: Any,
    probe: Dict[str, Any],
    prompt: str,
    occupancies: Dict[str, np.ndarray],
    max_tokens: int = 160,
) -> Dict[str, Any]:
    import mlx.core as mx

    pids = tok.encode_chat([{"role": "user", "content": prompt}], reasoning_effort="low")
    lm = model.language_model
    cache = lm.make_cache()

    # 1. Prefill (captures 0-token Librarian scores across all 6 books!)
    probe["records"] = []
    probe["recording"] = True
    probe["prefill_only"] = False
    probe["mask_mode"] = "none"

    t0 = time.perf_counter()
    out = lm(mx.array([pids], dtype=mx.int32), cache=cache)
    next_tok = mx.argmax(out.logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    prefill_scores = compute_shelf_scores(probe["records"], occupancies)

    # Save last-token prefill routing [40, 8]
    prefill_inds = np.zeros((40, 8), dtype=np.int16)
    prefill_w = np.zeros((40, 8), dtype=np.float32)
    for li, inds, w in probe["records"]:
        prefill_inds[li] = inds[-1]
        prefill_w[li] = w[-1]

    # 2. Autoregressive decode — record exact [40, 8] routing at EVERY single generated token!
    step_inds: List[np.ndarray] = [prefill_inds]
    step_w: List[np.ndarray] = [prefill_w]
    gen_ids: List[int] = []
    gen_strs: List[str] = []
    stop_reason = "max_tokens"

    for step in range(max_tokens):
        tid = int(next_tok.item())
        if tid in tok.stop_ids:
            stop_reason = "eos"
            break
        gen_ids.append(tid)
        # Store cumulative decoded prefix length cleanly (avoids split multi-byte UTF-8 replacement chars)
        gen_strs.append(tok.decode(gen_ids))
        if step + 1 >= max_tokens:
            break
        probe["records"] = []
        out = lm(mx.array([[tid]], dtype=mx.int32), cache=cache)
        next_tok = mx.argmax(out.logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
        cur_i = np.zeros((40, 8), dtype=np.int16)
        cur_w = np.zeros((40, 8), dtype=np.float32)
        for li, inds, w in probe["records"]:
            cur_i[li] = inds[-1]
            cur_w[li] = w[-1]
        step_inds.append(cur_i)
        step_w.append(cur_w)

    probe["recording"] = False
    return {
        "prompt": prompt,
        "prefill_ms": round(prefill_ms, 1),
        "prefill_scores": prefill_scores,
        "stop_reason": stop_reason,
        "full_text": tok.decode(gen_ids),
        "tokens": gen_strs,
        "inds": np.stack(step_inds, axis=0),   # [T_steps, 40, 8]
        "weights": np.stack(step_w, axis=0),   # [T_steps, 40, 8]
    }


def main() -> None:
    import mlx.core as mx
    from run import load_cartridge_model

    occupancies = load_domain_occupancies()
    model, tok, _ = load_cartridge_model(WEIGHTS_DIR, WEIGHTS_DIR / "cartridges" / "math_6b_k1")
    probe = install_router_probe(model)

    prompts = {
        "in_domain_math": "Evaluate the integral from t = 0 to t = pi/2 of (4*cos(t) + 2*sin(t)) dt. End with FINAL: <number>.",
        "ood_midnight_bakery": "Write a 6-line poem about a midnight bakery.",
    }
    meta_out: Dict[str, Any] = {}
    for key, prompt in prompts.items():
        print(f"Recording token-by-token 40x8 trace for [{key}]...", flush=True)
        mtok = 400 if key == "in_domain_math" else 140
        tr = record_single_trace(model, tok, probe, prompt, occupancies, max_tokens=mtok)
        np.savez_compressed(OUT_DIR / f"trace_{key}.npz", inds=tr["inds"], weights=tr["weights"])
        meta_out[key] = {
            "prompt": tr["prompt"],
            "prefill_ms": tr["prefill_ms"],
            "prefill_scores": tr["prefill_scores"],
            "stop_reason": tr["stop_reason"],
            "n_tokens": len(tr["tokens"]),
            "tokens": tr["tokens"],
            "full_text": tr["full_text"],
        }
        print(
            f"  [{key}] stop={tr['stop_reason']} n_tok={len(tr['tokens'])} prefill={tr['prefill_ms']}ms | "
            f"math_shelf={tr['prefill_scores']['math']['mean_kept_ch']}ch floor2={100*tr['prefill_scores']['math']['floor_le2_mass']:.1f}% | "
            f"preview={tr['full_text'][:120]!r}",
            flush=True,
        )

    (OUT_DIR / "video_traces_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    del model
    mx.clear_cache()
    print("Saved video_traces_meta.json + trace_*.npz")


if __name__ == "__main__":
    main()
