#!/usr/bin/env python3
"""Part 2b: Real-benchmark stress-test of 1-trace Math (math_6b_k1) on stratified MATH-500 + native 4B comparison."""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CALE_REPO = pathlib.Path(os.environ.get("CALE_REPO", str(ROOT.parent / "cale-ref")))
sys.path.insert(0, str(WEIGHTS_DIR))
sys.path.insert(0, str(CALE_REPO / "labs" / "decomposition"))

from hyperlab.smorgasbord.eval_suites import MATH_24, extract_final_reply, grade_math_item, is_clean_completion


def _normalize_math_ans(s: str) -> str:
    s = s.strip()
    for tok in ("\\$", "$", "\\,", "\\;", "\\!", "\\quad", "\\ ", " ", "\\left", "\\right", ","):
        s = s.replace(tok, "")
    # Strip leading variable assignments like 'k=1' or set membership 'x\in[-2,7]' symmetrically
    s = re.sub(r"^[a-zA-Z](?:=|\\in)", "", s)
    # Convert \dfrac / \tfrac -> \frac
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Simple \frac{a}{b} -> a/b
    m = re.fullmatch(r"([+-]?)\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        s = f"{m.group(1)}{m.group(2)}/{m.group(3)}"
    return s.strip(".` ").lower()


def _as_float(s: str) -> Optional[float]:
    s = _normalize_math_ans(s)
    if "/" in s:
        p = s.split("/")
        if len(p) == 2:
            try:
                num, den = float(p[0]), float(p[1])
                return num / den if abs(den) > 1e-12 else None
            except ValueError:
                return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i]
            depth -= 1
    return None


def grade_math500(gold: str, text: str) -> Dict[str, Any]:
    final = extract_final_reply(text)
    pred = extract_boxed(final)
    if pred is None:
        m = re.findall(r"FINAL\s*:\s*([^\n]+)", final, flags=re.IGNORECASE)
        pred = m[-1].strip() if m else None
    if pred is None:
        # Fallback: last boxed inside full text
        pred = extract_boxed(text)
    if pred is None:
        return {"passed": False, "pred": None, "gold": gold}
    gn, pn = _normalize_math_ans(gold), _normalize_math_ans(pred)
    if gn == pn:
        return {"passed": True, "pred": pred, "gold": gold}
    gf, pf = _as_float(gn), _as_float(pn)
    if gf is not None and pf is not None and math.isclose(gf, pf, rel_tol=1e-5, abs_tol=1e-5):
        return {"passed": True, "pred": pred, "gold": gold}
    return {"passed": False, "pred": pred, "gold": gold}


def load_stratified_math500(per_level: int = 10, seed: int = 42) -> List[Dict[str, Any]]:
    from datasets import load_dataset
    import random

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lvl: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in ds:
        by_lvl[int(row["level"])].append(dict(row))
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    for lvl in sorted(by_lvl.keys()):
        pool = list(by_lvl[lvl])
        rng.shuffle(pool)
        items.extend(pool[:per_level])
    return items


def main() -> None:
    import argparse
    import gc
    import mlx.core as mx
    from run import generate_reply, load_cartridge_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=6, help="Problems per MATH-500 level (6 -> 30 problems)")
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--native-model", default="mlx-community/Qwen3-4B-4bit", help="Native 4B MLX model to compare against")
    ap.add_argument("--native-thinking", action="store_true", help="Enable Qwen3 thinking mode (default: False for matched 640-token budget)")
    ap.add_argument("--skip-native", action="store_true")
    args = ap.parse_args()

    # Cap Metal cache on 16 GB Apple Silicon so sequential problems never accumulate KV buffers
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(1024 * 1024 * 1024)

    m500 = load_stratified_math500(per_level=args.per_level, seed=42)
    print(f"Loaded {len(m500)} stratified MATH-500 problems ({args.per_level}/level across Levels 1-5)", flush=True)

    # 1. Evaluate Shonu's math_6b_k1 on Shonu's MATH_24 (repro anchor) + stratified MATH-500
    math_dir = WEIGHTS_DIR / "cartridges" / "math_6b_k1"
    model, tok, _ = load_cartridge_model(WEIGHTS_DIR, math_dir)

    print("\n=== 1a. math_6b_k1 REPRO ANCHOR ON SHONU MATH_24 ===", flush=True)
    m24_rows = []
    for it in MATH_24:
        pids = tok.encode_chat([{"role": "user", "content": it["prompt"]}], reasoning_effort="low")
        gids, st = generate_reply(model, tok, pids, max_tokens=args.max_tokens, temp=0.0, stream=False)
        txt = tok.decode(gids)
        clean = is_clean_completion({"stop_reason": st["stop_reason"], "text": txt})
        gm = grade_math_item(it, txt)
        m24_rows.append({
            "id": it["id"], "clean": clean, "raw_pass": gm["passed"], "strict_pass": bool(gm["passed"] and clean),
            "gen_tokens": st["generated_tokens"], "tok_s": st["decode_tok_s"],
        })
        mx.clear_cache()
    print(
        f"  math_6b_k1 on MATH_24: strict={sum(r['strict_pass'] for r in m24_rows)}/24 "
        f"({100*np.mean([r['strict_pass'] for r in m24_rows]):.1f}%) | "
        f"raw={sum(r['raw_pass'] for r in m24_rows)}/24 | loops={sum(not r['clean'] for r in m24_rows)}/24",
        flush=True,
    )

    print(f"\n=== 1b. math_6b_k1 ON STRATIFIED MATH-500 (n={len(m500)}, max_tokens={args.max_tokens}) ===", flush=True)
    m500_rows = []
    for idx, row in enumerate(m500):
        prompt = f"{row['problem']}\nPut your final answer in \\boxed{{}}."
        pids = tok.encode_chat([{"role": "user", "content": prompt}], reasoning_effort="low")
        gids, st = generate_reply(model, tok, pids, max_tokens=args.max_tokens, temp=0.0, stream=False)
        txt = tok.decode(gids)
        clean = is_clean_completion({"stop_reason": st["stop_reason"], "text": txt})
        gm = grade_math500(row["answer"], txt)
        m500_rows.append({
            "idx": idx, "level": int(row["level"]), "subject": row["subject"],
            "clean": clean, "raw_pass": gm["passed"], "strict_pass": bool(gm["passed"] and clean),
            "pred": gm["pred"], "gold": row["answer"], "gen_tokens": st["generated_tokens"], "tok_s": st["decode_tok_s"],
        })
        mx.clear_cache()
        if (idx + 1) % 6 == 0:
            gc.collect()
            print(f"  progress {idx+1}/{len(m500)} | strict_so_far={sum(r['strict_pass'] for r in m500_rows)}/{idx+1} | raw={sum(r['raw_pass'] for r in m500_rows)}/{idx+1} | loops={sum(not r['clean'] for r in m500_rows)}/{idx+1}", flush=True)

    del model
    gc.collect()
    mx.clear_cache()

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_lvl = {}
        for lvl in sorted({r["level"] for r in rows}):
            sub = [r for r in rows if r["level"] == lvl]
            by_lvl[f"L{lvl}"] = {
                "n": len(sub),
                "strict_acc": round(float(np.mean([r["strict_pass"] for r in sub])), 4),
                "raw_acc": round(float(np.mean([r["raw_pass"] for r in sub])), 4),
                "loop_rate": round(float(np.mean([not r["clean"] for r in sub])), 4),
            }
        return {
            "n": len(rows),
            "strict_acc": round(float(np.mean([r["strict_pass"] for r in rows])), 4),
            "raw_acc": round(float(np.mean([r["raw_pass"] for r in rows])), 4),
            "loop_rate": round(float(np.mean([not r["clean"] for r in rows])), 4),
            "mean_tokens": round(float(np.mean([r["gen_tokens"] for r in rows])), 1),
            "median_tok_s": round(float(np.median([r["tok_s"] for r in rows])), 1),
            "by_level": by_lvl,
        }

    out: Dict[str, Any] = {
        "math_6b_k1_on_math24": {
            "strict_acc": round(float(np.mean([r["strict_pass"] for r in m24_rows])), 4),
            "raw_acc": round(float(np.mean([r["raw_pass"] for r in m24_rows])), 4),
            "loop_rate": round(float(np.mean([not r["clean"] for r in m24_rows])), 4),
            "median_tok_s": round(float(np.median([r["tok_s"] for r in m24_rows])), 1),
        },
        "math_6b_k1_on_math500": _agg(m500_rows),
        "math_6b_k1_rows": m500_rows,
    }
    print("  math_6b_k1 MATH-500 summary:", json.dumps(out["math_6b_k1_on_math500"], indent=2))
    out_p = OUT_DIR / "exp4_math500_vs_native.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2. Native 4B MLX comparison on the EXACT same MATH_24 + MATH-500 subset!
    if not args.skip_native:
        from mlx_lm import generate as lm_generate, load as lm_load
        from mlx_lm.sample_utils import make_sampler

        print(f"\n=== 2. NATIVE 4B COMPARISON: {args.native_model} ===", flush=True)
        n_model, n_tok = lm_load(args.native_model)
        sampler = make_sampler(temp=0.0)

        def _gen_native(user_prompt: str) -> tuple[str, int, float]:
            msgs = [{"role": "user", "content": user_prompt}]
            try:
                p_str = n_tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.native_thinking
                )
            except TypeError:
                p_str = n_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            t0 = time.perf_counter()
            txt = lm_generate(n_model, n_tok, prompt=p_str, max_tokens=args.max_tokens, sampler=sampler, verbose=False)
            dt = max(time.perf_counter() - t0, 1e-6)
            ntok = len(n_tok.encode(txt))
            return txt, ntok, ntok / dt

        n_m24 = []
        for it in MATH_24:
            txt, ntok, tps = _gen_native(it["prompt"])
            clean = ("</think>" in txt) or ("<think>" not in txt)
            clean = clean and (ntok < args.max_tokens - 2)
            gm = grade_math_item(it, txt)
            n_m24.append({"strict_pass": bool(gm["passed"] and clean), "raw_pass": gm["passed"], "clean": clean, "tok_s": tps})

        n_m500 = []
        for idx, row in enumerate(m500):
            prompt = f"{row['problem']}\nPut your final answer in \\boxed{{}}."
            txt, ntok, tps = _gen_native(prompt)
            clean = (("</think>" in txt) or ("<think>" not in txt)) and (ntok < args.max_tokens - 2)
            gm = grade_math500(row["answer"], txt)
            n_m500.append({
                "idx": idx, "level": int(row["level"]), "subject": row["subject"],
                "clean": clean, "raw_pass": gm["passed"], "strict_pass": bool(gm["passed"] and clean),
                "pred": gm["pred"], "gold": row["answer"], "gen_tokens": ntok, "tok_s": round(tps, 1),
            })
        out["native_model"] = args.native_model
        out["native_on_math24"] = {
            "strict_acc": round(float(np.mean([r["strict_pass"] for r in n_m24])), 4),
            "raw_acc": round(float(np.mean([r["raw_pass"] for r in n_m24])), 4),
            "loop_rate": round(float(np.mean([not r["clean"] for r in n_m24])), 4),
            "median_tok_s": round(float(np.median([r["tok_s"] for r in n_m24])), 1),
        }
        out["native_on_math500"] = _agg(n_m500)
        print("  Native 4B MATH-24:", json.dumps(out["native_on_math24"]))
        print("  Native 4B MATH-500:", json.dumps(out["native_on_math500"], indent=2))

    out_p = OUT_DIR / "exp4_math500_vs_native.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
