#!/usr/bin/env python3
"""Part 1 ('The Librarian'): 0-token Shelf-Fill OOD/Loop predictor, zero-training 20KB auto-router, and router-masking loop rescue."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
OCC_DIR = ROOT / "occupancy"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CALE_REPO = pathlib.Path(os.environ.get("CALE_REPO", str(ROOT.parent / "cale-ref")))
sys.path.insert(0, str(WEIGHTS_DIR))
sys.path.insert(0, str(CALE_REPO / "labs" / "decomposition"))

from hyperlab.smorgasbord.eval_suites import (
    CREATIVE_16,
    MATH_24,
    PHILOSOPHY_16,
    REGEX_SQL_24,
    RUST_BORROW_16,
    SOCRATIC_16,
    grade_math_item,
    is_clean_completion,
)
from hyperlab.smorgasbord.jev_eval import binary_auroc_np

DOMAIN_CARTRIDGES = {
    "math": "math_6b_k1",
    "regex_sql": "6b_regex_sql",
    "rust_borrow": "6b_rust_borrow",
    "socratic": "6b_socratic",
    "philosophy": "6b_philosophy",
    "creative": "6b_creative",
}


def load_domain_occupancies() -> Dict[str, np.ndarray]:
    out = {}
    for dom, cname in DOMAIN_CARTRIDGES.items():
        p = OCC_DIR / f"{cname}_kept_ch.npy"
        if p.exists():
            out[dom] = np.load(p).astype(np.float32)  # [40, 256]
    return out


def install_router_probe(model: Any) -> Dict[str, Any]:
    """Wrap HyperSinkMLPBlock._route on all 40 layers to log router mass AND optionally mask empty-floor experts."""
    import mlx.core as mx

    state: Dict[str, Any] = {
        "recording": False,
        "prefill_only": True,
        "records": [],            # list of (layer_idx, inds_np [T, K], weights_np [T, K])
        "mask_mode": "none",      # "none" | "renorm_live" | "sink_topk_live"
        "live_by_layer": None,    # list of 40 mx.array bool [256]
    }
    net = model.language_model

    for li, layer in enumerate(net.layers):
        blk = layer.mlp
        orig_route = blk._route

        def _make_wrapped(layer_idx: int, base_fn, block_ref):
            def _wrapped(x):
                mask_mode = state["mask_mode"]
                if mask_mode == "none":
                    inds, scores = base_fn(x)
                else:
                    # Custom inference-time router intervention away from empty-floor experts!
                    logits = block_ref.gate(x).astype(mx.float32)
                    p_full = mx.softmax(logits, axis=-1, precise=True)
                    k_t = block_ref.top_k_teacher
                    live_m = state["live_by_layer"][layer_idx]  # bool [256]
                    if mask_mode == "renorm_live":
                        t_inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
                        t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
                        t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
                        t_w = (t_p / t_sum) if block_ref.norm_topk_prob else t_p
                        is_live = live_m[t_inds]
                        w_live = mx.where(is_live, t_w, 0.0)
                        s_sum = w_live.sum(axis=-1, keepdims=True)
                        # If all top-k were empty-floor, fall back to original t_w so residual doesn't vanish
                        scores = mx.where(s_sum > 1e-8, w_live / mx.maximum(s_sum, 1e-8), t_w)
                        inds = t_inds.astype(mx.uint32)
                    elif mask_mode == "sink_topk_live":
                        # Restrict top-k selection strictly to populated experts!
                        p_masked = mx.where(live_m, p_full, -1.0)
                        t_inds = mx.argpartition(p_masked, kth=-k_t, axis=-1)[..., -k_t:]
                        t_p = mx.take_along_axis(mx.maximum(p_masked, 0.0), t_inds, axis=-1)
                        t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
                        scores = (t_p / t_sum) if block_ref.norm_topk_prob else t_p
                        inds = t_inds.astype(mx.uint32)
                    else:
                        inds, scores = base_fn(x)

                if state["recording"]:
                    n_tok = int(x.shape[1]) if x.ndim >= 3 else int(x.shape[0])
                    if (not state["prefill_only"]) or n_tok > 1:
                        mx.eval(inds, scores)
                        state["records"].append(
                            (
                                layer_idx,
                                np.asarray(inds, dtype=np.int32).reshape(-1, inds.shape[-1]),
                                np.asarray(scores, dtype=np.float32).reshape(-1, scores.shape[-1]),
                            )
                        )
                return inds, scores

            return _wrapped

        blk._route = _make_wrapped(li, orig_route, blk)

    return state


def compute_shelf_scores(
    records: List[Tuple[int, np.ndarray, np.ndarray]],
    occupancies: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute exact Shelf-Fill Score & empty-floor mass for EVERY cartridge from one prefill trace."""
    out: Dict[str, Dict[str, float]] = {}
    for dom, kept in occupancies.items():
        per_layer_fill = []
        per_layer_floor2 = []
        per_layer_floor8 = []
        late_fill = []
        for li, inds, weights in records:
            ch = kept[li][inds]  # [T, K]
            fill = (weights * ch).sum(axis=-1)  # expected kept channels per token (out of 512)
            fl2 = (weights * (ch <= 2)).sum(axis=-1)
            fl8 = (weights * (ch <= 8)).sum(axis=-1)
            per_layer_fill.append(float(fill.mean()))
            per_layer_floor2.append(float(fl2.mean()))
            per_layer_floor8.append(float(fl8.mean()))
            if li >= 12:
                late_fill.append(float(fill.mean()))
        out[dom] = {
            "mean_kept_ch": round(float(np.mean(per_layer_fill)), 2),
            "late_L12_39_kept_ch": round(float(np.mean(late_fill)) if late_fill else 0.0, 2),
            "floor_le2_mass": round(float(np.mean(per_layer_floor2)), 4),
            "floor_le8_mass": round(float(np.mean(per_layer_floor8)), 4),
        }
    return out


def build_domain_prompt_bank() -> List[Dict[str, Any]]:
    bank: List[Dict[str, Any]] = []
    for it in MATH_24[:16]:
        bank.append({"domain": "math", "id": it["id"], "prompt": it["prompt"], "item": it})
    for it in REGEX_SQL_24[:16]:
        bank.append({"domain": "regex_sql", "id": it["id"], "prompt": it["prompt"], "item": it})
    for it in RUST_BORROW_16[:12]:
        bank.append({"domain": "rust_borrow", "id": it["id"], "prompt": it["prompt"], "item": it})
    for it in SOCRATIC_16[:12]:
        bank.append({"domain": "socratic", "id": it["id"], "prompt": it["prompt"], "item": it})
    for it in PHILOSOPHY_16[:12]:
        bank.append({"domain": "philosophy", "id": it["id"], "prompt": it["prompt"], "item": it})
    for it in CREATIVE_16[:12]:
        bank.append({"domain": "creative", "id": it["id"], "prompt": it["prompt"], "item": it})
    return bank


def main() -> None:
    from run import generate_reply, load_cartridge_model
    import mlx.core as mx

    occupancies = load_domain_occupancies()
    print(f"Loaded {len(occupancies)} domain occupancy maps (20 KB each): {list(occupancies.keys())}")
    bank = build_domain_prompt_bank()

    # Load math_6b_k1 once — frozen router weights are IDENTICAL across all cartridges!
    math_dir = WEIGHTS_DIR / "cartridges" / "math_6b_k1"
    model, tok, _ = load_cartridge_model(WEIGHTS_DIR, math_dir)
    probe = install_router_probe(model)

    # ------------------------------------------------------------------
    # Exp 3a & 3b: 0-Token Prefill Shelf-Fill across ALL 80 prompts (6 domains)
    # ------------------------------------------------------------------
    print(f"\n=== EXP 3a/3b: 0-TOKEN PREFILL SHELF-FILL ON {len(bank)} PROMPTS ===", flush=True)
    prefill_rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(bank):
        pids = tok.encode_chat([{"role": "user", "content": entry["prompt"]}], reasoning_effort="low")
        probe["records"] = []
        probe["recording"] = True
        probe["prefill_only"] = True
        t0 = time.perf_counter()
        out = model.language_model(mx.array([pids], dtype=mx.int32))
        mx.eval(out.logits[:, -1, :1])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        probe["recording"] = False
        scores = compute_shelf_scores(probe["records"], occupancies)
        prefill_rows.append({
            "domain": entry["domain"],
            "id": entry["id"],
            "prefill_ms": round(dt_ms, 1),
            "scores": scores,
        })

    # Compute 0-token OOD detection AUROC for math_6b_k1 (math vs non-math)
    y_math = np.array([1 if r["domain"] == "math" else 0 for r in prefill_rows])
    s_math_fill = np.array([r["scores"]["math"]["mean_kept_ch"] for r in prefill_rows])
    s_math_late = np.array([r["scores"]["math"]["late_L12_39_kept_ch"] for r in prefill_rows])
    s_math_floor = np.array([-r["scores"]["math"]["floor_le2_mass"] for r in prefill_rows])
    ood_auroc_math = {
        "mean_kept_ch_auroc": round(binary_auroc_np(y_math, s_math_fill), 4),
        "late_L12_39_kept_ch_auroc": round(binary_auroc_np(y_math, s_math_late), 4),
        "neg_floor_le2_mass_auroc": round(binary_auroc_np(y_math, s_math_floor), 4),
        "in_domain_mean_ch": round(float(s_math_fill[y_math == 1].mean()), 2),
        "ood_mean_ch": round(float(s_math_fill[y_math == 0].mean()), 2),
        "in_domain_floor2_mass": round(float((-s_math_floor[y_math == 1]).mean()), 4),
        "ood_floor2_mass": round(float((-s_math_floor[y_math == 0]).mean()), 4),
    }
    print("  math_6b_k1 0-token OOD AUROC:", json.dumps(ood_auroc_math))

    # Exp 3b: Zero-Training 6-Way "Librarian" Auto-Router using ONLY the 20 KB occupancy tables!
    dom_list = list(occupancies.keys())
    raw_mat = np.array([[r["scores"][d]["mean_kept_ch"] for d in dom_list] for r in prefill_rows])
    late_mat = np.array([[r["scores"][d]["late_L12_39_kept_ch"] for d in dom_list] for r in prefill_rows])
    # 1. Static budget normalization (zero calibration prompts; normalizes by each cartridge's own mean kept_ch)
    static_means = np.array([float(occupancies[d].mean()) for d in dom_list])[None, :]
    norm_static = raw_mat / np.maximum(static_means, 1e-8)
    # 2. Strict stratified 5-fold out-of-fold z-score (zero eval-set leakage!)
    gold_dom_idx = np.array([dom_list.index(r["domain"]) for r in prefill_rows])
    oof_preds_all = np.zeros(len(prefill_rows), dtype=np.int64)
    oof_preds_late = np.zeros(len(prefill_rows), dtype=np.int64)
    for fold in range(5):
        te_mask = np.zeros(len(prefill_rows), dtype=bool)
        for di in range(len(dom_list)):
            d_idxs = np.where(gold_dom_idx == di)[0]
            te_mask[d_idxs[fold::5]] = True
        tr_mask = ~te_mask
        mu_a = raw_mat[tr_mask].mean(axis=0, keepdims=True)
        sd_a = np.maximum(raw_mat[tr_mask].std(axis=0, keepdims=True), 1e-8)
        oof_preds_all[te_mask] = np.argmax((raw_mat[te_mask] - mu_a) / sd_a, axis=1)
        mu_l = late_mat[tr_mask].mean(axis=0, keepdims=True)
        sd_l = np.maximum(late_mat[tr_mask].std(axis=0, keepdims=True), 1e-8)
        oof_preds_late[te_mask] = np.argmax((late_mat[te_mask] - mu_l) / sd_l, axis=1)
    # 3. Transductive batch z-score (unlabeled eval batch column standardization)
    z_raw = (raw_mat - raw_mat.mean(axis=0, keepdims=True)) / np.maximum(raw_mat.std(axis=0, keepdims=True), 1e-8)
    z_late = (late_mat - late_mat.mean(axis=0, keepdims=True)) / np.maximum(late_mat.std(axis=0, keepdims=True), 1e-8)

    acc_raw = float((np.argmax(raw_mat, axis=1) == gold_dom_idx).mean())
    acc_static = float((np.argmax(norm_static, axis=1) == gold_dom_idx).mean())
    acc_cv5_all = float((oof_preds_all == gold_dom_idx).mean())
    acc_cv5_late = float((oof_preds_late == gold_dom_idx).mean())
    acc_z_raw = float((np.argmax(z_raw, axis=1) == gold_dom_idx).mean())
    acc_z_late = float((np.argmax(z_late, axis=1) == gold_dom_idx).mean())
    per_dom_router = {}
    for di, d in enumerate(dom_list):
        m = gold_dom_idx == di
        per_dom_router[d] = round(float((oof_preds_all[m] == di).mean()), 4)
    # Per-cartridge one-vs-rest OOD AUROC across ALL 6 domains!
    per_dom_ood_auroc = {}
    for di, d in enumerate(dom_list):
        yb = (gold_dom_idx == di).astype(np.int64)
        per_dom_ood_auroc[d] = round(binary_auroc_np(yb, late_mat[:, di]), 4)
    print(
        f"  6-way Librarian Auto-Router (20KB/book, 0 params): raw={100*acc_raw:.1f}% | static_norm={100*acc_static:.1f}% "
        f"| cv5_z_all={100*acc_cv5_all:.1f}% | cv5_z_late={100*acc_cv5_late:.1f}% | batch_z_all={100*acc_z_raw:.1f}% (chance=16.7%)"
    )
    print("  Per-domain 1-vs-rest 0-token OOD AUROC:", json.dumps(per_dom_ood_auroc))

    # ------------------------------------------------------------------
    # Exp 3a (Part 2) & 3c: Actual Generation Loop Prediction + Router Masking Loop Rescue on math_6b_k1!
    # ------------------------------------------------------------------
    # Use 12 in-domain math prompts + 12 OOD prompts (4 creative, 4 philosophy, 4 regex_sql)
    eval_subset = (
        [{"domain": "math", "id": it["id"], "prompt": it["prompt"], "item": it} for it in MATH_24[:12]]
        + [{"domain": "creative", "id": it["id"], "prompt": it["prompt"], "item": it} for it in CREATIVE_16[:4]]
        + [{"domain": "philosophy", "id": it["id"], "prompt": it["prompt"], "item": it} for it in PHILOSOPHY_16[:4]]
        + [{"domain": "regex_sql", "id": it["id"], "prompt": it["prompt"], "item": it} for it in REGEX_SQL_24[:4]]
    )
    math_kept = occupancies["math"]  # [40, 256]

    def run_gen_mode(mode_name: str, mask_mode: str, thr: int = 0) -> Dict[str, Any]:
        probe["mask_mode"] = mask_mode
        if mask_mode != "none":
            # Build per-layer live mask of experts with kept_ch > thr (guarantee at least top-8 per layer!)
            masks = []
            for li in range(40):
                m = math_kept[li] > thr
                if int(m.sum()) < 8:
                    top8 = np.argsort(math_kept[li])[-8:]
                    m = np.zeros(256, dtype=bool)
                    m[top8] = True
                masks.append(mx.array(m))
            probe["live_by_layer"] = masks
        else:
            probe["live_by_layer"] = None

        rows_out = []
        for entry in eval_subset:
            pids = tok.encode_chat([{"role": "user", "content": entry["prompt"]}], reasoning_effort="low")
            probe["records"] = []
            probe["recording"] = (mask_mode == "none")
            probe["prefill_only"] = True
            gids, stats = generate_reply(model, tok, pids, max_tokens=320, temp=0.0, stream=False)
            probe["recording"] = False
            txt = tok.decode(gids)
            clean = is_clean_completion({"stop_reason": stats["stop_reason"], "text": txt})
            looped = not clean
            math_ok = None
            if entry["domain"] == "math":
                gm = grade_math_item(entry["item"], txt)
                math_ok = bool(gm["passed"] and clean)
            sf = compute_shelf_scores(probe["records"], {"math": math_kept})["math"] if probe["records"] else None
            rows_out.append({
                "domain": entry["domain"],
                "id": entry["id"],
                "stop_reason": stats["stop_reason"],
                "gen_tokens": stats["generated_tokens"],
                "clean_eos": clean,
                "looped": looped,
                "math_strict_ok": math_ok,
                "shelf_fill": sf,
                "preview": txt[:300],
            })

        in_dom = [r for r in rows_out if r["domain"] == "math"]
        ood = [r for r in rows_out if r["domain"] != "math"]
        summary = {
            "mode": mode_name,
            "mask_mode": mask_mode,
            "threshold_ch": thr,
            "math_strict_acc": round(sum(1 for r in in_dom if r["math_strict_ok"]) / len(in_dom), 4),
            "math_loop_rate": round(sum(1 for r in in_dom if r["looped"]) / len(in_dom), 4),
            "ood_loop_rate": round(sum(1 for r in ood if r["looped"]) / len(ood), 4),
            "ood_clean_eos_rate": round(sum(1 for r in ood if r["clean_eos"]) / len(ood), 4),
            "ood_mean_tokens": round(float(np.mean([r["gen_tokens"] for r in ood])), 1),
            "rows": rows_out,
        }
        print(
            f"  [{mode_name:20s}] math_strict={100*summary['math_strict_acc']:5.1f}% (loop={100*summary['math_loop_rate']:4.1f}%) | "
            f"OOD_loop={100*summary['ood_loop_rate']:5.1f}% (clean_eos={100*summary['ood_clean_eos_rate']:5.1f}%, avg_tok={summary['ood_mean_tokens']})",
            flush=True,
        )
        return summary

    print("\n=== EXP 3c: INFERENCE-TIME ROUTER MASKING / LOOP RESCUE ON math_6b_k1 ===", flush=True)
    modes = [
        ("baseline_nofallback", "none", 0),
        ("renorm_live_gt8", "renorm_live", 8),
        ("sink_topk_gt16", "sink_topk_live", 16),
        ("sink_topk_gt64", "sink_topk_live", 64),
    ]
    rescue_results = {}
    for mname, mmode, thr in modes:
        rescue_results[mname] = run_gen_mode(mname, mmode, thr)

    # Exact 0-token Loop Prediction AUROC on baseline generations!
    base_rows = rescue_results["baseline_nofallback"]["rows"]
    y_loop = np.array([1 if r["looped"] else 0 for r in base_rows])
    s_neg_fill = np.array([-r["shelf_fill"]["mean_kept_ch"] for r in base_rows])
    s_neg_late = np.array([-r["shelf_fill"]["late_L12_39_kept_ch"] for r in base_rows])
    s_floor2 = np.array([r["shelf_fill"]["floor_le2_mass"] for r in base_rows])
    loop_pred_auroc = {
        "n_total": len(base_rows),
        "n_looped": int(y_loop.sum()),
        "mean_kept_ch_auroc": round(binary_auroc_np(y_loop, s_neg_fill), 4),
        "late_L12_39_auroc": round(binary_auroc_np(y_loop, s_neg_late), 4),
        "floor_le2_mass_auroc": round(binary_auroc_np(y_loop, s_floor2), 4),
    }
    print("\n  0-Token <think> Loop Prediction AUROC:", json.dumps(loop_pred_auroc))

    out = {
        "exp3a_ood_auroc_math": ood_auroc_math,
        "exp3a_per_domain_ood_auroc": per_dom_ood_auroc,
        "exp3a_loop_pred_auroc": loop_pred_auroc,
        "exp3b_librarian_6way_router": {
            "n_prompts": len(bank),
            "domains": dom_list,
            "chance_acc": round(1.0 / len(dom_list), 4),
            "raw_argmax_acc": round(acc_raw, 4),
            "static_budget_norm_acc": round(acc_static, 4),
            "cv5_zscore_all_layers_acc": round(acc_cv5_all, 4),
            "cv5_zscore_late_L12_39_acc": round(acc_cv5_late, 4),
            "zscore_all_layers_acc": round(acc_z_raw, 4),
            "zscore_late_L12_39_acc": round(acc_z_late, 4),
            "per_domain_acc_cv5_all": per_dom_router,
        },
        "exp3c_loop_rescue": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in rescue_results.items()},
        "exp3c_sample_ood_outputs": {
            k: [{"id": r["id"], "domain": r["domain"], "clean_eos": r["clean_eos"], "gen_tokens": r["gen_tokens"], "preview": r["preview"]} for r in v["rows"] if r["domain"] != "math"][:6]
            for k, v in rescue_results.items()
        },
    }
    out_p = OUT_DIR / "exp3_librarian.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
