#!/usr/bin/env python3
"""Part 3: Layer-by-layer dissection of the Library of Circuits across all 11 shipped cartridges."""
from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
OCC_DIR = ROOT / "occupancy"
WEIGHTS_DIR = ROOT / "weights" / "cartridges"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPECIALISTS = [
    "math_6b_k1",
    "6b_regex_sql",
    "6b_rust_borrow",
    "6b_socratic",
    "6b_philosophy",
    "6b_creative",
    "alg_6b_math_plus_py",
]
MICRO_JEV = [
    "jev_shell_0p5",
    "jev_shell_0p1",
    "jev_router_0p5",
    "jev_legal_0p5",
]
ALL_CARTRIDGES = SPECIALISTS + MICRO_JEV


def load_local_occupancy(cartridge: str) -> np.ndarray | None:
    """Fast local extraction if cartridge weights are already downloaded."""
    cdir = WEIGHTS_DIR / cartridge
    meta_p = cdir / "cartridge_meta.json"
    if not meta_p.exists():
        return None
    from safetensors import safe_open

    meta = json.loads(meta_p.read_text())
    shards = meta.get("moe_shards", ["packed_moe.safetensors"])
    tensors: Dict[str, np.ndarray] = {}
    for s in shards:
        sp = cdir / s
        if not sp.exists():
            return None
        with safe_open(str(sp), framework="numpy") as fh:
            for k in fh.keys():
                if k.endswith(".remap") or k.endswith(".active"):
                    tensors[k] = fh.get_tensor(k)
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
    OCC_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OCC_DIR / f"{cartridge}_kept_ch.npy", kept)
    return kept


def load_all_occupancies() -> Dict[str, np.ndarray]:
    occ: Dict[str, np.ndarray] = {}
    for c in ALL_CARTRIDGES:
        p = OCC_DIR / f"{c}_kept_ch.npy"
        if p.exists():
            occ[c] = np.load(p)
        else:
            arr = load_local_occupancy(c)
            if arr is not None:
                occ[c] = arr
    return occ


def weighted_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64), b.astype(np.float64)
    den = float(np.maximum(af, bf).sum())
    return float(np.minimum(af, bf).sum() / den) if den > 0 else 0.0


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    den = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / den) if den > 0 else 0.0


def binary_jaccard(a: np.ndarray, b: np.ndarray, thr: int = 32) -> float:
    am, bm = a > thr, b > thr
    union = int((am | bm).sum())
    return float((am & bm).sum() / union) if union > 0 else 0.0


def gini(x: np.ndarray) -> float:
    v = np.sort(x.astype(np.float64).ravel())
    if v.sum() <= 0:
        return 0.0
    n = len(v)
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * v) / (n * np.sum(v))) - (n + 1) / n)


def main() -> None:
    occ = load_all_occupancies()
    names = [c for c in ALL_CARTRIDGES if c in occ]
    spec_names = [c for c in SPECIALISTS if c in occ]
    print(f"Loaded occupancy maps for {len(names)}/{len(ALL_CARTRIDGES)} cartridges: {names}")

    per_cart: Dict[str, dict] = {}
    print("\n=== 1. PER-CARTRIDGE EXPERT CONCENTRATION (40 layers x 256 experts = 10,240 experts) ===")
    print(f"{'Cartridge':22s} | {'TotalCh':>7s} | {'<=2ch%':>6s} | {'<=8ch%':>6s} | {'>64ch%':>6s} | {'>256ch%':>7s} | {'Gini':>5s} | {'Top20%Share':>11s}")
    for c in names:
        k = occ[c]
        flat = np.sort(k.ravel())[::-1]
        top20 = float(flat[: len(flat) // 5].sum() / max(flat.sum(), 1))
        st = {
            "total_channels": int(k.sum()),
            "pct_floor_le2": round(float(100 * (k <= 2).mean()), 2),
            "pct_le8": round(float(100 * (k <= 8).mean()), 2),
            "pct_gt64": round(float(100 * (k > 64).mean()), 2),
            "pct_gt256": round(float(100 * (k > 256).mean()), 2),
            "gini": round(gini(k), 4),
            "top20pct_expert_channel_share": round(top20, 4),
            "per_layer_pct_floor_le2": [round(float(100 * (k[l] <= 2).mean()), 1) for l in range(40)],
        }
        per_cart[c] = st
        print(
            f"{c:22s} | {st['total_channels']:7d} | {st['pct_floor_le2']:5.1f}% | {st['pct_le8']:5.1f}% "
            f"| {st['pct_gt64']:5.1f}% | {st['pct_gt256']:6.1f}% | {st['gini']:5.3f} | {100*top20:10.1f}%"
        )

    # 2. Pairwise Weighted Jaccard & Cosine across specialists
    wj_mat: Dict[str, Dict[str, float]] = {}
    cos_mat: Dict[str, Dict[str, float]] = {}
    bj_mat: Dict[str, Dict[str, float]] = {}
    print("\n=== 2. PAIRWISE WEIGHTED JACCARD OVERLAP (EXPERT CHANNEL ALLOCATIONS) ===")
    hdr = f"{'':20s} " + " ".join(f"{c[:9]:>9s}" for c in names)
    print(hdr)
    for a in names:
        wj_mat[a], cos_mat[a], bj_mat[a] = {}, {}, {}
        row = f"{a:20s} "
        for b in names:
            wj = weighted_jaccard(occ[a], occ[b])
            cs = cosine_sim(occ[a], occ[b])
            bj = binary_jaccard(occ[a], occ[b], thr=32)
            wj_mat[a][b] = round(wj, 4)
            cos_mat[a][b] = round(cs, 4)
            bj_mat[a][b] = round(bj, 4)
            row += f"{wj:9.3f} "
        print(row)

    # 3. Depth profile: mean pairwise overlap among pure single-domain 6B specialists by layer (L0..L39)
    pure_6b = [c for c in ("math_6b_k1", "6b_regex_sql", "6b_rust_borrow", "6b_socratic", "6b_philosophy", "6b_creative") if c in occ]
    depth_profile: List[dict] = []
    if len(pure_6b) >= 2:
        print("\n=== 3. LAYER-BY-LAYER OVERLAP PROFILE ACROSS 6B SPECIALISTS ===")
        for l in range(40):
            wjs, coss, bjs = [], [], []
            for i in range(len(pure_6b)):
                for j in range(i + 1, len(pure_6b)):
                    wjs.append(weighted_jaccard(occ[pure_6b[i]][l], occ[pure_6b[j]][l]))
                    coss.append(cosine_sim(occ[pure_6b[i]][l], occ[pure_6b[j]][l]))
                    bjs.append(binary_jaccard(occ[pure_6b[i]][l], occ[pure_6b[j]][l], thr=32))
            # Also count how many experts are "universal" (>32ch in ALL pure specialists) vs "exclusive" (>32ch in only 1)
            active_stack = np.stack([occ[c][l] > 32 for c in pure_6b], axis=0)  # [M, 256]
            cnt = active_stack.sum(axis=0)
            n_any = int((cnt > 0).sum())
            n_all = int((cnt == len(pure_6b)).sum())
            n_excl = int((cnt == 1).sum())
            depth_profile.append({
                "layer": l,
                "mean_weighted_jaccard": round(float(np.mean(wjs)), 4),
                "mean_cosine": round(float(np.mean(coss)), 4),
                "mean_binary_jaccard_gt32": round(float(np.mean(bjs)), 4),
                "n_active_any": n_any,
                "n_universal_all": n_all,
                "n_exclusive_one": n_excl,
            })
        for band_name, lo, hi in (("Early (L0-L9)", 0, 10), ("Early-Mid (L10-L19)", 10, 20), ("Mid-Late (L20-L29)", 20, 30), ("Late (L30-L39)", 30, 40)):
            sub = depth_profile[lo:hi]
            print(
                f"  {band_name:20s} | mean_wJaccard={np.mean([x['mean_weighted_jaccard'] for x in sub]):.3f} "
                f"| mean_cos={np.mean([x['mean_cosine'] for x in sub]):.3f} "
                f"| universal_exp={np.mean([x['n_universal_all'] for x in sub]):4.1f} "
                f"| exclusive_exp={np.mean([x['n_exclusive_one'] for x in sub]):4.1f}"
            )

    # 4. Dissect alg_6b_math_plus_py vs math_6b_k1 and code specialists
    synergy = {}
    if "alg_6b_math_plus_py" in occ and "math_6b_k1" in occ:
        mp = occ["alg_6b_math_plus_py"]
        for other in spec_names:
            if other == "alg_6b_math_plus_py":
                continue
            synergy[other] = {
                "global_wjaccard": round(weighted_jaccard(mp, occ[other]), 4),
                "global_cosine": round(cosine_sim(mp, occ[other]), 4),
                "early_L0_9_wjaccard": round(weighted_jaccard(mp[:10], occ[other][:10]), 4),
                "mid_L10_29_wjaccard": round(weighted_jaccard(mp[10:30], occ[other][10:30]), 4),
                "late_L30_39_wjaccard": round(weighted_jaccard(mp[30:], occ[other][30:]), 4),
            }
        print("\n=== 4. MATH+PYTHON MERGE (alg_6b_math_plus_py) OVERLAP BY DEPTH ===")
        for other, vals in synergy.items():
            print(f"  vs {other:18s} | global={vals['global_wjaccard']:.3f} | L0-9={vals['early_L0_9_wjaccard']:.3f} | L10-29={vals['mid_L10_29_wjaccard']:.3f} | L30-39={vals['late_L30_39_wjaccard']:.3f}")

    out = {
        "cartridges": names,
        "per_cartridge": per_cart,
        "weighted_jaccard_matrix": wj_mat,
        "cosine_matrix": cos_mat,
        "binary_jaccard_gt32_matrix": bj_mat,
        "depth_profile_pure_6b": depth_profile,
        "math_plus_py_synergy": synergy,
    }
    out_p = OUT_DIR / "exp1_geometry.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
