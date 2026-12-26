#!/usr/bin/env python3
"""Render the cinema-grade 2560x1440 (2K QHD) 60 FPS video in Editorial Light Mode framing
the glowing Emerald/Teal + Crimson + Amber 40x256 MoE bookshelf, complete with frame-synced
48 kHz stereo data-sonified audio generated directly from Qwen4-35B's live router telemetry.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import textwrap
import wave
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, filtfilt

ROOT = pathlib.Path(__file__).resolve().parent
OCC_DIR = ROOT / "occupancy"
RES_DIR = ROOT / "results"
OUT_MP4 = RES_DIR / "library_of_circuits_full_light_1440p60_audio.mp4"
OUT_WAV = RES_DIR / "library_of_circuits_audio.wav"

W, H = 2560, 1440
FPS = 60
SR = 48000

# Editorial Light Mode chrome palette (NYT / Distill.pub / Apple Keynote light)
BG_RGB = (246, 248, 251)          # crisp warm alabaster canvas
CARD_RGB = (255, 255, 255)        # pure white elevated cards
CARD_SUB = (248, 250, 252)        # subtle plot/terminal surface
SHADOW_RGB = (226, 232, 240)      # soft card drop shadow
BORDER_RGB = (222, 229, 238)      # whisper-thin hairline border
GRID_RGB = (232, 238, 246)
TEXT_PRI = (15, 23, 42)           # slate-900 ink
TEXT_SEC = (71, 85, 105)          # slate-600
TEXT_DIM = (118, 134, 156)        # slate-500

# Accent palette matching the Emerald/Teal + Crimson + Amber bookshelf
EMERALD = (5, 150, 105)           # emerald-600 (light-mode legible!)
EMERALD_HI = (16, 185, 129)       # emerald-500
EMERALD_SOFT = (209, 250, 229)    # emerald-100 pill bg
EMERALD_DARK = (6, 95, 70)        # emerald-800 pill text
CRIMSON = (220, 38, 38)           # red-600
CRIMSON_HI = (239, 68, 68)        # red-500
CRIMSON_SOFT = (254, 226, 226)    # red-100 pill bg
CRIMSON_DARK = (153, 27, 27)      # red-800 pill text
SKY = (2, 132, 199)               # sky-600
SKY_SOFT = (224, 242, 254)        # sky-100 pill bg
SKY_DARK = (7, 89, 133)           # sky-800 pill text
AMBER = (217, 119, 6)
TRACK_BG = (238, 242, 247)
BAR_MUTED = (148, 163, 184)

# Dark pill colors inside the dark emerald/crimson bookshelf inset
SHELF_EMERALD_HI = (52, 211, 153)
SHELF_CRIMSON_HI = (251, 113, 133)

SF_PRO = "/System/Library/Fonts/SFNS.ttf"
SF_MONO = "/System/Library/Fonts/SFNSMono.ttf"


def _font(path: str, size: int, weight: str | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, size)
    if weight is not None:
        try:
            f.set_variation_by_name(weight)
        except Exception:
            pass
    return f


def _ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def _sanitize_mono(s: str) -> str:
    return (
        s.replace("\ufffd", "")
        .replace("\u222b\u2080", "int_0")
        .replace("\u222b", "int")
        .replace("\u03c0", "pi")
        .replace("\u00b7", "*")
        .replace("\u2014", " -- ")
        .replace("\u2013", "-")
    )


def _build_sorted_shelf(kept_ch: np.ndarray):
    order = np.argsort(-kept_ch, axis=1, kind="stable")
    inv_order = np.argsort(order, axis=1)
    sorted_ch = np.take_along_axis(kept_ch, order, axis=1)
    floor_boundary = (sorted_ch > 2).sum(axis=1)

    # Pure crisp Light Mode bookshelf base:
    # Populated shelves = clean soft teal-mint paper scaling gently with kept channels;
    # Empty <=2ch floor = ultra-clean near-white alabaster so red hits pop like ink on white!
    base = np.zeros((40, 256, 3), dtype=np.float32)
    norm = np.clip(np.log1p(sorted_ch) / np.log1p(512.0), 0.0, 1.0)
    pop = sorted_ch > 2
    base[pop, 0] = 0.905 - 0.145 * norm[pop]   # ~#E7F6F3 -> #C2EAE2
    base[pop, 1] = 0.965 - 0.055 * norm[pop]
    base[pop, 2] = 0.955 - 0.065 * norm[pop]
    empty = ~pop
    base[empty, 0] = 0.992                     # crisp white paper with whisper of warmth
    base[empty, 1] = 0.984
    base[empty, 2] = 0.986
    return base, sorted_ch, inv_order, floor_boundary


def _render_shelf_image(
    base_rgb: np.ndarray,
    g_glow: np.ndarray,
    r_glow: np.ndarray,
    floor_boundary: np.ndarray,
    box_w: int,
    box_h: int,
) -> Image.Image:
    """Pure white/light-mode 40x256 bookshelf with saturated Emerald-Teal & Coral-Crimson ink cells + soft halo."""
    g = np.clip(g_glow, 0.0, 1.0)
    r = np.clip(r_glow, 0.0, 1.0)
    g_halo = gaussian_filter(g, sigma=(0.8, 1.9))
    r_halo = gaussian_filter(r, sigma=(0.8, 1.9))

    # Alpha-blend saturated jewel Emerald-Teal (#059669 -> #0F766E) & vivid Coral-Crimson (#E11D48 -> #DC2626) onto white!
    g_a = np.clip(0.95 * g + 0.32 * g_halo, 0.0, 1.0)
    r_a = np.clip(0.95 * r + 0.34 * r_halo, 0.0, 1.0)

    core = base_rgb.copy()
    # Emerald-Teal ink (RGB: 0.02, 0.58, 0.46) with deeper core intensity
    teal_r, teal_g, teal_b = 0.02, 0.58, 0.46
    core[:, :, 0] = core[:, :, 0] * (1.0 - g_a) + teal_r * g_a
    core[:, :, 1] = core[:, :, 1] * (1.0 - g_a) + teal_g * g_a
    core[:, :, 2] = core[:, :, 2] * (1.0 - g_a) + teal_b * g_a

    # Vivid Coral-Crimson ink (RGB: 0.88, 0.13, 0.24)
    crim_r, crim_g, crim_b = 0.88, 0.13, 0.24
    core[:, :, 0] = core[:, :, 0] * (1.0 - r_a) + crim_r * r_a
    core[:, :, 1] = core[:, :, 1] * (1.0 - r_a) + crim_g * r_a
    core[:, :, 2] = core[:, :, 2] * (1.0 - r_a) + crim_b * r_a

    cw, ch = 5, 24
    up = np.repeat(np.repeat(np.clip(core, 0.0, 1.0), ch, axis=0), cw, axis=1)  # [960, 1280, 3]
    # Ultra-clean whisper-subtle white/light-gray shelf dividers between layers (zero muddy dark lines!)
    up[0::ch, :, :] = up[0::ch, :, :] * 0.90 + 0.08
    up[:, 0::cw, :] = up[:, 0::cw, :] * 0.97 + 0.02

    # Crisp rich Amber boundary separating Populated Shelves | Empty <=2ch Floor
    for li in range(40):
        bx = int(floor_boundary[li]) * cw
        y0, y1 = li * ch, (li + 1) * ch
        x0, x1 = max(0, bx - 1), min(up.shape[1], bx + 2)
        up[y0:y1, x0:x1, 0] = 0.88
        up[y0:y1, x0:x1, 1] = 0.52
        up[y0:y1, x0:x1, 2] = 0.04

    im = Image.fromarray((np.clip(up, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    if (im.width, im.height) != (box_w, box_h):
        im = im.resize((box_w, box_h), Image.Resampling.BILINEAR)
    return im


def _draw_sparkline(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    xs: np.ndarray,
    fill_ys: np.ndarray,
    floor_ys: np.ndarray,
    max_x: float,
    fonts: Dict[str, Any],
) -> None:
    x0, y0, x1, y1 = box
    draw.ellipse([(x0 + 4, y0 + 4), (x0 + 14, y0 + 14)], fill=EMERALD)
    draw.text((x0 + 22, y0 - 1), "Surviving Neurons (0-340)", fill=TEXT_SEC, font=fonts["tiny"])
    draw.ellipse([(x0 + 272, y0 + 4), (x0 + 282, y0 + 14)], fill=CRIMSON)
    draw.text((x0 + 290, y0 - 1), "Routed to Dead Experts (0-60%)", fill=TEXT_SEC, font=fonts["tiny"])

    py0 = y0 + 30
    w, h = x1 - x0, y1 - py0
    draw.rounded_rectangle([(x0, py0), (x1, y1)], radius=12, fill=CARD_SUB, outline=BORDER_RGB, width=2)
    for frac in (0.25, 0.5, 0.75):
        gy = int(py0 + frac * h)
        draw.line([(x0 + 2, gy), (x1 - 2, gy)], fill=GRID_RGB, width=1)

    if len(xs) < 2:
        return

    pad = 10
    ph = max(1, h - 2 * pad)

    def _pt_fill(x: float, y: float) -> Tuple[int, int]:
        px = int(x0 + 10 + np.clip(x / max(max_x, 1.0), 0.0, 1.0) * (w - 20))
        py = int((y1 - pad) - np.clip((y - 20.0) / 320.0, 0.0, 1.0) * ph)
        return px, py

    def _pt_floor(x: float, y: float) -> Tuple[int, int]:
        px = int(x0 + 10 + np.clip(x / max(max_x, 1.0), 0.0, 1.0) * (w - 20))
        py = int((y1 - pad) - np.clip(y / 0.60, 0.0, 1.0) * ph)
        return px, py

    pts_f = [_pt_fill(float(x), float(y)) for x, y in zip(xs, fill_ys)]
    pts_fl = [_pt_floor(float(x), float(y)) for x, y in zip(xs, floor_ys)]

    draw.line(pts_f, fill=EMERALD, width=4, joint="curve")
    draw.line(pts_fl, fill=CRIMSON, width=3, joint="curve")

    lx, ly = pts_f[-1]
    draw.ellipse([(lx - 7, ly - 7), (lx + 7, ly + 7)], fill=EMERALD)
    rx, ry = pts_fl[-1]
    draw.ellipse([(rx - 6, ry - 6), (rx + 6, ry + 6)], fill=CRIMSON)


def _draw_card(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], radius: int = 22, fill=CARD_RGB) -> None:
    x0, y0, x1, y1 = box
    # Soft editorial elevation shadow
    d.rounded_rectangle([(x0, y0 + 5), (x1, y1 + 5)], radius=radius, fill=SHADOW_RGB)
    d.rounded_rectangle([(x0, y0), (x1, y1)], radius=radius, fill=fill, outline=BORDER_RGB, width=2)


def _draw_static_chrome(fonts: Dict[str, Any], footer_text: str) -> Image.Image:
    im = Image.new("RGB", (W, H), BG_RGB)
    d = ImageDraw.Draw(im)

    # Editorial Light Mode Title Block (dynamic per-act story subtitle drawn per frame at y=100!)
    d.text((64, 40), "Inside Qwen4-35B's Library of Circuits", fill=TEXT_PRI, font=fonts["h1"])

    # Left Hero Card (Pure white editorial frame around pure-white Emerald-Teal + Crimson bookshelf!)
    _draw_card(d, (64, 160, 1444, 1344), radius=22)
    d.text((96, 186), "40 LAYERS × 256 MoE EXPERTS", fill=TEXT_PRI, font=fonts["card_title"])
    d.text((466, 188), "Sorted left (intact, up to 512 neurons) → right (pruned empty, <=2)", fill=TEXT_DIM, font=fonts["small"])

    for li in (0, 10, 20, 30, 39):
        ly = 242 + int((li + 0.5) * 24) - 10
        d.text((80, ly), f"L{li}", fill=TEXT_DIM, font=fonts["mono_sm"])

    d.text((128, 1222), "0  (Intact · up to 512 neurons)", fill=EMERALD, font=fonts["small_b"])
    d.text((1114, 1222), "255  (Pruned empty · <=2 neurons)", fill=CRIMSON, font=fonts["small_b"])
    d.text(
        (128, 1266),
        "Teal = router hits intact expert     ·     Red = router hits pruned empty expert     ·     Amber = empty cutoff",
        fill=TEXT_SEC,
        font=fonts["small"],
    )

    # Right Column: 3 crisp elevated white cards
    _draw_card(d, (1480, 160, 2496, 496), radius=22)
    d.text((1516, 186), "LIVE ROUTER HEALTH", fill=TEXT_DIM, font=fonts["label"])

    _draw_card(d, (1480, 524, 2496, 892), radius=22)
    d.text((1516, 550), "THE LIBRARIAN · 0-TOKEN AUTO-ROUTER", fill=TEXT_DIM, font=fonts["label"])
    d.text((2148, 550), "120 KB lookup · 0 extra params", fill=SKY, font=fonts["tiny_b"])

    _draw_card(d, (1480, 920, 2496, 1344), radius=22)
    for ci, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 1518 + ci * 24
        d.ellipse([(cx - 7, 945), (cx + 7, 959)], fill=col)
    d.text((1592, 941), "LIVE GENERATION STREAM", fill=TEXT_DIM, font=fonts["label"])
    d.line([(1482, 980), (2494, 980)], fill=BORDER_RGB, width=2)

    # Subtle bottom footer
    d.text((64, 1378), footer_text, fill=TEXT_DIM, font=fonts["small"])
    return im


# ---------------------------------------------------------------------------
# Procedural 48 kHz Stereo Data-Sonified Soundtrack (100% original, router-synced!)
# ---------------------------------------------------------------------------
def _synthesize_audio(events: List[Dict[str, Any]], total_frames: int, act_bounds: Dict[str, int]) -> pathlib.Path:
    dur = total_frames / float(FPS)
    n_s = int(round(dur * SR))
    t = np.arange(n_s, dtype=np.float64) / SR
    stereo = np.zeros((n_s, 2), dtype=np.float64)

    def _add_tone(t0: float, freq: float, length: float, amp: float, pan: float = 0.0,
                  overtone: float = 0.25, attack: float = 0.004) -> None:
        i0 = int(t0 * SR)
        m = int(length * SR)
        if i0 >= n_s or m <= 0:
            return
        i1 = min(n_s, i0 + m)
        m_act = i1 - i0
        lt = np.arange(m_act, dtype=np.float64) / SR
        atk = np.minimum(1.0, lt / max(attack, 1e-4))
        dec = np.exp(-lt / (length * 0.28))
        env = atk * dec * amp
        # Warm crystalline glass-marimba timbre (fundamental + gentle 2nd & 3rd harmonics)
        sig = (
            np.sin(2 * np.pi * freq * lt)
            + overtone * np.sin(2 * np.pi * freq * 2.0 * lt) * np.exp(-lt * 14.0)
            + 0.08 * np.sin(2 * np.pi * freq * 3.0 * lt) * np.exp(-lt * 22.0)
        ) * env
        g_l = np.cos((pan + 1.0) * np.pi / 4.0)
        g_r = np.sin((pan + 1.0) * np.pi / 4.0)
        stereo[i0:i1, 0] += sig * g_l
        stereo[i0:i1, 1] += sig * g_r

    def _add_pad(t0: float, t1: float, freqs: List[float], amp: float, fade: float = 0.75,
                 detune: float = 0.0018, pulse_hz: float = 0.0) -> None:
        i0 = max(0, int(t0 * SR))
        i1 = min(n_s, int(t1 * SR))
        if i1 <= i0:
            return
        lt = np.arange(i1 - i0, dtype=np.float64) / SR
        tot = lt[-1] if len(lt) else 1.0
        env = np.minimum(1.0, lt / fade) * np.minimum(1.0, (tot - lt) / fade)
        if pulse_hz > 0:
            env *= (0.78 + 0.22 * np.sin(2 * np.pi * pulse_hz * lt))
        pad_l = np.zeros_like(lt)
        pad_r = np.zeros_like(lt)
        for k, fr in enumerate(freqs):
            # Soft slightly detuned stereo pair per harmonic for lush width
            ph = 0.7 * k
            w_l = np.sin(2 * np.pi * fr * (1.0 - detune) * lt + ph) + 0.14 * np.sin(2 * np.pi * 2 * fr * lt)
            w_r = np.sin(2 * np.pi * fr * (1.0 + detune) * lt + ph + 0.4) + 0.14 * np.sin(2 * np.pi * 2 * fr * lt)
            wt = 1.0 / (1.0 + 0.28 * k)
            pad_l += wt * w_l
            pad_r += wt * w_r
        pad_l = (pad_l / max(len(freqs), 1)) * env * amp
        pad_r = (pad_r / max(len(freqs), 1)) * env * amp
        stereo[i0:i1, 0] += pad_l
        stereo[i0:i1, 1] += pad_r

    def _add_click_whoosh(t0: float) -> None:
        """Tactile magnetic cartridge-lock click + silky upward filtered whoosh at Act 3 hot-swap."""
        rng = np.random.default_rng(7)
        # 1. Silky upward air whoosh (0.48s leading into & across the swap)
        w_len = int(0.55 * SR)
        i0 = max(0, int((t0 - 0.18) * SR))
        i1 = min(n_s, i0 + w_len)
        if i1 > i0:
            m = i1 - i0
            lt = np.arange(m, dtype=np.float64) / SR
            noise = rng.standard_normal(m)
            b, a = butter(3, [220.0 / (SR / 2), 2600.0 / (SR / 2)], btype="band")
            sw = filtfilt(b, a, noise)
            env = np.sin(np.pi * lt / (m / SR)) ** 1.6
            # Subtle stereo sweep left -> right
            pan = np.linspace(-0.5, 0.5, m)
            stereo[i0:i1, 0] += sw * env * 0.24 * np.cos((pan + 1.0) * np.pi / 4.0)
            stereo[i0:i1, 1] += sw * env * 0.24 * np.sin((pan + 1.0) * np.pi / 4.0)
        # 2. Crisp mechanical cartridge click-lock right at t0 + 0.04s
        _add_tone(t0 + 0.04, 1480.0, 0.045, amp=0.18, pan=0.0, overtone=0.6, attack=0.001)
        _add_tone(t0 + 0.04, 185.0, 0.075, amp=0.22, pan=0.0, overtone=0.2, attack=0.001)

    t_act1_end = act_bounds["act1_end"] / FPS
    t_act2_start = act_bounds["act2_start"] / FPS
    t_act2_end = act_bounds["act2_end"] / FPS
    t_act3_start = act_bounds["act3_start"] / FPS

    # 1. Lush ambient harmonic beds per act
    # Act 1: Warm confident Dadd9 (D2, D3, A3, E4, F#4)
    _add_pad(0.0, t_act2_start + 0.35, [73.42, 146.83, 220.0, 329.63, 369.99], amp=0.28, fade=0.8)
    # Act 2: Tense darkened D-tritone/minor pulse (D2, Ab2, D3, F3) with subtle 2.0Hz heartbeat pulse
    _add_pad(t_act2_start, t_act3_start + 0.20, [73.42, 103.83, 146.83, 174.61], amp=0.30, fade=0.65, detune=0.0032, pulse_hz=2.0)
    # Act 3: Radiant, open Dmaj9 resolution chord (D2, A2, D3, F#3, A3, C#4, E4)
    _add_pad(t_act3_start, dur, [73.42, 110.0, 146.83, 185.0, 220.0, 277.18, 329.63], amp=0.34, fade=0.75)

    # 2. Data-sonified router telemetry chimes/ticks!
    pent_d = [293.66, 329.63, 369.99, 440.00, 493.88, 587.33, 659.25, 739.99, 880.00]
    tense_notes = [146.83, 155.56, 207.65, 220.00, 233.08, 293.66]

    last_t = -1.0
    for ev in events:
        et = ev["frame"] / float(FPS)
        act = ev["act"]
        fill = ev["fill"]
        fl = ev["floor"]
        # Rate-limit chimes cleanly (~6-9 hits/sec max so it sounds musical, never jittery)
        min_gap = 0.135 if act == 1 else (0.145 if act == 2 else 0.125)
        if et - last_t < min_gap:
            continue
        last_t = et

        if act == 1:
            # Map Shelf Fill [120..315] cleanly onto D major pentatonic
            idx = int(np.clip((fill - 130.0) / 185.0, 0.0, 0.999) * len(pent_d))
            pan = float(np.sin(ev["frame"] * 0.17) * 0.45)
            _add_tone(et, pent_d[idx], length=0.22, amp=0.085, pan=pan, overtone=0.30)
        elif act == 2:
            # High empty-floor spikes trigger crisp dark sonar/wood ticks + subtle low tension pulse
            if fl >= 0.24:
                idx = int(np.clip((fl - 0.22) / 0.25, 0.0, 0.999) * len(tense_notes))
                pan = float(np.cos(ev["frame"] * 0.23) * 0.55)
                # Slightly dissonant muted tick
                _add_tone(et, tense_notes[idx], length=0.14, amp=0.095, pan=pan, overtone=0.45, attack=0.002)
                if fl >= 0.34:
                    _add_tone(et, tense_notes[idx] * 1.414, length=0.09, amp=0.045, pan=-pan, overtone=0.35, attack=0.001)
            else:
                _add_tone(et, 220.0, length=0.15, amp=0.045, pan=0.0, overtone=0.15)
        elif act == 3:
            # Sparkling ascending Dmaj9 glass arpeggio as Creative shelves light up!
            idx = int(np.clip((fill - 150.0) / 140.0, 0.0, 0.999) * len(pent_d))
            pan = float(np.sin(ev["frame"] * 0.21) * 0.55)
            _add_tone(et, pent_d[idx] * 1.0, length=0.32, amp=0.095, pan=pan, overtone=0.35)

    # 3. Structural milestone cues (exact frame sync!)
    # Act 1 SOLVED chime (A5 -> D6 crystalline resolution)
    _add_tone(t_act1_end, 880.0, length=0.75, amp=0.14, pan=-0.25, overtone=0.22)
    _add_tone(t_act1_end + 0.12, 1174.66, length=1.15, amp=0.16, pan=0.25, overtone=0.22)

    # Act 2 TRAPPED IN <think> LOOP hypnotic muted stutter (4 soft repeating pulses during hold)
    for k in range(5):
        _add_tone(t_act2_end + k * 0.36, 155.56, length=0.18, amp=0.11, pan=(-0.35 if k % 2 else 0.35), overtone=0.35, attack=0.002)
        _add_tone(t_act2_end + k * 0.36 + 0.09, 146.83, length=0.14, amp=0.075, pan=(0.35 if k % 2 else -0.35), overtone=0.25, attack=0.002)

    # Act 3 Hot-Swap tactile whoosh + magnetic click + radiant chord shimmer!
    _add_click_whoosh(t_act3_start)
    for k, fr in enumerate([587.33, 739.99, 880.0, 1108.73, 1318.51]):
        _add_tone(t_act3_start + 0.14 + k * 0.075, fr, length=1.45, amp=0.10, pan=-0.5 + 0.25 * k, overtone=0.20)

    # 4. Lush stereo multi-tap reverb tail (gives studio Apple-keynote polish!)
    wet = np.zeros_like(stereo)
    taps = [(0.037, 0.24, 0, 1), (0.061, 0.19, 1, 0), (0.097, 0.14, 0, 0), (0.149, 0.10, 1, 1), (0.211, 0.07, 0, 1)]
    for delay_s, gain, src_c, dst_c in taps:
        d_s = int(delay_s * SR)
        if d_s < n_s:
            wet[d_s:, dst_c] += stereo[:-d_s, src_c] * gain
    # Gently warm-filter the reverb return
    b_lp, a_lp = butter(2, 4200.0 / (SR / 2), btype="low")
    wet[:, 0] = filtfilt(b_lp, a_lp, wet[:, 0])
    wet[:, 1] = filtfilt(b_lp, a_lp, wet[:, 1])
    mix = stereo + 0.65 * wet

    # Clean fade-in / fade-out + smooth tanh mastering limiter -> -1.5 dBFS
    fi_n = int(0.25 * SR)
    fo_n = int(0.85 * SR)
    mix[:fi_n] *= np.linspace(0.0, 1.0, fi_n)[:, None]
    mix[-fo_n:] *= np.linspace(1.0, 0.0, fo_n)[:, None]
    mix = np.tanh(mix * 1.15)
    peak = float(np.max(np.abs(mix))) + 1e-9
    mix = mix * (0.84 / peak)

    pcm16 = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(OUT_WAV), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())
    return OUT_WAV


def main() -> None:
    meta = json.loads((RES_DIR / "video_traces_meta.json").read_text())
    lib_summary = json.loads((RES_DIR / "exp3_librarian.json").read_text())
    kept_math = np.load(OCC_DIR / "math_6b_k1_kept_ch.npy")
    kept_creative = np.load(OCC_DIR / "6b_creative_kept_ch.npy")
    base_math, _, inv_math, bound_math = _build_sorted_shelf(kept_math)
    base_creative, _, inv_creative, bound_creative = _build_sorted_shelf(kept_creative)

    tr_math = np.load(RES_DIR / "trace_in_domain_math.npz")
    tr_ood = np.load(RES_DIR / "trace_ood_midnight_bakery.npz")

    fonts = {
        "h1": _font(SF_PRO, 44, "Bold"),
        "sub": _font(SF_PRO, 22, "Regular"),
        "act": _font(SF_PRO, 26, "Bold"),
        "badge": _font(SF_PRO, 20, "Bold"),
        "card_title": _font(SF_PRO, 22, "Bold"),
        "label": _font(SF_PRO, 18, "Semibold"),
        "kpi": _font(SF_MONO, 44, "Bold"),
        "kpi_unit": _font(SF_PRO, 20, "Regular"),
        "bar_lbl": _font(SF_PRO, 22, "Semibold"),
        "bar_val": _font(SF_MONO, 20, "Semibold"),
        "small": _font(SF_PRO, 19, "Regular"),
        "small_b": _font(SF_PRO, 19, "Semibold"),
        "tiny": _font(SF_PRO, 17, "Medium"),
        "tiny_b": _font(SF_PRO, 17, "Semibold"),
        "mono_sm": _font(SF_MONO, 17, "Medium"),
        "term_p": _font(SF_MONO, 21, "Bold"),
        "term": _font(SF_MONO, 21, "Regular"),
        "pill_sm": _font(SF_PRO, 18, "Bold"),
    }

    ood_auc = lib_summary["exp3a_ood_auroc_math"]["mean_kept_ch_auroc"]
    loop_auc = lib_summary["exp3a_loop_pred_auroc"]["floor_le2_mass_auroc"]
    router_acc = lib_summary["exp3b_librarian_6way_router"]["zscore_all_layers_acc"]
    footer_text = (
        f"Apple M1 Pro (MLX, $0 cloud)  ·  "
        f"0-token OOD detection: {ood_auc:.3f} AUROC  ·  "
        f"0-token <think> loop prediction: {loop_auc:.3f} AUROC  ·  "
        f"6-way auto-router: {100*router_acc:.1f}% (120 KB, 0 extra params)"
    )

    chrome = _draw_static_chrome(fonts, footer_text)

    dom_labels = ["Math", "SQL / Regex", "Rust", "Socratic", "Philosophy", "Creative"]
    dom_keys = ["math", "regex_sql", "rust_borrow", "socratic", "philosophy", "creative"]

    def _lib_vec(m_entry: Dict[str, Any]) -> Tuple[List[float], List[float]]:
        ch = [float(m_entry["prefill_scores"][k]["mean_kept_ch"]) for k in dom_keys]
        fl = [100.0 * float(m_entry["prefill_scores"][k]["floor_le2_mass"]) for k in dom_keys]
        return ch, fl

    def _precompute(npz: Any, max_steps: int, kept_arr: np.ndarray, inv_ord: np.ndarray):
        inds_all = npz["inds"]
        w_all = npz["weights"]
        n = min(len(inds_all), max_steps)
        fills = np.zeros(n, dtype=np.float32)
        floors = np.zeros(n, dtype=np.float32)
        g_imp, r_imp = [], []
        for t in range(n):
            gi = np.zeros((40, 256), dtype=np.float32)
            ri = np.zeros((40, 256), dtype=np.float32)
            sf, sfl = 0.0, 0.0
            for li in range(40):
                exps = inds_all[t, li]
                ws = w_all[t, li]
                chs = kept_arr[li][exps]
                sf += float((ws * chs).sum())
                sfl += float((ws * (chs <= 2)).sum())
                cols = inv_ord[li][exps]
                for col, wt, ch in zip(cols, ws, chs):
                    if ch <= 2:
                        ri[li, col] = min(1.0, ri[li, col] + 0.65 + 2.9 * float(wt))
                    else:
                        gi[li, col] = min(1.0, gi[li, col] + 0.55 + 2.6 * float(wt))
            fills[t] = sf / 40.0
            floors[t] = sfl / 40.0
            g_imp.append(gi)
            r_imp.append(ri)
        return n, fills, floors, g_imp, r_imp

    # Pre-plan all 3 acts' telemetry to synthesize frame-exact audio BEFORE muxing!
    n1, f1, fl1, g1, r1 = _precompute(tr_math, len(tr_math["inds"]), kept_math, inv_math)
    n2, f2, fl2, g2, r2 = _precompute(tr_ood, 115, kept_math, inv_math)
    _, f_c, fl_c, g_c, r_c = _precompute(tr_ood, 24, kept_creative, inv_creative)
    _, f_m, fl_m, _, _ = _precompute(tr_ood, 24, kept_math, inv_math)

    n1_play, n1_hold = int(round(9.5 * FPS)), int(round(2.0 * FPS))
    n2_play, n2_hold = int(round(9.0 * FPS)), int(round(2.0 * FPS))
    n3_play, n3_hold = 150, 162
    fade2, fade3 = 20, 22

    # Exact frame boundaries for audio sync
    act1_end_f = n1_play
    act2_start_f = n1_play + n1_hold
    act2_end_f = act2_start_f + (fade2 - 1) + n2_play
    act3_start_f = act2_start_f + (fade2 - 1) + n2_play + n2_hold
    total_expected_frames = act3_start_f + (fade3 - 1) + n3_play + n3_hold

    audio_events: List[Dict[str, Any]] = []
    # Act 1 events
    for fi in range(n1_play):
        ti = int((fi / max(n1_play - 1, 1)) * (n1 - 1))
        audio_events.append({"frame": fi, "act": 1, "fill": float(f1[ti]), "floor": float(fl1[ti])})
    # Act 2 events
    for fi in range(n2_play):
        ti = int((fi / max(n2_play - 1, 1)) * (n2 - 1))
        audio_events.append({"frame": act2_start_f + fade2 + fi, "act": 2, "fill": float(f2[ti]), "floor": float(fl2[ti])})
    # Act 3 events
    for fi in range(n3_play):
        ti = 1 + int((fi / max(n3_play - 1, 1)) * (len(f_c) - 2))
        audio_events.append({"frame": act3_start_f + fade3 + fi, "act": 3, "fill": float(f_c[ti]), "floor": float(fl_c[ti])})

    wav_path = _synthesize_audio(
        audio_events,
        total_expected_frames,
        {"act1_end": act1_end_f, "act2_start": act2_start_f, "act2_end": act2_end_f, "act3_start": act3_start_f},
    )
    print(f"Synthesized 48kHz stereo audio: {wav_path} ({total_expected_frames/FPS:.2f}s)", flush=True)

    def _compose_frame(
        shelf_base: np.ndarray,
        shelf_boundary: np.ndarray,
        shelf_left_pill: str,
        shelf_right_pill: str,
        g_glow: np.ndarray,
        r_glow: np.ndarray,
        act_label: str,
        act_color: Tuple[int, int, int],
        story_subtitle: str,
        badge_text: str,
        badge_bg: Tuple[int, int, int],
        badge_fg: Tuple[int, int, int],
        badge_outline: Tuple[int, int, int],
        prompt_text: str,
        stream_text: str,
        stream_color: Tuple[int, int, int],
        xs: np.ndarray,
        fill_ys: np.ndarray,
        floor_ys: np.ndarray,
        max_x: float,
        lib_vals: List[float],
        lib_floors: List[float],
        highlight_lib: bool,
    ) -> Image.Image:
        frame = chrome.copy()
        d = ImageDraw.Draw(frame)

        # Dynamic plain-English 1-line story subtitle under main title
        d.text((64, 100), story_subtitle, fill=TEXT_SEC, font=fonts["sub"])

        # Top-right Act label + crisp editorial pill badge
        tw = d.textlength(act_label, font=fonts["act"])
        d.text((W - 64 - tw, 44), act_label, fill=act_color, font=fonts["act"])
        bw = d.textlength(badge_text, font=fonts["badge"]) + 40
        bx0 = int(W - 64 - bw)
        d.rounded_rectangle([(bx0, 90), (W - 64, 130)], radius=20, fill=badge_bg, outline=badge_outline, width=2)
        d.text((bx0 + 20, 97), badge_text, fill=badge_fg, font=fonts["badge"])

        # Paste pure Light-Mode Emerald-Teal + Coral-Crimson + Amber bookshelf into light editorial card!
        shelf_im = _render_shelf_image(shelf_base, g_glow, r_glow, shelf_boundary, 1280, 960)
        frame.paste(shelf_im, (128, 242))
        d = ImageDraw.Draw(frame)
        # Crisp subtle hairline border matching editorial cards
        d.rectangle([(128, 242), (1408, 1202)], outline=BORDER_RGB, width=2)

        # Clean light frosted pills inside top of shelf
        lp_w = int(d.textlength(shelf_left_pill, font=fonts["pill_sm"]) + 38)
        d.rounded_rectangle([(148, 260), (148 + lp_w, 306)], radius=10, fill=(255, 255, 255), outline=EMERALD, width=2)
        d.text((167, 272), shelf_left_pill, fill=EMERALD_DARK, font=fonts["pill_sm"])
        rp_w = int(d.textlength(shelf_right_pill, font=fonts["pill_sm"]) + 38)
        d.rounded_rectangle([(1388 - rp_w, 260), (1388, 306)], radius=10, fill=(255, 255, 255), outline=CRIMSON, width=2)
        d.text((1388 - rp_w + 19, 272), shelf_right_pill, fill=CRIMSON_DARK, font=fonts["pill_sm"])

        # Card 1: Crisp editorial KPI readouts + sparkline
        cur_fill = float(fill_ys[-1]) if len(fill_ys) else 0.0
        cur_fl = 100.0 * (float(floor_ys[-1]) if len(floor_ys) else 0.0)
        fc = EMERALD if cur_fill >= 145 else CRIMSON
        flc = CRIMSON if cur_fl >= 23 else EMERALD

        d.text((1516, 220), f"{cur_fill:3.0f}", fill=fc, font=fonts["kpi"])
        d.text((1614, 240), "/ 512 surviving neurons", fill=TEXT_SEC, font=fonts["kpi_unit"])
        d.text((1968, 220), f"{cur_fl:4.1f}%", fill=flc, font=fonts["kpi"])
        d.text((2132, 240), "routed to dead experts", fill=TEXT_SEC, font=fonts["kpi_unit"])

        _draw_sparkline(d, (1516, 286, 2460, 474), xs, fill_ys, floor_ys, max_x, fonts)

        # Card 2: The Librarian light-mode sleek rounded progress bars
        best_i = int(np.argmin(lib_floors)) if highlight_lib else int(np.argmax(lib_vals))
        bar_x0, bar_x1 = 1680, 2178
        bar_max_w = bar_x1 - bar_x0
        for i, lbl in enumerate(dom_labels):
            by = 594 + i * 46
            v = lib_vals[i]
            flp = lib_floors[i]
            if highlight_lib:
                frac = max(0.08, min(1.0, (100.0 - flp - 58.0) / 25.0))
            else:
                frac = max(0.02, min(1.0, v / 215.0))
            bw_px = int(frac * bar_max_w)
            is_win = highlight_lib and (i == best_i)
            lbl_col = EMERALD if is_win else (CRIMSON if (highlight_lib and i == 0) else TEXT_PRI)
            d.text((1516, by + 2), lbl, fill=lbl_col, font=fonts["bar_lbl"])
            d.rounded_rectangle([(bar_x0, by + 4), (bar_x1, by + 30)], radius=13, fill=TRACK_BG)
            if is_win:
                bcol = EMERALD
            elif i == 0:
                bcol = SKY if not highlight_lib else CRIMSON
            else:
                bcol = BAR_MUTED
            d.rounded_rectangle([(bar_x0, by + 4), (bar_x0 + max(26, bw_px), by + 30)], radius=13, fill=bcol)
            val_str = f"{v:3.0f} neurons · {flp:2.0f}% dead"
            val_col = EMERALD if is_win else (CRIMSON if (highlight_lib and i == 0) else TEXT_SEC)
            d.text((bar_x1 + 16, by + 4), val_str, fill=val_col, font=fonts["bar_val"])

        # Card 3: Crisp Editorial Light Mode SF Mono Terminal
        p_lines = textwrap.wrap(_sanitize_mono(f"> {prompt_text}"), width=66)[:2]
        ty = 998
        for ln in p_lines:
            d.text((1516, ty), ln, fill=SKY, font=fonts["term_p"])
            ty += 30
        ty += 12
        s_lines: List[str] = []
        for raw_ln in _sanitize_mono(stream_text).splitlines():
            if not raw_ln.strip():
                s_lines.append("")
            else:
                s_lines.extend(textwrap.wrap(raw_ln, width=66))
        for ln in s_lines[-9:]:
            d.text((1516, ty), ln, fill=stream_color, font=fonts["term"])
            ty += 29

        return frame

    # Pipe 2560x1440 RGB24 @ 60 FPS + synced 48kHz stereo WAV straight into libx264 + AAC 256k!
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium",
        "-c:a", "aac", "-b:a", "256k", "-ar", str(SR),
        "-shortest", "-movflags", "+faststart", str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total_frames = 0
    last_frame_arr: np.ndarray | None = None

    def _push(im: Image.Image) -> np.ndarray:
        nonlocal total_frames, last_frame_arr
        arr = np.asarray(im, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
        total_frames += 1
        last_frame_arr = arr
        return arr

    def _crossfade(prev_arr: np.ndarray, next_im: Image.Image, n_fade: int) -> None:
        nonlocal total_frames, last_frame_arr
        nxt = np.asarray(next_im, dtype=np.float32)
        prv = prev_arr.astype(np.float32)
        for k in range(1, n_fade + 1):
            a = _ease_out_cubic(k / n_fade)
            blend = np.clip((1.0 - a) * prv + a * nxt, 0, 255).astype(np.uint8)
            proc.stdin.write(blend.tobytes())
            total_frames += 1
            last_frame_arr = blend

    def _run_act(
        n_steps: int,
        fills: np.ndarray,
        floors: np.ndarray,
        g_imp: List[np.ndarray],
        r_imp: List[np.ndarray],
        m_entry: Dict[str, Any],
        act_label: str,
        act_color: Tuple[int, int, int],
        story_subtitle: str,
        badge_run: str,
        badge_end: str,
        badge_end_bg: Tuple[int, int, int],
        badge_end_fg: Tuple[int, int, int],
        badge_end_out: Tuple[int, int, int],
        stream_col: Tuple[int, int, int],
        n_frames: int,
        n_hold: int,
        prev_lib: Tuple[List[float], List[float]],
        fade_in: int = 0,
    ) -> Tuple[List[float], List[float]]:
        cum_texts = m_entry["tokens"]
        target_ch, target_fl = _lib_vec(m_entry)
        g_glow = np.zeros((40, 256), dtype=np.float32)
        r_glow = np.zeros((40, 256), dtype=np.float32)
        g_ema = np.zeros((40, 256), dtype=np.float32)
        r_ema = np.zeros((40, 256), dtype=np.float32)
        last_tok = -1

        for fi in range(n_frames + n_hold):
            u = _ease_out_cubic(fi / 36.0)
            cur_ch = [prev_lib[0][k] + u * (target_ch[k] - prev_lib[0][k]) for k in range(6)]
            cur_fl = [prev_lib[1][k] + u * (target_fl[k] - prev_lib[1][k]) for k in range(6)]
            if fi < n_frames:
                g_glow *= 0.915
                r_glow *= 0.915
                prog = (fi / max(n_frames - 1, 1)) * (n_steps - 1)
                t_idx = int(prog)
                frac = prog - t_idx
                while last_tok < t_idx:
                    last_tok += 1
                    g_glow = np.minimum(1.0, g_glow + g_imp[last_tok])
                    r_glow = np.minimum(1.0, r_glow + r_imp[last_tok])
                    g_ema = 0.96 * g_ema + 0.04 * g_imp[last_tok]
                    r_ema = 0.96 * r_ema + 0.04 * r_imp[last_tok]
                t_next = min(t_idx + 1, n_steps - 1)
                xs = np.append(np.arange(t_idx + 1, dtype=np.float32), prog)
                fy = np.append(fills[: t_idx + 1], fills[t_idx] + frac * (fills[t_next] - fills[t_idx]))
                fly = np.append(floors[: t_idx + 1], floors[t_idx] + frac * (floors[t_next] - floors[t_idx]))
                cur_text = cum_texts[min(max(t_idx - 1, 0), len(cum_texts) - 1)] if (t_idx > 0 and cum_texts) else "(prefill pass...)"
                g_disp = np.minimum(1.0, g_glow + 0.35 * g_ema)
                r_disp = np.minimum(1.0, r_glow + 0.35 * r_ema)
                done = False
            else:
                pulse = 0.88 + 0.12 * np.sin(2 * np.pi * (fi - n_frames) / 55.0)
                g_disp = np.minimum(1.0, (0.75 * g_glow + 0.90 * g_ema) * pulse)
                r_disp = np.minimum(1.0, (0.75 * r_glow + 0.90 * r_ema) * pulse)
                xs = np.arange(n_steps, dtype=np.float32)
                fy, fly = fills, floors
                cur_text = cum_texts[min(n_steps - 1, len(cum_texts) - 1)] if cum_texts else ""
                done = True

            im = _compose_frame(
                base_math, bound_math,
                "INTACT MATH EXPERTS", "PRUNED EMPTY EXPERTS (53.5%)",
                g_disp, r_disp, act_label, act_color, story_subtitle,
                badge_end if done else badge_run,
                badge_end_bg if done else (241, 245, 249),
                badge_end_fg if done else TEXT_SEC,
                badge_end_out if done else BORDER_RGB,
                m_entry["prompt"], cur_text, stream_col,
                xs, fy, fly, float(max(30, n_steps)),
                cur_ch, cur_fl, highlight_lib=False,
            )
            if fi == 0 and fade_in > 0 and last_frame_arr is not None:
                _crossfade(last_frame_arr, im, n_fade=fade_in)
            else:
                _push(im)
        return target_ch, target_fl

    # Act 1: In-domain Math -> SOLVED FINAL: 6
    lib_cur = _run_act(
        n1, f1, fl1, g1, r1, meta["in_domain_math"],
        act_label="ACT 1 · IN-DOMAIN MATH", act_color=EMERALD,
        story_subtitle="In-domain math on the 5.97B Math Cartridge: router lands on intact teal experts -> solves cleanly",
        badge_run="INTACT EXPERTS ACTIVE", badge_end="SOLVED · FINAL: 6 (CLEAN EOS)",
        badge_end_bg=EMERALD_SOFT, badge_end_fg=EMERALD_DARK, badge_end_out=EMERALD_HI,
        stream_col=TEXT_PRI,
        n_frames=n1_play, n_hold=n1_hold,
        prev_lib=([0.0] * 6, [30.0] * 6), fade_in=0,
    )

    # Act 2: Out-of-domain Poem -> TRAPPED IN <think> LOOP
    lib_cur = _run_act(
        n2, f2, fl2, g2, r2, meta["ood_midnight_bakery"],
        act_label="ACT 2 · OUT-OF-DOMAIN POEM", act_color=CRIMSON,
        story_subtitle="Out-of-domain poem on the Math Cartridge: untouched 35B router hits pruned empty experts (red) -> <think> loop",
        badge_run="HITTING PRUNED EMPTY EXPERTS", badge_end="TRAPPED IN <think> LOOP",
        badge_end_bg=CRIMSON_SOFT, badge_end_fg=CRIMSON_DARK, badge_end_out=CRIMSON_HI,
        stream_col=CRIMSON_DARK,
        n_frames=n2_play, n_hold=n2_hold,
        prev_lib=lib_cur, fade_in=fade2,
    )

    # Act 3: The Librarian 0-Token Hot-Swap into REAL 6b_creative bookshelf!
    ood_sc = meta["ood_midnight_bakery"]["prefill_scores"]
    ratio_safer = fl_m[1:20].mean() / max(fl_c[1:20].mean(), 1e-4)
    verdict = (
        "[THE LIBRARIAN · 0 TOKENS GENERATED]\n"
        f"  Math cartridge prefill    : {ood_sc['math']['mean_kept_ch']:.0f} neurons · {100*ood_sc['math']['floor_le2_mass']:.1f}% dead  (ABORT)\n"
        f"  Creative cartridge prefill: {ood_sc['creative']['mean_kept_ch']:.0f} neurons · {100*ood_sc['creative']['floor_le2_mass']:.1f}% dead  (#1 MATCH)\n\n"
        "-> Hot-swapped to Creative cartridge BEFORE token 1!\n"
        f"   Dead-expert hits drop {100*fl_m[1:20].mean():.1f}% -> {100*fl_c[1:20].mean():.1f}% ({ratio_safer:.1f}x safer)\n"
        f"   0-tok OOD AUROC: {ood_auc:.3f}  |  6-way route: {100*router_acc:.1f}%  |  120 KB"
    )
    g_sw = np.zeros((40, 256), dtype=np.float32)
    r_sw = np.zeros((40, 256), dtype=np.float32)
    g_sw_ema = np.zeros((40, 256), dtype=np.float32)
    r_sw_ema = np.zeros((40, 256), dtype=np.float32)
    last_sw = 0
    for fi in range(n3_play + n3_hold):
        if fi < n3_play:
            g_sw *= 0.92
            r_sw *= 0.92
            prog = 1.0 + (fi / max(n3_play - 1, 1)) * (len(f_c) - 2)
            ti = int(prog)
            frac = prog - ti
            while last_sw < ti:
                last_sw += 1
                g_sw = np.minimum(1.0, g_sw + g_c[last_sw])
                r_sw = np.minimum(1.0, r_sw + r_c[last_sw])
                g_sw_ema = 0.90 * g_sw_ema + 0.10 * g_c[last_sw]
                r_sw_ema = 0.90 * r_sw_ema + 0.10 * r_c[last_sw]
            tn = min(ti + 1, len(f_c) - 1)
            xs = np.append(np.arange(ti, dtype=np.float32), prog - 1.0)
            fy = np.append(f_c[1 : ti + 1], f_c[ti] + frac * (f_c[tn] - f_c[ti]))
            fly = np.append(fl_c[1 : ti + 1], fl_c[ti] + frac * (fl_c[tn] - fl_c[ti]))
            g_d = np.minimum(1.0, g_sw + 0.45 * g_sw_ema)
            r_d = np.minimum(1.0, r_sw + 0.45 * r_sw_ema)
        else:
            pulse = 0.88 + 0.12 * np.sin(2 * np.pi * (fi - n3_play) / 55.0)
            g_d = np.minimum(1.0, (0.75 * g_sw + 0.95 * g_sw_ema) * pulse)
            r_d = np.minimum(1.0, (0.75 * r_sw + 0.95 * r_sw_ema) * pulse)
            xs = np.arange(len(f_c) - 1, dtype=np.float32)
            fy, fly = f_c[1:], fl_c[1:]

        im = _compose_frame(
            base_creative, bound_creative,
            "SWAPPED: CREATIVE EXPERTS", "PRUNED EMPTY EXPERTS (48.0%)",
            g_d, r_d,
            act_label="ACT 3 · THE LIBRARIAN (0-TOKEN SWAP)", act_color=SKY,
            story_subtitle=f"Fix: score the prompt at token 0 across 6 lookup tables (120 KB), swap to Creative -> dead-expert hits drop {ratio_safer:.1f}x",
            badge_text="AUTO-ROUTED TO CREATIVE",
            badge_bg=EMERALD_SOFT, badge_fg=EMERALD_DARK, badge_outline=EMERALD_HI,
            prompt_text=meta["ood_midnight_bakery"]["prompt"],
            stream_text=verdict, stream_color=EMERALD_DARK,
            xs=xs, fill_ys=fy, floor_ys=fly, max_x=float(len(f_c) - 2),
            lib_vals=lib_cur[0], lib_floors=lib_cur[1], highlight_lib=True,
        )
        if fi == 0 and last_frame_arr is not None:
            _crossfade(last_frame_arr, im, n_fade=fade3)
        else:
            _push(im)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}")
    print(f"DONE light-mode 1440p60+audio master: {OUT_MP4} ({total_frames} frames = {total_frames/FPS:.1f}s @ 60fps)")


if __name__ == "__main__":
    main()
