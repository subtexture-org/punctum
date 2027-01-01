"""Punctum Phase 2/3 Forge-Neo extension: Krea2 spoke encoders, Two-Stage UNLOCK steering, and DiT mid-block capture.

Install by copying or symlinking `extensions/punctum-steer/` into `forge-neo/extensions/punctum-steer/`.
When disabled (default) or `eta == 0.0` and `_dit_eta == 0.0` with no capture requested, rendering is
bit-for-bit identical to stock Krea2.

Provides:
  1. `POST /sdapi/v1/punctum-encode` — extracts pooled Krea2 `Qwen3-VL-4B` conditioning embeddings
     from the already-loaded `Krea2` text encoder (`KREA2_TAP_LAYERS = [2,5,8,11,14,17,20,23,26,29,32,35]`,
     hidden dim 2560) for anchor calibration against Punctum's `M_core`.
  2. `POST /sdapi/v1/punctum-dit` — retrieves and pops opt-in mid-block `SingleStreamDiT` latent
     descriptors captured during a `txt2img` job without writing large blobs into PNG metadata.
  3. AlwaysOnScript `"Punctum Steer"` — applies Stage 1 norm-preserving spherical rotation (`UNLOCK`)
     to Krea2 positive conditioning tokens `[seq, 12, 2560]` on selected tap layer(s) before sampling,
     optionally applies Stage 2 norm-preserving spherical rotation to mid-block `SingleStreamDiT`
     spatial image tokens (`dit_<block>` keys, e.g. `dit_13`, `dit_19` at steps `2..5` for `S_vis`
     visual-craft shell steering), stamps `_meta` provenance, and optionally captures cloned
     `SingleStreamDiT` block descriptors at selected steps.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any
import urllib.parse
import urllib.request
import weakref

import gradio as gr
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from modules import prompt_parser, script_callbacks, scripts, shared

EXTENSION_VERSION = "0.4.6"
KREA2_TAP_LAYERS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
DEFAULT_TAPS = [7, 8, 9, 10]  # layers [23, 26, 29, 32] (64%-89% depth)
DEFAULT_DIT_STEER_STEPS = [2, 3, 4, 5]  # mid-denoising visual craft window (skip step 1 & steps 6..8)
DEFAULT_INLINE_ETA = 0.20
DEFAULT_INLINE_DIT_ETA = 0.00
MAX_STEER_ETA = 1.00
STEER_TOKEN_CHUNK = 2048  # caps transient fp32 VRAM in DiT steering to <64 MB so Forge never drops into CPU offload
MAX_DIT_CAPTURES = 64

_PUNCTUM_TAG_RE = re.compile(r"<punctum:([^<>]+)>", re.IGNORECASE)
_PRESET_LOCK = threading.Lock()
_PRESET_CACHE: dict[str, tuple[int, dict[str, Any]]] = {}

_DIT_LOCK = threading.Lock()
_DIT_CAPTURES: OrderedDict[str, dict[str, Any]] = OrderedDict()

_STATE_LOCK = threading.Lock()
_GLOBAL_SCHEDULE_BACKUPS: list[tuple[list[Any], list[Any]]] = []
_GLOBAL_DIT_HANDLES: list[Any] = []


def _store_dit_capture(capture_id: str, record: dict[str, Any]) -> None:
    with _DIT_LOCK:
        _DIT_CAPTURES[capture_id] = record
        _DIT_CAPTURES.move_to_end(capture_id)
        while len(_DIT_CAPTURES) > MAX_DIT_CAPTURES:
            _DIT_CAPTURES.popitem(last=False)


def _pop_dit_capture(capture_id: str, pop: bool = True) -> dict[str, Any] | None:
    with _DIT_LOCK:
        if pop:
            return _DIT_CAPTURES.pop(capture_id, None)
        return _DIT_CAPTURES.get(capture_id)


def _infer_latent_hw(p, x: torch.Tensor | None) -> tuple[int, int, int, int]:
    """Infer `(bsz, channels, lat_h, lat_w)` supporting both 4-D and Krea2 5-D `[B, C, 1, H, W]` latents."""
    if isinstance(x, torch.Tensor) and x.ndim >= 4:
        bsz = int(x.shape[0])
        channels = int(x.shape[1])
        lat_h = int(x.shape[-2])
        lat_w = int(x.shape[-1])
        return bsz, channels, lat_h, lat_w
    bsz = int(getattr(p, "batch_size", 1))
    channels = 16
    lat_h = int(getattr(p, "height", 1024)) // 8
    lat_w = int(getattr(p, "width", 1024)) // 8
    return bsz, channels, lat_h, lat_w


def _make_step_reader(p):
    """Build a zero-strong-reference step reader using a weakref to `p` so hook closures never pin `p` in RAM."""
    p_ref = weakref.ref(p)

    def read_step(fallback_call_index: int) -> int:
        p_obj = p_ref()
        if p_obj is not None:
            sampler = getattr(p_obj, "sampler", None)
            wrap_cfg = getattr(sampler, "model_wrap_cfg", None)
            cfg_step = getattr(wrap_cfg, "step", None)
            if isinstance(cfg_step, int) and cfg_step >= 0:
                return cfg_step + 1
        return fallback_call_index

    return read_step


def _pool_dit_image_tokens(
    img_tokens: torch.Tensor,
    h_grid: int,
    w_grid: int,
    include_std: bool = True,
    include_quad: bool = True,
) -> dict[str, list[str]]:
    """Compute compact f16le descriptors from `[B, h*w, D]` float32 image tokens.

    Assumes `img_tokens` is already a detached float32 copy so downstream in-place
    DiT block updates (`addcmul_`) cannot mutate it.
    """
    bsz, _imglen, dim = img_tokens.shape
    grid = img_tokens.reshape(bsz, h_grid, w_grid, dim)
    g_mean = grid.mean(dim=(1, 2)).cpu().numpy()  # [B, D]
    entry: dict[str, list[str]] = {
        "mean": [_encode_f16le_b64(g_mean[i]) for i in range(bsz)],
    }
    if include_std:
        g_std = grid.std(dim=(1, 2), unbiased=False).cpu().numpy()  # [B, D]
        entry["std"] = [_encode_f16le_b64(g_std[i]) for i in range(bsz)]
    if include_quad and h_grid >= 2 and w_grid >= 2:
        hm = h_grid // 2
        wm = w_grid // 2
        quads = torch.stack(
            [
                grid[:, :hm, :wm, :].mean(dim=(1, 2)),
                grid[:, :hm, wm:, :].mean(dim=(1, 2)),
                grid[:, hm:, :wm, :].mean(dim=(1, 2)),
                grid[:, hm:, wm:, :].mean(dim=(1, 2)),
            ],
            dim=1,
        )  # [B, 4, D]
        # Down-pool each quadrant along channel groups so 4 quadrants stay compact (2048-d for D=6144).
        if dim % 12 == 0:
            quads = quads.reshape(bsz, 4, dim // 12, 12).mean(dim=-1)
        quads_np = quads.reshape(bsz, -1).cpu().numpy()
        entry["quad"] = [_encode_f16le_b64(quads_np[i]) for i in range(bsz)]
    return entry


def _encode_f16le_b64(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype="<f2")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_f16le_b64(b64: str) -> torch.Tensor:
    raw = base64.b64decode(b64.strip())
    if len(raw) == 0 or len(raw) % 2 != 0:
        raise ValueError(f"invalid f16le byte length: {len(raw)}")
    arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite value in steering vector")
    return torch.from_numpy(arr.copy())


def _spherical_steer_tokens(
    tokens: torch.Tensor, steer_unit: torch.Tensor, eta: float, replace_mode: bool = False
) -> torch.Tensor:
    """Apply norm-preserving tangential rotation (or pure direction replacement) on S^{D-1} to `[N, D]`.

    Processes in fixed `STEER_TOKEN_CHUNK` row slices under `torch.no_grad()` so large
    2K/batch DiT spatial token matrices (`N ~ 12k..50k, D = 6144`) never spike PyTorch's
    CUDA caching allocator or push Forge-Neo into partial CPU-offload mode.
    """
    with torch.no_grad():
        orig_dtype = tokens.dtype
        n_rows = int(tokens.shape[0])
        out = torch.empty_like(tokens)
        v = steer_unit.to(device=tokens.device, dtype=torch.float32)
        v_hat = v / torch.linalg.norm(v).clamp(min=1e-8)
        eta_f = float(eta)
        sign_f = -1.0 if eta_f < 0.0 else 1.0

        for start in range(0, n_rows, STEER_TOKEN_CHUNK):
            end = min(start + STEER_TOKEN_CHUNK, n_rows)
            h = tokens[start:end].float()
            norms = torch.linalg.norm(h, dim=-1, keepdim=True)
            active = norms.squeeze(-1) > 1e-7
            if replace_mode:
                rotated = (v_hat * sign_f).unsqueeze(0).expand_as(h) * norms
            else:
                h_hat = h / norms.clamp(min=1e-8)
                proj = (h_hat * v_hat).sum(dim=-1, keepdim=True)
                # In-place fused tangent step: rotated = h_hat + eta * (v_hat - proj * h_hat)
                rotated = h_hat.mul_(1.0 - eta_f * proj).add_(v_hat, alpha=eta_f)
                rotated.div_(torch.linalg.norm(rotated, dim=-1, keepdim=True).clamp(min=1e-8))
                rotated.mul_(norms)
            if not bool(active.all()):
                rotated = torch.where(active.unsqueeze(-1), rotated, h)
            out[start:end] = rotated.to(orig_dtype)
        return out


def _parse_steer_payload(
    vector_payload: str, tap_indices_spec: str, base_eta: float
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], float, list[int], dict[str, Any]]:
    """Parse text-encoder taps (`0..11`), optional Stage 2 DiT taps (`dit_<block>`), and `_meta`.

    JSON payload supports:
      - `"0"`..`"11"`: f16le base64 vectors for Qwen3 conditioning taps (`2560`-d)
      - `"dit_<block>"` (e.g. `"dit_13"`, `"dit_19"`): f16le base64 vectors for `SingleStreamDiT.blocks[block]` (`6144`-d)
      - `"_dit_eta"`: optional float override for Stage 2 total DiT steering strength (split across active DiT blocks)
      - `"_dit_steps"`: optional 1-indexed denoising step list (default `[2, 3, 4, 5]`)
      - `"_meta"`: optional provenance dict (`judge`, `axes`, `digest`) stamped into PNG `parameters`
      - Any other `"_*"` metadata keys are ignored cleanly.
    """
    payload = (vector_payload or "").strip()
    if not payload:
        return {}, {}, 0.0, list(DEFAULT_DIT_STEER_STEPS), {}
    if payload.startswith("{"):
        parsed = json.loads(payload)
        text_out: dict[int, torch.Tensor] = {}
        dit_out: dict[int, torch.Tensor] = {}
        dit_eta_override: float | None = None
        dit_steps: list[int] = list(DEFAULT_DIT_STEER_STEPS)
        meta: dict[str, Any] = {}
        for k, val in parsed.items():
            key = str(k).strip()
            if key == "_meta" and isinstance(val, dict):
                meta = val
                continue
            if key == "_dit_eta":
                dit_eta_override = float(val)
                continue
            if key == "_dit_steps" and isinstance(val, list):
                steps_clean = sorted({int(s) for s in val if int(s) >= 1})
                if steps_clean:
                    dit_steps = steps_clean
                continue
            if key == "_latent_init" and val is not None:
                if isinstance(val, (int, float)) and np.isfinite(float(val)):
                    meta["_latent_init"] = float(val)
                elif isinstance(val, str):
                    s_low = val.strip().lower()
                    if s_low in ("zero", "null"):
                        meta["_latent_init"] = 0.0
                    elif s_low == "black":
                        meta["_latent_init"] = -2.0
                    elif s_low == "white":
                        meta["_latent_init"] = 2.0
                    elif _is_float(s_low):
                        meta["_latent_init"] = float(s_low)
                continue
            if key == "_cond_mode" and isinstance(val, str):
                mode_low = val.strip().lower()
                if mode_low in ("rotate", "replace"):
                    meta["_cond_mode"] = mode_low
                continue
            if key == "_zero_other_taps" and isinstance(val, bool):
                meta["_zero_other_taps"] = val
                continue
            if key.startswith("_"):
                continue
            if key.startswith("dit_") and key[4:].isdigit():
                b_idx = int(key[4:])
                if 0 <= b_idx < 64:
                    dit_out[b_idx] = _decode_f16le_b64(str(val))
                continue
            if key.isdigit():
                idx = int(key)
                if 0 <= idx < len(KREA2_TAP_LAYERS):
                    text_out[idx] = _decode_f16le_b64(str(val))
        effective_dit_eta = (
            dit_eta_override
            if dit_eta_override is not None
            else (float(base_eta) * 0.5 if dit_out else 0.0)
        )
        return text_out, dit_out, effective_dit_eta, dit_steps, meta

    vec = _decode_f16le_b64(payload)
    taps = [
        int(x.strip())
        for x in (tap_indices_spec or "8").split(",")
        if x.strip().isdigit()
    ]
    taps = [t for t in taps if 0 <= t < len(KREA2_TAP_LAYERS)]
    if not taps:
        taps = [8]
    return {t: vec for t in taps}, {}, 0.0, list(DEFAULT_DIT_STEER_STEPS), {}


def _preset_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("PUNCTUM_PRESETS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))
    # extensions/punctum-steer/scripts/punctum_steer.py -> extensions/punctum-steer/presets
    ext_root = Path(__file__).resolve().parent.parent
    dirs.append(ext_root / "presets")
    home = Path.home()
    dirs.append(home / ".local" / "share" / "subtexture" / "punctum" / "presets")
    return dirs


def _is_float(s: str) -> bool:
    try:
        v = float(s)
        return bool(np.isfinite(v))
    except Exception:
        return False


def _parse_inline_tag_body(
    body: str,
) -> tuple[str, list[tuple[str, float]], float | None, float | None]:
    """Parse `<punctum:...>` inner body into `(target, axes_weights, explicit_eta, explicit_dit_eta)`.

    Supported forms:
      - `<punctum:preset>` -> target='preset', [('punctum', 0.20)], eta=0.20, dit_eta=None
      - `<punctum:preset:0.20>` -> target='preset', [('punctum', 0.20)], eta=0.20, dit_eta=None
      - `<punctum:preset:0.20:0.08>` (or `:0`) -> explicit Stage 1 eta + Stage 2 dit_eta
      - `<punctum:preset:arousal>` -> single named axis at default eta 0.20
      - `<punctum:preset:arousal=0.18,weirdness=0.10>` (optional trailing `:0.08` or `:dit=0.08`)
    """
    parts = [p.strip() for p in body.split(":") if p.strip() != ""]
    if not parts:
        raise ValueError("empty <punctum:...> tag")
    target = parts[0]
    if len(parts) == 1:
        return target, [("punctum", DEFAULT_INLINE_ETA)], DEFAULT_INLINE_ETA, None

    explicit_dit_eta: float | None = None
    rest = parts[1:]

    # Check optional trailing `dit=<val>` or third positional float `<eta>:<dit_eta>`
    if len(rest) >= 2 and rest[-1].lower().startswith("dit="):
        explicit_dit_eta = float(rest[-1].split("=", 1)[1])
        rest = rest[:-1]
    elif len(rest) == 2 and _is_float(rest[0]) and _is_float(rest[1]):
        eta_val = float(rest[0])
        explicit_dit_eta = float(rest[1])
        return target, [("punctum", eta_val)], eta_val, explicit_dit_eta
    elif len(rest) == 2 and not _is_float(rest[0]) and _is_float(rest[1]):
        # e.g. `<punctum:preset:arousal:0.18>` or `<punctum:preset:arousal=0.18,weirdness=0.10:0.06>`
        if "=" in rest[0] or "," in rest[0]:
            explicit_dit_eta = float(rest[1])
            rest = [rest[0]]
        else:
            ax_name = rest[0].lower()
            eta_val = float(rest[1])
            return target, [(ax_name, eta_val)], eta_val, None
    elif len(rest) == 3 and not _is_float(rest[0]) and _is_float(rest[1]) and _is_float(rest[2]):
        # e.g. `<punctum:preset:arousal:0.20:0.08>`
        ax_name = rest[0].lower()
        eta_val = float(rest[1])
        explicit_dit_eta = float(rest[2])
        return target, [(ax_name, eta_val)], eta_val, explicit_dit_eta

    spec = rest[0]
    if _is_float(spec):
        eta_val = float(spec)
        return target, [("punctum", eta_val)], eta_val, explicit_dit_eta

    axes_weights: list[tuple[str, float]] = []
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" in tok:
            k_ax, v_str = tok.split("=", 1)
            axes_weights.append((k_ax.strip().lower(), float(v_str.strip())))
        else:
            axes_weights.append((tok.lower(), DEFAULT_INLINE_ETA))
    if not axes_weights:
        axes_weights = [("punctum", DEFAULT_INLINE_ETA)]
    return target, axes_weights, None, explicit_dit_eta


def _load_preset_file(target: str) -> dict[str, Any] | None:
    safe_slug = target.strip().strip("/").replace("/", "__")
    candidates = [f"{safe_slug}.json"]
    if "/" in target:
        short = target.rsplit("/", 1)[-1].strip()
        if short:
            candidates.append(f"{short}.json")
    for d in _preset_search_dirs():
        for fname in candidates:
            p = d / fname
            if p.is_file():
                key = str(p)
                mtime_ns = p.stat().st_mtime_ns
                with _PRESET_LOCK:
                    cached = _PRESET_CACHE.get(key)
                    if cached is not None and cached[0] == mtime_ns:
                        return cached[1]
                loaded = json.loads(p.read_text(encoding="utf-8"))
                with _PRESET_LOCK:
                    _PRESET_CACHE[key] = (mtime_ns, loaded)
                return loaded
    return None


def _resolve_from_preset(
    preset: dict[str, Any],
    target: str,
    axes_weights: list[tuple[str, float]],
    explicit_eta: float | None,
    explicit_dit_eta: float | None,
) -> tuple[float, str, str]:
    """Blend per-axis Stage 1 (`taps`) and Stage 2 (`dit`) vectors from a local preset file."""
    axes_dict = preset.get("axes") or {}
    for ax_name, _w in axes_weights:
        if ax_name not in axes_dict:
            raise ValueError(
                f"Preset '{target}' has no axis '{ax_name}' (available: {', '.join(sorted(axes_dict.keys()))})"
            )

    blended_taps: dict[str, np.ndarray] = {}
    blended_dit: dict[str, np.ndarray] = {}
    active_specs: list[str] = []
    sq_weight_sum = 0.0

    for ax_name, w in axes_weights:
        active_specs.append(f"{ax_name}:{w:.2f}")
        if abs(w) < 1e-7:
            continue
        ax_entry = axes_dict[ax_name]
        sq_weight_sum += w * w
        for t_key, b64 in (ax_entry.get("taps") or {}).items():
            vec = _decode_f16le_b64(b64).numpy()
            blended_taps[t_key] = blended_taps.get(t_key, np.zeros_like(vec)) + float(w) * vec

    # Orient blended_dit cleanly: when explicit_dit_eta is supplied on a single axis (including
    # when Stage 1 weight is 0 or negative, e.g. `<punctum:preset:0:0.15>` or `<punctum:preset:-0.20:-0.10>`),
    # use the positive axis shell direction so `explicit_dit_eta`'s sign directly controls Stage 2 direction.
    if explicit_dit_eta is not None and len(axes_weights) == 1:
        ax_entry = axes_dict[axes_weights[0][0]]
        for d_key, b64 in (ax_entry.get("dit") or {}).items():
            vec = _decode_f16le_b64(b64).numpy()
            blended_dit[d_key] = vec.copy()
    else:
        for ax_name, w in axes_weights:
            eff_w = 1.0 if (abs(w) < 1e-7 and explicit_dit_eta is not None) else float(w)
            if abs(eff_w) < 1e-7:
                continue
            ax_entry = axes_dict[ax_name]
            for d_key, b64 in (ax_entry.get("dit") or {}).items():
                vec = _decode_f16le_b64(b64).numpy()
                blended_dit[d_key] = blended_dit.get(d_key, np.zeros_like(vec)) + eff_w * vec

    natural_eta = float(sq_weight_sum ** 0.5)
    # Sign of single-axis negative weight (e.g. `<punctum:preset:-0.20>`) is already baked into
    # `float(w) * vec`, so `final_eta` stays positive when `explicit_eta` is negative.
    final_eta = abs(explicit_eta) if explicit_eta is not None else natural_eta
    final_eta = max(-MAX_STEER_ETA, min(MAX_STEER_ETA, final_eta))
    if not blended_taps:
        final_eta = 0.0

    if explicit_dit_eta is not None:
        final_dit_eta = max(-MAX_STEER_ETA, min(MAX_STEER_ETA, float(explicit_dit_eta)))
    elif blended_dit and abs(final_eta) >= 1e-6 and abs(DEFAULT_INLINE_DIT_ETA) >= 1e-6:
        scale = abs(final_eta) / DEFAULT_INLINE_ETA
        final_dit_eta = round(min(MAX_STEER_ETA, DEFAULT_INLINE_DIT_ETA * scale), 4)
    else:
        final_dit_eta = 0.0

    # Clean zero-steer tag (e.g. `<punctum:preset:0>` or `<punctum:preset:0:0>`): strip tag without error.
    if abs(final_eta) < 1e-6 and abs(final_dit_eta) < 1e-6:
        return 0.0, "", "8"

    vmap: dict[str, Any] = {}
    tap_ids: list[int] = []
    h = hashlib.sha256()
    judge_label = str(preset.get("judge") or target)
    axes_label = ",".join(active_specs)
    h.update(judge_label.encode("utf-8"))
    h.update(axes_label.encode("utf-8"))

    if abs(final_eta) >= 1e-6:
        for t_key in sorted(blended_taps.keys(), key=lambda s: int(s)):
            arr = blended_taps[t_key]
            nm = float(np.linalg.norm(arr))
            if nm <= 1e-8:
                continue
            b64 = _encode_f16le_b64(arr / nm)
            vmap[t_key] = b64
            tap_ids.append(int(t_key))
            h.update(t_key.encode("utf-8"))
            h.update(b64.encode("ascii"))

    if abs(final_dit_eta) >= 1e-6 and blended_dit:
        for d_key in sorted(blended_dit.keys()):
            arr = blended_dit[d_key]
            nm = float(np.linalg.norm(arr))
            if nm <= 1e-8:
                continue
            b64 = _encode_f16le_b64(arr / nm)
            key_out = d_key if d_key.startswith("dit_") else f"dit_{d_key}"
            vmap[key_out] = b64
            h.update(key_out.encode("utf-8"))
            h.update(b64.encode("ascii"))
        vmap["_dit_eta"] = round(final_dit_eta, 4)
        vmap["_dit_steps"] = list(preset.get("ditSteps") or DEFAULT_DIT_STEER_STEPS)

    digest = h.hexdigest()[:12]
    meta_obj: dict[str, Any] = {
        "judge": judge_label,
        "axes": axes_label,
        "digest": digest,
    }
    if preset.get("bridgeDigest"):
        meta_obj["bridgeDigest"] = preset["bridgeDigest"]
    if preset.get("ditBridgeDigest") and abs(final_dit_eta) >= 1e-6:
        meta_obj["ditBridgeDigest"] = preset["ditBridgeDigest"]
    vmap["_meta"] = meta_obj
    taps_csv = ",".join(str(t) for t in tap_ids) if tap_ids else "8"
    return final_eta, json.dumps(vmap), taps_csv


def _resolve_inline_punctum_tag(body: str) -> tuple[float, str, str]:
    """Resolve `<punctum:...>` from local `presets/*.json` first, then `PUNCTUM_URL` if set."""
    target, axes_weights, explicit_eta, explicit_dit_eta = _parse_inline_tag_body(body)
    preset = _load_preset_file(target)
    if preset is not None:
        return _resolve_from_preset(preset, target, axes_weights, explicit_eta, explicit_dit_eta)

    punctum_url = os.environ.get("PUNCTUM_URL", "http://127.0.0.1:7404").rstrip("/")
    org_store = target if "/" in target else f"roland/{target}"
    axes_q = ",".join(f"{a}:{w}" for a, w in axes_weights)
    qs: dict[str, str] = {"axes": axes_q}
    if explicit_eta is not None:
        qs["eta"] = str(explicit_eta)
    if explicit_dit_eta is not None:
        qs["ditEta"] = str(explicit_dit_eta)
    url = f"{punctum_url}/punctum/{org_store}/krea2/steer?{urllib.parse.urlencode(qs)}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    taps_csv = ",".join(str(t) for t in (data.get("taps") or [8]))
    return float(data["eta"]), str(data["vectorMapJson"]), taps_csv


def _strip_punctum_tags(text: str) -> tuple[str, list[str]]:
    found = [m.group(1).strip() for m in _PUNCTUM_TAG_RE.finditer(text or "")]
    if not found:
        return text, []
    cleaned = _PUNCTUM_TAG_RE.sub("", text)
    cleaned = re.sub(r"  +", " ", cleaned).strip()
    return cleaned, found


def _scrub_cond_container(cond_obj: Any) -> None:
    """Replace any steered tensor inside a cached conditioning container with its `_punctum_unsteered` source."""
    if cond_obj is None:
        return

    def scrub_schedules(schedules: list[Any]) -> None:
        for idx, sc in enumerate(schedules):
            cond = getattr(sc, "cond", None)
            if isinstance(cond, torch.Tensor):
                orig = getattr(cond, "_punctum_unsteered", None)
                if isinstance(orig, torch.Tensor):
                    schedules[idx] = sc._replace(cond=orig)
            elif isinstance(cond, dict) and "crossattn" in cond:
                ca = cond["crossattn"]
                orig = getattr(ca, "_punctum_unsteered", None)
                if isinstance(orig, torch.Tensor):
                    new_dict = dict(cond)
                    new_dict["crossattn"] = orig
                    schedules[idx] = sc._replace(cond=new_dict)

    if hasattr(cond_obj, "batch"):
        for comps in cond_obj.batch:
            for comp in comps:
                if hasattr(comp, "schedules") and isinstance(comp.schedules, list):
                    scrub_schedules(comp.schedules)
    elif isinstance(cond_obj, list):
        for sched_list in cond_obj:
            if isinstance(sched_list, list):
                scrub_schedules(sched_list)


def _scrub_forge_cond_caches(p: Any) -> None:
    """Ensure class-level `cached_c` / `cached_hr_c` on `p` never retain a steered conditioning tensor."""
    if p is None:
        return
    cls = p.__class__
    for attr in ("cached_c", "cached_hr_c", "cached_uc", "cached_hr_uc"):
        cache_arr = getattr(cls, attr, None)
        if isinstance(cache_arr, list):
            for entry in cache_arr:
                if isinstance(entry, list) and len(entry) >= 2:
                    _scrub_cond_container(entry[1])
                elif entry is not None:
                    _scrub_cond_container(entry)


def _restore_global_schedules(p: Any = None) -> None:
    with _STATE_LOCK:
        for sched_list, original in reversed(_GLOBAL_SCHEDULE_BACKUPS):
            sched_list[:] = original
        _GLOBAL_SCHEDULE_BACKUPS.clear()
    _scrub_forge_cond_caches(p)


def _cleanup_global_dit_hooks(sd_model: Any = None) -> None:
    with _STATE_LOCK:
        for handle in _GLOBAL_DIT_HANDLES:
            try:
                handle.remove()
            except Exception:
                pass
        _GLOBAL_DIT_HANDLES.clear()
    # Defensive sweep across SingleStreamDiT blocks so hot-reloaded scripts or interrupted runs
    # can never leave an orphan `_punctum_hook` attached to the model.
    model_ref = sd_model if sd_model is not None else getattr(shared, "sd_model", None)
    forge_objects = getattr(model_ref, "forge_objects", None)
    unet_obj = getattr(forge_objects, "unet", None)
    model_obj = getattr(unet_obj, "model", None)
    dit = getattr(model_obj, "diffusion_model", None)
    blocks = getattr(dit, "blocks", None)
    if blocks is not None:
        for blk in blocks:
            fhooks = getattr(blk, "_forward_hooks", None)
            if isinstance(fhooks, dict) and fhooks:
                stale_ids = [
                    hid for hid, fn in list(fhooks.items()) if getattr(fn, "_punctum_hook", False)
                ]
                for hid in stale_ids:
                    fhooks.pop(hid, None)


class PunctumSteerScript(scripts.Script):
    def __init__(self):
        super().__init__()
        self._active_capture: dict[str, Any] | None = None

    def _restore_schedules(self, p: Any = None) -> None:
        _restore_global_schedules(p)

    def _cleanup_dit_hooks(self, p: Any = None, commit: bool = True) -> None:
        sd_model = getattr(p, "sd_model", None) if p is not None else None
        _cleanup_global_dit_hooks(sd_model)
        if commit and self._active_capture is not None:
            cid = self._active_capture.get("captureId")
            if cid:
                _store_dit_capture(str(cid), self._active_capture)
        self._active_capture = None

    def title(self):
        return "Punctum Steer"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion("Punctum Steer (UNLOCK Spherical)", open=False):
            enabled = gr.Checkbox(label="Enable Punctum Steer", value=False)
            eta = gr.Slider(
                label="Steering Strength (eta)",
                minimum=-MAX_STEER_ETA,
                maximum=MAX_STEER_ETA,
                step=0.01,
                value=0.0,
            )
            vector_b64 = gr.Textbox(
                label="Steer Vector (f16le base64 or JSON tap map)",
                value="",
                lines=1,
            )
            tap_indices = gr.Textbox(
                label="Krea2 Tap Indices (0..11, comma-separated; 8 = layer 26)",
                value="8",
                lines=1,
            )
            dit_capture_json = gr.Textbox(
                label="DiT Mid-Block Capture Config (JSON, optional)",
                value="",
                lines=1,
            )
        return [enabled, eta, vector_b64, tap_indices, dit_capture_json]

    def _attach_dit_capture(self, p, x: torch.Tensor | None, dit_capture_json: str) -> None:
        raw = (dit_capture_json or "").strip()
        if not raw:
            return
        cfg = json.loads(raw)
        capture_id = str(cfg.get("capture_id") or "").strip()
        if not capture_id:
            return
        forge_objects = getattr(p.sd_model, "forge_objects", None)
        unet_obj = getattr(forge_objects, "unet", None)
        model_obj = getattr(unet_obj, "model", None)
        dit = getattr(model_obj, "diffusion_model", None)
        blocks = getattr(dit, "blocks", None)
        if blocks is None or len(blocks) == 0:
            return

        n_blocks = len(blocks)
        req_blocks = cfg.get("blocks", [19])
        valid_blocks = sorted({int(b) for b in req_blocks if 0 <= int(b) < n_blocks})
        req_steps = cfg.get("steps", [2])
        target_steps = {int(s) for s in req_steps if int(s) >= 1}
        if not valid_blocks or not target_steps:
            return

        include_std = bool(cfg.get("include_std", True))
        include_quad = bool(cfg.get("include_quad", True))

        bsz, channels, lat_h, lat_w = _infer_latent_hw(p, x)
        h_grid = (lat_h + 1) // 2
        w_grid = (lat_w + 1) // 2
        imglen = h_grid * w_grid

        record: dict[str, Any] = {
            "captureId": capture_id,
            "numBlocks": n_blocks,
            "latentShape": [bsz, channels, lat_h, lat_w],
            "grid": [h_grid, w_grid],
            "imglen": imglen,
            "dim": None,
            "includeStd": include_std,
            "includeQuad": include_quad,
            "totalCallsByBlock": {str(b): 0 for b in valid_blocks},
            "blocks": {str(b): {} for b in valid_blocks},
        }
        self._active_capture = record
        read_step = _make_step_reader(p)

        def make_hook(block_idx: int):
            b_key = str(block_idx)

            def hook(_module, _inp, output):
                call_num = record["totalCallsByBlock"][b_key] + 1
                record["totalCallsByBlock"][b_key] = call_num
                step_num = read_step(call_num)
                if step_num not in target_steps:
                    return
                if str(step_num) in record["blocks"][b_key]:
                    return
                tensor = output[0] if isinstance(output, (tuple, list)) else output
                if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
                    return
                if int(tensor.shape[1]) < imglen:
                    return
                # SingleStreamBlock updates x in place across blocks; copy immediately to fresh fp32.
                tail = tensor[:, -imglen:, :].detach()
                img_f32 = tail.clone() if tail.dtype == torch.float32 else tail.float()
                if record["dim"] is None:
                    record["dim"] = int(img_f32.shape[-1])
                record["blocks"][b_key][str(step_num)] = _pool_dit_image_tokens(
                    img_f32,
                    h_grid=h_grid,
                    w_grid=w_grid,
                    include_std=include_std,
                    include_quad=include_quad,
                )

            setattr(hook, "_punctum_hook", True)
            return hook

        with _STATE_LOCK:
            for b_idx in valid_blocks:
                _GLOBAL_DIT_HANDLES.append(blocks[b_idx].register_forward_hook(make_hook(b_idx)))

    def _attach_dit_steer(
        self,
        p,
        x: torch.Tensor | None,
        dit_map: dict[int, torch.Tensor],
        dit_eta: float,
        dit_steps: list[int],
    ) -> list[int]:
        """Attach Stage 2 norm-preserving spherical rotation hooks on `SingleStreamDiT.blocks[b]`.

        Rotates only the trailing `imglen = h_grid * w_grid` spatial image tokens during
        mid-denoising `dit_steps` (default `[2, 3, 4, 5]`), leaving leading text tokens untouched
        and splitting `dit_eta` evenly across active DiT blocks.
        """
        if not dit_map or abs(float(dit_eta)) < 1e-6:
            return []
        forge_objects = getattr(p.sd_model, "forge_objects", None)
        unet_obj = getattr(forge_objects, "unet", None)
        model_obj = getattr(unet_obj, "model", None)
        dit = getattr(model_obj, "diffusion_model", None)
        blocks = getattr(dit, "blocks", None)
        if blocks is None or len(blocks) == 0:
            return []

        n_blocks = len(blocks)
        valid_blocks = sorted(b for b in dit_map.keys() if 0 <= b < n_blocks)
        target_steps = {int(s) for s in dit_steps if int(s) >= 1}
        if not valid_blocks or not target_steps:
            return []

        _bsz, _channels, lat_h, lat_w = _infer_latent_hw(p, x)
        h_grid = (lat_h + 1) // 2
        w_grid = (lat_w + 1) // 2
        imglen = h_grid * w_grid

        total_clamped = max(-MAX_STEER_ETA, min(MAX_STEER_ETA, float(dit_eta)))
        eta_per_block = total_clamped / float(len(valid_blocks))
        calls_by_block: dict[int, int] = {b: 0 for b in valid_blocks}
        read_step = _make_step_reader(p)

        def make_steer_hook(block_idx: int, v_vec: torch.Tensor):
            # Keep `v_vec` on CPU (`24 KB`) and move only the 6144-float vector per active step
            # so hook closures hold zero persistent GPU memory.
            v_cpu = v_vec.detach().cpu()

            def hook(_module, _inp, output):
                call_num = calls_by_block[block_idx] + 1
                calls_by_block[block_idx] = call_num
                step_num = read_step(call_num)
                if step_num not in target_steps:
                    return None
                is_tuple = isinstance(output, tuple)
                is_list = isinstance(output, list)
                tensor = output[0] if (is_tuple or is_list) else output
                if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
                    return None
                if int(tensor.shape[1]) < imglen:
                    return None
                bsz, _seq_len, dim = [int(v) for v in tensor.shape]
                if v_cpu.numel() != dim:
                    raise ValueError(
                        f"Punctum DiT Steer vector dim {v_cpu.numel()} != block {block_idx} dim {dim}"
                    )
                with torch.no_grad():
                    cloned = tensor.detach().clone()
                    tail_flat = cloned[:, -imglen:, :].reshape(-1, dim)
                    steered_tail = _spherical_steer_tokens(
                        tail_flat, v_cpu, eta_per_block
                    ).reshape(bsz, imglen, dim)
                    cloned[:, -imglen:, :] = steered_tail
                if is_tuple:
                    return (cloned, *output[1:])
                if is_list:
                    out_list = list(output)
                    out_list[0] = cloned
                    return out_list
                return cloned

            setattr(hook, "_punctum_hook", True)
            return hook

        with _STATE_LOCK:
            for b_idx in valid_blocks:
                _GLOBAL_DIT_HANDLES.append(
                    blocks[b_idx].register_forward_hook(make_steer_hook(b_idx, dit_map[b_idx]))
                )
        return valid_blocks

    def process(
        self,
        p,
        enabled=False,
        eta=0.0,
        vector_b64="",
        tap_indices="8",
        dit_capture_json="",
    ):
        """Restore any interrupted prior job BEFORE `p.setup_conds()` reads `cached_c`, then strip `<punctum:...>` tags."""
        self._restore_schedules(p)
        self._cleanup_dit_hooks(p, commit=False)
        setattr(p, "_punctum_inline_override", None)
        all_found: list[str] = []

        if isinstance(getattr(p, "prompt", None), str):
            cleaned, tags = _strip_punctum_tags(p.prompt)
            if tags:
                p.prompt = cleaned
                all_found.extend(tags)

        all_prompts = getattr(p, "all_prompts", None)
        if isinstance(all_prompts, list):
            for idx, pr in enumerate(all_prompts):
                if isinstance(pr, str):
                    cleaned, tags = _strip_punctum_tags(pr)
                    if tags:
                        all_prompts[idx] = cleaned
                        if not all_found:
                            all_found.extend(tags)

        hr_prompt = getattr(p, "hr_prompt", None)
        if isinstance(hr_prompt, str):
            cleaned, _ = _strip_punctum_tags(hr_prompt)
            p.hr_prompt = cleaned

        all_hr_prompts = getattr(p, "all_hr_prompts", None)
        if isinstance(all_hr_prompts, list):
            for idx, pr in enumerate(all_hr_prompts):
                if isinstance(pr, str):
                    cleaned, _ = _strip_punctum_tags(pr)
                    all_hr_prompts[idx] = cleaned

        if not all_found:
            return

        tag_body = all_found[0]
        raw_tag = f"<punctum:{tag_body}>"
        resolved_eta, resolved_json, resolved_taps = _resolve_inline_punctum_tag(tag_body)
        # Attach strictly to the per-job `p` object so every `n_iter` batch pass and
        # hires-fix second pass of this job sees it, while any subsequent job's fresh `p`
        # never inherits it even if this job aborts before `postprocess`.
        setattr(p, "_punctum_inline_override", (resolved_eta, resolved_json, resolved_taps, raw_tag))
        p.extra_generation_params["Punctum Tag"] = raw_tag

    def process_before_every_sampling(
        self,
        p,
        enabled=False,
        eta=0.0,
        vector_b64="",
        tap_indices="8",
        dit_capture_json="",
        **kwargs,
    ):
        # Always restore prior schedules and hooks first in case an earlier pass or job aborted mid-sample,
        # so Forge-Neo's cached_c and DiT blocks never retain stale state across passes or jobs.
        self._restore_schedules(p)
        self._cleanup_dit_hooks(p, commit=False)

        if dit_capture_json:
            self._attach_dit_capture(p, kwargs.get("x"), dit_capture_json)

        inline_ov = getattr(p, "_punctum_inline_override", None)
        if not enabled and inline_ov is not None:
            eta, vector_b64, tap_indices, _raw_tag = inline_ov
            enabled = True

        if not enabled:
            return

        steer_map, dit_map, dit_eta, dit_steps, steer_meta = _parse_steer_payload(
            vector_b64, tap_indices, float(eta)
        )

        # Optional deterministic constant latent initialization (e.g. 0.0 null, -2.0 dark, +2.0 bright).
        latent_init_val = steer_meta.get("_latent_init")
        latent_init_applied = False
        if isinstance(latent_init_val, float) and np.isfinite(latent_init_val):
            with torch.no_grad():
                for kw_name in ("x", "noise"):
                    lat_t = kwargs.get(kw_name)
                    if isinstance(lat_t, torch.Tensor):
                        lat_t.fill_(latent_init_val)
                        latent_init_applied = True
            if latent_init_applied:
                p.extra_generation_params["Punctum Latent Init"] = round(latent_init_val, 4)

        # Stage 2: Optional S_vis visual-craft shell steering on SingleStreamDiT image tokens.
        active_dit_blocks = self._attach_dit_steer(
            p, kwargs.get("x"), dit_map, dit_eta, dit_steps
        )
        if active_dit_blocks:
            p.extra_generation_params["Punctum DiT Steer Eta"] = round(
                max(-MAX_STEER_ETA, min(MAX_STEER_ETA, float(dit_eta))), 4
            )
            p.extra_generation_params["Punctum DiT Steer Blocks"] = ",".join(
                str(b) for b in active_dit_blocks
            )
            p.extra_generation_params["Punctum DiT Steer Steps"] = ",".join(
                str(s) for s in dit_steps
            )

        # Stage 1: M_core semantic steering on Qwen3 conditioning taps.
        stage1_applied = False
        replace_cond = steer_meta.get("_cond_mode") == "replace"
        zero_other_taps = bool(steer_meta.get("_zero_other_taps", False))
        eta_clamped = max(-MAX_STEER_ETA, min(MAX_STEER_ETA, float(eta)))
        if (abs(float(eta)) >= 1e-6 or replace_cond) and steer_map:
            if replace_cond and abs(eta_clamped) < 1e-6:
                eta_clamped = 1.0
            cond_obj = kwargs.get("c")
            if cond_obj is not None:
                def steer_tensor(t: torch.Tensor) -> torch.Tensor:
                    # Krea2 conditioning tensor shape: [seq, 12, 2560]
                    if (
                        not isinstance(t, torch.Tensor)
                        or t.ndim != 3
                        or t.shape[1] != len(KREA2_TAP_LAYERS)
                    ):
                        return t
                    # Always steer from the pristine unsteered Qwen3 tensor so steering can
                    # mathematically NEVER stack 1x -> 2x -> 3x across cached_c hits or batch aliases.
                    base_t = getattr(t, "_punctum_unsteered", None)
                    if not isinstance(base_t, torch.Tensor):
                        base_t = t
                    cloned = base_t.clone()
                    d_hidden = cloned.shape[2]
                    if zero_other_taps:
                        for ti_all in range(len(KREA2_TAP_LAYERS)):
                            if ti_all not in steer_map:
                                cloned[:, ti_all, :] = 0
                    for tap_idx, v in steer_map.items():
                        if v.numel() != d_hidden:
                            raise ValueError(
                                f"Punctum Steer vector dim {v.numel()} != Krea2 hidden dim {d_hidden}"
                            )
                        cloned[:, tap_idx, :] = _spherical_steer_tokens(
                            cloned[:, tap_idx, :], v, eta_clamped, replace_mode=replace_cond
                        )
                    setattr(cloned, "_punctum_unsteered", base_t)
                    return cloned

                seen_schedule_ids: set[int] = set()

                def rewrite_schedules(schedules: list[Any]) -> None:
                    sched_id = id(schedules)
                    if sched_id in seen_schedule_ids:
                        return
                    seen_schedule_ids.add(sched_id)
                    with _STATE_LOCK:
                        _GLOBAL_SCHEDULE_BACKUPS.append((schedules, list(schedules)))
                    for idx, sc in enumerate(schedules):
                        cond = sc.cond
                        if isinstance(cond, torch.Tensor):
                            new_cond = steer_tensor(cond)
                            schedules[idx] = sc._replace(cond=new_cond)
                        elif isinstance(cond, dict) and "crossattn" in cond:
                            new_dict = dict(cond)
                            new_dict["crossattn"] = steer_tensor(cond["crossattn"])
                            schedules[idx] = sc._replace(cond=new_dict)

                if hasattr(cond_obj, "batch"):
                    for comps in cond_obj.batch:
                        for comp in comps:
                            rewrite_schedules(comp.schedules)
                elif isinstance(cond_obj, list):
                    for sched_list in cond_obj:
                        if isinstance(sched_list, list):
                            rewrite_schedules(sched_list)
                stage1_applied = True
                p.extra_generation_params["Punctum Steer Eta"] = round(eta_clamped, 4)
                if replace_cond:
                    p.extra_generation_params["Punctum Cond Mode"] = "replace"
                p.extra_generation_params["Punctum Steer Taps"] = ",".join(
                    str(t) for t in sorted(steer_map.keys())
                )

        if stage1_applied or active_dit_blocks or latent_init_applied:
            p.extra_generation_params["Punctum Steer Version"] = EXTENSION_VERSION
            if steer_meta.get("judge"):
                p.extra_generation_params["Punctum Steer Judge"] = str(steer_meta["judge"])
            if steer_meta.get("axes"):
                p.extra_generation_params["Punctum Steer Axes"] = str(steer_meta["axes"])
            if steer_meta.get("digest"):
                p.extra_generation_params["Punctum Steer Digest"] = str(steer_meta["digest"])

    def post_sample(self, p, ps, *args, **kwargs):
        self._restore_schedules(p)
        self._cleanup_dit_hooks(p, commit=True)

    def postprocess_batch(self, p, *args, **kwargs):
        self._restore_schedules(p)
        self._cleanup_dit_hooks(p, commit=True)

    def postprocess(self, p, processed, *args, **kwargs):
        self._restore_schedules(p)
        self._cleanup_dit_hooks(p, commit=True)
        setattr(p, "_punctum_inline_override", None)


class PunctumEncodeRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=256)
    taps: list[int] = Field(default_factory=lambda: list(DEFAULT_TAPS))
    pool: str = Field(default="mean", description="'mean' or 'mean_eos'")


class PunctumDitFetchRequest(BaseModel):
    capture_id: str = Field(..., min_length=1)
    pop: bool = Field(default=True)


def _register_api(_demo, app: FastAPI):
    @app.post("/sdapi/v1/punctum-encode")
    def punctum_encode(req: PunctumEncodeRequest):
        sd_model = getattr(shared, "sd_model", None)
        if sd_model is None or getattr(sd_model, "text_processing_engine_qwen", None) is None:
            from modules import sd_models
            sd_models.forge_model_reload()
            sd_model = getattr(shared, "sd_model", None)
        engine = getattr(sd_model, "text_processing_engine_qwen", None)
        if engine is None:
            raise HTTPException(
                status_code=503,
                detail="Loaded checkpoint is not Krea2 (no text_processing_engine_qwen)",
            )

        valid_taps = [t for t in req.taps if 0 <= t < len(KREA2_TAP_LAYERS)]
        if not valid_taps:
            raise HTTPException(status_code=400, detail="No valid tap indices in 0..11")

        from backend import memory_management

        with torch.inference_mode():
            memory_management.load_model_gpu(sd_model.forge_objects.clip.patcher)
            # Encode one batch through the exact Krea2 Qwen3-VL-4B engine.
            zs = engine(req.prompts)

        if len(zs) != len(req.prompts):
            raise HTTPException(
                status_code=500,
                detail=f"Expected {len(req.prompts)} encoded tensors, got {len(zs)}",
            )

        dim = int(zs[0].shape[-1])
        vectors_by_tap: dict[str, list[str]] = {str(t): [] for t in valid_taps}
        for z in zs:
            # z: [seq, 12, 2560]
            zf = z.detach().float().cpu()
            for t in valid_taps:
                seq_vecs = zf[:, t, :]  # [seq, 2560]
                mean_v = seq_vecs.mean(dim=0)
                if req.pool == "mean_eos" and seq_vecs.shape[0] >= 2:
                    pre_eos = seq_vecs[-2]
                    mean_u = mean_v / torch.linalg.norm(mean_v).clamp(min=1e-8)
                    eos_u = pre_eos / torch.linalg.norm(pre_eos).clamp(min=1e-8)
                    pooled = (mean_u + eos_u) * (0.5 ** 0.5)
                else:
                    pooled = mean_v
                pooled = pooled / torch.linalg.norm(pooled).clamp(min=1e-8)
                vectors_by_tap[str(t)].append(_encode_f16le_b64(pooled.numpy()))

        return {
            "model": "qwen3vl-4b-krea2",
            "dim": dim,
            "pool": req.pool,
            "tapLayers": {str(t): KREA2_TAP_LAYERS[t] for t in valid_taps},
            "count": len(req.prompts),
            "vectorsByTap": vectors_by_tap,
        }

    @app.post("/sdapi/v1/punctum-dit")
    def punctum_dit_fetch(req: PunctumDitFetchRequest):
        rec = _pop_dit_capture(req.capture_id, pop=req.pop)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=f"No DiT capture found for capture_id={req.capture_id!r}",
            )
        return rec


script_callbacks.on_app_started(_register_api)
