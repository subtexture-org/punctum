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
import json
import threading
from typing import Any

import gradio as gr
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from modules import prompt_parser, script_callbacks, scripts, shared

EXTENSION_VERSION = "0.3.1"
KREA2_TAP_LAYERS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
DEFAULT_TAPS = [7, 8, 9, 10]  # layers [23, 26, 29, 32] (64%-89% depth)
DEFAULT_DIT_STEER_STEPS = [2, 3, 4, 5]  # mid-denoising visual craft window (skip step 1 & steps 6..8)
MAX_DIT_CAPTURES = 64

_DIT_LOCK = threading.Lock()
_DIT_CAPTURES: OrderedDict[str, dict[str, Any]] = OrderedDict()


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


def _current_denoising_step(p, fallback_call_index: int) -> int:
    """Return 1-indexed denoising step from `p.sampler.model_wrap_cfg.step` (`CFGDenoiser.step`).

    `CFGDenoiser.step` is 0-indexed throughout the entire denoiser call (shared across
    cond/uncond) and increments only at the end of the call, avoiding `shared.state.sampling_step`'s
    1-step callback lag.
    """
    sampler = getattr(p, "sampler", None)
    wrap_cfg = getattr(sampler, "model_wrap_cfg", None)
    cfg_step = getattr(wrap_cfg, "step", None)
    if isinstance(cfg_step, int) and cfg_step >= 0:
        return cfg_step + 1
    return fallback_call_index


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
    tokens: torch.Tensor, steer_unit: torch.Tensor, eta: float
) -> torch.Tensor:
    """Apply norm-preserving tangential rotation on S^{D-1} to token matrix `[seq, D]`.

    For each token h:
      h_hat = h / ||h||
      tangent = v_hat - (h_hat . v_hat) * h_hat
      h' = ||h|| * norm(h_hat + eta * tangent)

    Preserves exact per-token L2 norm ||h'||_2 == ||h||_2 to avoid saturation artifacts.
    """
    orig_dtype = tokens.dtype
    h = tokens.float()
    norms = torch.linalg.norm(h, dim=-1, keepdim=True)
    safe_norms = norms.clamp(min=1e-8)
    h_hat = h / safe_norms

    v = steer_unit.to(device=h.device, dtype=torch.float32)
    v_norm = torch.linalg.norm(v).clamp(min=1e-8)
    v_hat = v / v_norm

    proj = (h_hat * v_hat).sum(dim=-1, keepdim=True)
    tangent = v_hat - proj * h_hat
    rotated = h_hat + float(eta) * tangent
    rotated = rotated / torch.linalg.norm(rotated, dim=-1, keepdim=True).clamp(min=1e-8)
    out = rotated * norms
    # Leave zero/padding tokens untouched.
    mask = (norms > 1e-7).to(out.dtype)
    out = out * mask + h * (1.0 - mask)
    return out.to(orig_dtype)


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


class PunctumSteerScript(scripts.Script):
    def __init__(self):
        super().__init__()
        self._schedule_backups: list[tuple[list[Any], list[Any]]] = []
        self._dit_handles: list[Any] = []
        self._active_capture: dict[str, Any] | None = None

    def _restore_schedules(self) -> None:
        for sched_list, original in self._schedule_backups:
            sched_list[:] = original
        self._schedule_backups.clear()

    def _cleanup_dit_hooks(self, commit: bool = True) -> None:
        for handle in self._dit_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._dit_handles.clear()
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
                minimum=-0.25,
                maximum=0.25,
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

        def make_hook(block_idx: int):
            b_key = str(block_idx)

            def hook(_module, _inp, output):
                call_num = record["totalCallsByBlock"][b_key] + 1
                record["totalCallsByBlock"][b_key] = call_num
                step_num = _current_denoising_step(p, call_num)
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

            return hook

        for b_idx in valid_blocks:
            self._dit_handles.append(blocks[b_idx].register_forward_hook(make_hook(b_idx)))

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

        total_clamped = max(-0.25, min(0.25, float(dit_eta)))
        eta_per_block = total_clamped / float(len(valid_blocks))
        calls_by_block: dict[int, int] = {b: 0 for b in valid_blocks}

        def make_steer_hook(block_idx: int, v_vec: torch.Tensor):
            def hook(_module, _inp, output):
                call_num = calls_by_block[block_idx] + 1
                calls_by_block[block_idx] = call_num
                step_num = _current_denoising_step(p, call_num)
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
                if v_vec.numel() != dim:
                    raise ValueError(
                        f"Punctum DiT Steer vector dim {v_vec.numel()} != block {block_idx} dim {dim}"
                    )
                cloned = tensor.clone()
                tail_flat = cloned[:, -imglen:, :].reshape(-1, dim)
                steered_tail = _spherical_steer_tokens(
                    tail_flat, v_vec, eta_per_block
                ).reshape(bsz, imglen, dim)
                cloned[:, -imglen:, :] = steered_tail
                if is_tuple:
                    return (cloned, *output[1:])
                if is_list:
                    out_list = list(output)
                    out_list[0] = cloned
                    return out_list
                return cloned

            return hook

        for b_idx in valid_blocks:
            self._dit_handles.append(
                blocks[b_idx].register_forward_hook(make_steer_hook(b_idx, dit_map[b_idx]))
            )
        return valid_blocks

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
        # Always restore prior schedules and hooks first in case an earlier job aborted mid-sample,
        # so Forge-Neo's cached_c and DiT blocks never retain stale state across jobs.
        self._restore_schedules()
        self._cleanup_dit_hooks(commit=False)

        if dit_capture_json:
            self._attach_dit_capture(p, kwargs.get("x"), dit_capture_json)

        if not enabled:
            return

        steer_map, dit_map, dit_eta, dit_steps, steer_meta = _parse_steer_payload(
            vector_b64, tap_indices, float(eta)
        )

        # Stage 2: Optional S_vis visual-craft shell steering on SingleStreamDiT image tokens.
        active_dit_blocks = self._attach_dit_steer(
            p, kwargs.get("x"), dit_map, dit_eta, dit_steps
        )
        if active_dit_blocks:
            p.extra_generation_params["Punctum DiT Steer Eta"] = round(
                max(-0.25, min(0.25, float(dit_eta))), 4
            )
            p.extra_generation_params["Punctum DiT Steer Blocks"] = ",".join(
                str(b) for b in active_dit_blocks
            )
            p.extra_generation_params["Punctum DiT Steer Steps"] = ",".join(
                str(s) for s in dit_steps
            )

        # Stage 1: M_core semantic steering on Qwen3 conditioning taps.
        stage1_applied = False
        eta_clamped = max(-0.25, min(0.25, float(eta)))
        if abs(float(eta)) >= 1e-6 and steer_map:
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
                    cloned = t.clone()
                    d_hidden = cloned.shape[2]
                    for tap_idx, v in steer_map.items():
                        if v.numel() != d_hidden:
                            raise ValueError(
                                f"Punctum Steer vector dim {v.numel()} != Krea2 hidden dim {d_hidden}"
                            )
                        cloned[:, tap_idx, :] = _spherical_steer_tokens(
                            cloned[:, tap_idx, :], v, eta_clamped
                        )
                    return cloned

                def rewrite_schedules(schedules: list[Any]) -> None:
                    self._schedule_backups.append((schedules, list(schedules)))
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
                p.extra_generation_params["Punctum Steer Taps"] = ",".join(
                    str(t) for t in sorted(steer_map.keys())
                )

        if stage1_applied or active_dit_blocks:
            p.extra_generation_params["Punctum Steer Version"] = EXTENSION_VERSION
            if steer_meta.get("judge"):
                p.extra_generation_params["Punctum Steer Judge"] = str(steer_meta["judge"])
            if steer_meta.get("axes"):
                p.extra_generation_params["Punctum Steer Axes"] = str(steer_meta["axes"])
            if steer_meta.get("digest"):
                p.extra_generation_params["Punctum Steer Digest"] = str(steer_meta["digest"])

    def post_sample(self, p, ps, *args, **kwargs):
        self._restore_schedules()
        self._cleanup_dit_hooks(commit=True)

    def postprocess_batch(self, p, *args, **kwargs):
        self._restore_schedules()
        self._cleanup_dit_hooks(commit=True)

    def postprocess(self, p, processed, *args, **kwargs):
        self._restore_schedules()
        self._cleanup_dit_hooks(commit=True)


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
