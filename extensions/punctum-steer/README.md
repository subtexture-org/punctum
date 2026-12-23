# Punctum Steer (Forge-Neo Extension)

Zero-fork Forge-Neo extension implementing **Plato's Compass** conditioning steering and mid-block DiT capture for Krea 2 (`Qwen3-VL-4B` + 28-block `SingleStreamDiT`):

- **`POST /sdapi/v1/punctum-encode`** — extracts pooled `Qwen3-VL-4B` conditioning embeddings across `KREA2_TAP_LAYERS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]` for closed-form Procrustes calibration against Punctum's `M_core`.
- **`POST /sdapi/v1/punctum-dit`** — retrieves and pops opt-in mid-block `SingleStreamDiT` latent descriptors (`mean`, `std`, `2×2 quad`) without bloating PNG metadata.
- **AlwaysOnScript `"Punctum Steer"`** — applies norm-preserving spherical rotation (`UNLOCK`) to Krea 2 positive conditioning tokens before sampling, snapshots/restores `cached_c` schedules after sampling (bit-exact `0.0000` pixel diff when disabled), and stamps steering provenance (`Version`, `Judge`, `Axes`, `Digest`, `Eta`, `Taps`) into Forge's PNG `parameters` metadata.

## Installation

Copy or clone `extensions/punctum-steer/` into `<forge-neo>/extensions/punctum-steer/` and restart Forge-Neo. No core Forge files are modified.
