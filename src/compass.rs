//! Universal Plato's Compass bridge between Pan's consensus core `M_core` and
//! Krea2's `Qwen3-VL-4B` conditioning tap layers (`[23, 26, 29, 32]`).
//!
//! Calibrated once against a shared Pan anchor bank and persisted on disk, the
//! bridge lets any judge store, any weighted multi-axis combination, and any
//! ad-hoc Pan image set or tag contrast emit a ready-to-render `Punctum Steer`
//! payload in sub-millisecond time without re-calling the text encoder.

use crate::consensus::{
    decode_f32le_b64, encode_f16le_b64, encode_f32le_b64, top_k_right_singular, ConsensusWorkspace,
};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

pub const COMPASS_BRIDGE_VERSION: &str = "platos-compass-v1";
pub const DEFAULT_STEER_ETA: f32 = 0.20;
pub const MAX_STEER_ETA: f32 = 1.00;

/// Public summary of a single calibrated Krea2 tap inside the universal bridge.
#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct BridgeTapSummary {
    pub tap_index: usize,
    pub layer_index: usize,
    pub native_dim: usize,
    pub effective_rank: usize,
    pub holdout_cosine: f64,
    pub rotation_null_p: f64,
    pub passed_gate: bool,
}

/// Public summary of the loaded universal Krea2 bridge (`GET /punctum/krea2/bridge`).
#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct Krea2BridgeStatus {
    pub calibrated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bridge_digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_store: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_axis: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encode_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub core_dim: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchors_matched: Option<usize>,
    pub spokes: Vec<String>,
    pub taps: Vec<BridgeTapSummary>,
}

/// One axis contributing to a blended steering response.
#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct SteerAxisContribution {
    pub axis: String,
    pub weight: f32,
    pub trials: usize,
}

/// Ready-to-render Krea2 `Punctum Steer` payload returned by `GET /krea2/steer`
/// and `POST /krea2/steer-from-set`.
#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct Krea2SteerPayload {
    pub judge: String,
    pub axes: Vec<SteerAxisContribution>,
    pub axes_spec: String,
    pub eta: f32,
    pub taps: Vec<usize>,
    pub bridge_digest: String,
    pub steer_digest: String,
    pub vector_map_json: String,
    /// Ready-to-drop `alwayson_scripts` object for Forge-Neo / Horae `render_payload`.
    #[schema(value_type = Object)]
    pub alwayson_scripts: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positive_matched: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_matched: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_eta: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_blocks: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dit_bridge_digest: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedSpoke {
    index: String,
    native_dim: usize,
    family_weight: f32,
    mean_f32_b64: String,
    q_core_f32_b64: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedTap {
    tap_index: usize,
    layer_index: usize,
    native_dim: usize,
    effective_rank: usize,
    holdout_cosine: f64,
    rotation_null_p: f64,
    passed_gate: bool,
    q_ext_f32_b64: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedBridge {
    version: String,
    created_at: String,
    bridge_digest: String,
    source_store: String,
    source_axis: String,
    encode_url: String,
    core_dim: usize,
    anchors_matched: usize,
    spokes: Vec<PersistedSpoke>,
    taps: Vec<PersistedTap>,
}

/// Decoded canonical spoke inside the in-memory universal bridge.
#[derive(Clone, Debug)]
pub struct DecodedBridgeSpoke {
    pub index: String,
    pub native_dim: usize,
    pub family_weight: f32,
    pub mean: Vec<f32>,
    /// Row-major `core_dim x native_dim` orthonormal spectral projector.
    pub q_core: Vec<f32>,
}

/// Decoded Krea2 conditioning tap projector inside the in-memory universal bridge.
#[derive(Clone, Debug)]
pub struct DecodedBridgeTap {
    pub summary: BridgeTapSummary,
    /// Row-major `core_dim x native_dim` Procrustes projector `Q_ext`.
    pub q_ext: Vec<f32>,
}

/// In-memory universal `M_core <-> Krea2` rotation bridge.
#[derive(Clone, Debug)]
pub struct Krea2CompassBridge {
    pub version: String,
    pub created_at: String,
    pub bridge_digest: String,
    pub source_store: String,
    pub source_axis: String,
    pub encode_url: String,
    pub core_dim: usize,
    pub anchors_matched: usize,
    pub spokes: Vec<DecodedBridgeSpoke>,
    pub taps: Vec<DecodedBridgeTap>,
}

impl Krea2CompassBridge {
    pub fn uncalibrated_status() -> Krea2BridgeStatus {
        Krea2BridgeStatus {
            calibrated: false,
            version: None,
            created_at: None,
            bridge_digest: None,
            source_store: None,
            source_axis: None,
            encode_url: None,
            core_dim: None,
            anchors_matched: None,
            spokes: Vec::new(),
            taps: Vec::new(),
        }
    }

    pub fn status(&self) -> Krea2BridgeStatus {
        Krea2BridgeStatus {
            calibrated: true,
            version: Some(self.version.clone()),
            created_at: Some(self.created_at.clone()),
            bridge_digest: Some(self.bridge_digest.clone()),
            source_store: Some(self.source_store.clone()),
            source_axis: Some(self.source_axis.clone()),
            encode_url: Some(self.encode_url.clone()),
            core_dim: Some(self.core_dim),
            anchors_matched: Some(self.anchors_matched),
            spokes: self.spokes.iter().map(|s| s.index.clone()).collect(),
            taps: self.taps.iter().map(|t| t.summary.clone()).collect(),
        }
    }

    /// Fit a universal Krea2 bridge from a canonical `ConsensusWorkspace` and
    /// pre-encoded Krea2 tap anchor vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_from_workspace_and_taps(
        source_store: &str,
        source_axis: &str,
        encode_url: &str,
        ws: &ConsensusWorkspace,
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        taps_data: &[(usize, usize, Vec<(String, Vec<f32>)>)],
        null_draws: usize,
    ) -> Result<Self, String> {
        if taps_data.is_empty() {
            return Err("no tap anchor sets supplied".into());
        }
        let k = ws.core_dim;
        let mut fitted_taps: Vec<DecodedBridgeTap> = Vec::with_capacity(taps_data.len());
        let mut max_matched = 0_usize;

        for (tap_index, layer_index, ext_anchors) in taps_data {
            let (tap, matched) = fit_single_tap(
                ws,
                vectors_by_index,
                *tap_index,
                *layer_index,
                ext_anchors,
                null_draws,
            )?;
            max_matched = max_matched.max(matched);
            fitted_taps.push(tap);
        }
        fitted_taps.sort_by_key(|t| t.summary.tap_index);

        let spokes: Vec<DecodedBridgeSpoke> = ws
            .spokes
            .iter()
            .map(|sp| DecodedBridgeSpoke {
                index: sp.index.clone(),
                native_dim: sp.native_dim,
                family_weight: sp.family_weight,
                mean: sp.mean.clone(),
                q_core: sp.q_core.clone(),
            })
            .collect();

        let digest = compute_bridge_digest(k, &spokes, &fitted_taps);

        Ok(Self {
            version: COMPASS_BRIDGE_VERSION.to_string(),
            created_at: chrono::Local::now().to_rfc3339(),
            bridge_digest: digest,
            source_store: source_store.to_string(),
            source_axis: source_axis.to_string(),
            encode_url: encode_url.to_string(),
            core_dim: k,
            anchors_matched: max_matched,
            spokes,
            taps: fitted_taps,
        })
    }

    /// Fit a universal Stage 2 visual-craft shell (`S_vis`) DiT bridge from the
    /// `CoreAndShell` spoke (orthogonal `DINOv3` residual `W_shell`) onto mid-block
    /// `SingleStreamDiT` spatial image-token descriptors (`blocks`, e.g. `13, 19`).
    pub fn fit_shell_from_workspace_and_taps(
        source_store: &str,
        source_axis: &str,
        encode_url: &str,
        ws: &ConsensusWorkspace,
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        taps_data: &[(usize, usize, Vec<(String, Vec<f32>)>)],
        null_draws: usize,
    ) -> Result<Self, String> {
        if taps_data.is_empty() {
            return Err("no DiT block anchor sets supplied".into());
        }
        let sp = ws
            .spokes
            .iter()
            .find(|s| s.shell_dim > 0 && s.w_shell.len() == s.shell_dim * s.native_dim)
            .ok_or_else(|| {
                "workspace has no fitted CoreAndShell visual residual spoke (w_shell)".to_string()
            })?;
        let k_shell = sp.shell_dim;
        let dino_map = vectors_by_index
            .get(&sp.index)
            .ok_or_else(|| format!("missing Pan vectors for visual shell spoke '{}'", sp.index))?;

        let mut fitted_taps: Vec<DecodedBridgeTap> = Vec::with_capacity(taps_data.len());
        let mut max_matched = 0_usize;

        for (block_index, step_index, ext_anchors) in taps_data {
            let (tap, matched) = fit_single_shell_tap(
                sp,
                dino_map,
                *block_index,
                *step_index,
                ext_anchors,
                null_draws,
            )?;
            max_matched = max_matched.max(matched);
            fitted_taps.push(tap);
        }
        fitted_taps.sort_by_key(|t| t.summary.tap_index);

        let spokes = vec![DecodedBridgeSpoke {
            index: sp.index.clone(),
            native_dim: sp.native_dim,
            family_weight: 1.0,
            mean: sp.mean.clone(),
            q_core: sp.w_shell.clone(),
        }];
        let digest = compute_bridge_digest(k_shell, &spokes, &fitted_taps);

        Ok(Self {
            version: COMPASS_BRIDGE_VERSION.to_string(),
            created_at: chrono::Local::now().to_rfc3339(),
            bridge_digest: digest,
            source_store: source_store.to_string(),
            source_axis: source_axis.to_string(),
            encode_url: encode_url.to_string(),
            core_dim: k_shell,
            anchors_matched: max_matched,
            spokes,
            taps: fitted_taps,
        })
    }

    /// Persist this bridge atomically to disk.
    pub fn save_to_path(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let persisted = PersistedBridge {
            version: self.version.clone(),
            created_at: self.created_at.clone(),
            bridge_digest: self.bridge_digest.clone(),
            source_store: self.source_store.clone(),
            source_axis: self.source_axis.clone(),
            encode_url: self.encode_url.clone(),
            core_dim: self.core_dim,
            anchors_matched: self.anchors_matched,
            spokes: self
                .spokes
                .iter()
                .map(|s| PersistedSpoke {
                    index: s.index.clone(),
                    native_dim: s.native_dim,
                    family_weight: s.family_weight,
                    mean_f32_b64: encode_f32le_b64(&s.mean),
                    q_core_f32_b64: encode_f32le_b64(&s.q_core),
                })
                .collect(),
            taps: self
                .taps
                .iter()
                .map(|t| PersistedTap {
                    tap_index: t.summary.tap_index,
                    layer_index: t.summary.layer_index,
                    native_dim: t.summary.native_dim,
                    effective_rank: t.summary.effective_rank,
                    holdout_cosine: t.summary.holdout_cosine,
                    rotation_null_p: t.summary.rotation_null_p,
                    passed_gate: t.summary.passed_gate,
                    q_ext_f32_b64: encode_f32le_b64(&t.q_ext),
                })
                .collect(),
        };
        let tmp = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec(&persisted)?;
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load a persisted bridge from disk, returning `Ok(None)` if not yet calibrated.
    pub fn load_from_path(path: &Path) -> anyhow::Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let raw = std::fs::read(path)?;
        let p: PersistedBridge = serde_json::from_slice(&raw)?;
        let mut spokes = Vec::with_capacity(p.spokes.len());
        for s in p.spokes {
            let mean = decode_f32le_b64(&s.mean_f32_b64).map_err(|e| anyhow::anyhow!("{e}"))?;
            let q_core = decode_f32le_b64(&s.q_core_f32_b64).map_err(|e| anyhow::anyhow!("{e}"))?;
            if mean.len() != s.native_dim || q_core.len() != p.core_dim * s.native_dim {
                anyhow::bail!("corrupted bridge spoke dimensions for {}", s.index);
            }
            spokes.push(DecodedBridgeSpoke {
                index: s.index,
                native_dim: s.native_dim,
                family_weight: s.family_weight,
                mean,
                q_core,
            });
        }
        let mut taps = Vec::with_capacity(p.taps.len());
        for t in p.taps {
            let q_ext = decode_f32le_b64(&t.q_ext_f32_b64).map_err(|e| anyhow::anyhow!("{e}"))?;
            if q_ext.len() != p.core_dim * t.native_dim {
                anyhow::bail!("corrupted bridge tap dimensions for tap {}", t.tap_index);
            }
            taps.push(DecodedBridgeTap {
                summary: BridgeTapSummary {
                    tap_index: t.tap_index,
                    layer_index: t.layer_index,
                    native_dim: t.native_dim,
                    effective_rank: t.effective_rank,
                    holdout_cosine: t.holdout_cosine,
                    rotation_null_p: t.rotation_null_p,
                    passed_gate: t.passed_gate,
                },
                q_ext,
            });
        }
        Ok(Some(Self {
            version: p.version,
            created_at: p.created_at,
            bridge_digest: p.bridge_digest,
            source_store: p.source_store,
            source_axis: p.source_axis,
            encode_url: p.encode_url,
            core_dim: p.core_dim,
            anchors_matched: p.anchors_matched,
            spokes,
            taps,
        }))
    }

    /// Map a direction `judge_u_core` from any judge's `ConsensusWorkspace` into
    /// this bridge's canonical `M_core` basis via exact shared-spoke transfer:
    ///
    ///   `d_canon = norm2(sum_s (w_canon,s * w_judge,s) * Q_canon,s * Q_judge,s^T * u_judge)`
    ///
    /// When `judge_ws` is the same workspace that fitted the bridge, `Q_canon,s * Q_judge,s^T = I`,
    /// recovering `norm2(judge_u_core)` to floating-point precision.
    pub fn transfer_core_direction(
        &self,
        judge_ws: &ConsensusWorkspace,
        judge_u_core: &[f32],
    ) -> Result<Vec<f32>, String> {
        if judge_u_core.len() != judge_ws.core_dim {
            return Err(format!(
                "judge core direction length {} != workspace core_dim {}",
                judge_u_core.len(),
                judge_ws.core_dim
            ));
        }
        let u_norm = l2_norm(judge_u_core);
        if u_norm <= 1e-12 {
            return Err("judge core direction has zero norm".into());
        }
        let u_unit: Vec<f32> = judge_u_core.iter().map(|&v| v / u_norm).collect();

        let mut d_canon = vec![0.0_f64; self.core_dim];
        let mut shared_spokes = 0_usize;

        for canon_sp in &self.spokes {
            let Some(judge_sp) = judge_ws
                .spokes
                .iter()
                .find(|s| s.index == canon_sp.index && s.native_dim == canon_sp.native_dim)
            else {
                continue;
            };
            shared_spokes += 1;

            // Lift judge direction into native spoke coordinates: native = Q_judge^T * u_unit.
            let mut native = vec![0.0_f32; judge_sp.native_dim];
            judge_sp.qt_mul_add(&u_unit, judge_sp.family_weight, &mut native);

            // Project native direction into canonical M_core: Q_canon * native.
            let fw = canon_sp.family_weight as f64;
            for r in 0..self.core_dim {
                let row = &canon_sp.q_core[r * canon_sp.native_dim..(r + 1) * canon_sp.native_dim];
                let mut acc = 0.0_f64;
                for j in 0..canon_sp.native_dim {
                    acc += (row[j] as f64) * (native[j] as f64);
                }
                d_canon[r] += fw * acc;
            }
        }

        if shared_spokes == 0 {
            return Err("judge workspace shares no spokes with the Krea2 bridge".into());
        }

        let norm = d_canon.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return Err("transferred core direction collapsed to zero".into());
        }
        Ok(d_canon.iter().map(|&x| (x / norm) as f32).collect())
    }

    /// Project a judge's native-coordinate visual-shell residual direction
    /// (e.g. `2560`-D orthogonal `DINOv3` residual) into this shell bridge's
    /// canonical `S_vis` basis (`W_shell * r_native`, unit-normalized).
    pub fn project_native_spoke_direction(
        &self,
        spoke_index: &str,
        native_dir: &[f32],
    ) -> Result<Vec<f32>, String> {
        let sp = self
            .spokes
            .iter()
            .find(|s| s.index == spoke_index && s.native_dim == native_dir.len())
            .ok_or_else(|| {
                format!(
                    "shell bridge has no spoke '{}' matching dim {}",
                    spoke_index,
                    native_dir.len()
                )
            })?;
        let mut z = vec![0.0_f64; self.core_dim];
        for r in 0..self.core_dim {
            let row = &sp.q_core[r * sp.native_dim..(r + 1) * sp.native_dim];
            let mut acc = 0.0_f64;
            for j in 0..sp.native_dim {
                acc += (row[j] as f64) * (native_dir[j] as f64);
            }
            z[r] = acc;
        }
        let norm = z.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return Err("projected visual shell direction collapsed to zero".into());
        }
        Ok(z.iter().map(|&x| (x / norm) as f32).collect())
    }

    /// Project a single image's multi-spoke Pan vectors into this bridge's
    /// canonical unit-normalized `M_core` coordinates.
    pub fn project_image_unit(
        &self,
        vecs_by_index: &HashMap<&str, &[f32]>,
    ) -> Option<Vec<f32>> {
        let mut z = vec![0.0_f64; self.core_dim];
        for sp in &self.spokes {
            let v = vecs_by_index
                .get(sp.index.as_str())
                .copied()
                .filter(|v| v.len() == sp.native_dim)?;
            let fw = sp.family_weight as f64;
            for r in 0..self.core_dim {
                let row = &sp.q_core[r * sp.native_dim..(r + 1) * sp.native_dim];
                let mut acc = 0.0_f64;
                for j in 0..sp.native_dim {
                    acc += (row[j] as f64) * ((v[j] - sp.mean[j]) as f64);
                }
                z[r] += fw * acc;
            }
        }
        let norm = z.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return None;
        }
        Some(z.iter().map(|&x| (x / norm) as f32).collect())
    }

    /// Compute an ad-hoc concept direction in canonical `M_core` from arbitrary
    /// positive (and optional negative) Pan image sets:
    /// `d = norm2(mean(pos) - mean(neg))`, defaulting `mean(neg) = 0` (the corpus mean).
    pub fn direction_from_image_vectors(
        &self,
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        pos_iris: &[String],
        neg_iris: &[String],
    ) -> Result<(Vec<f32>, usize, usize), String> {
        let avg_set = |iris: &[String]| -> (Vec<f64>, usize) {
            let mut sum = vec![0.0_f64; self.core_dim];
            let mut count = 0_usize;
            for iri in iris {
                let mut map = HashMap::with_capacity(self.spokes.len());
                let mut ok = true;
                for sp in &self.spokes {
                    if let Some(v) = vectors_by_index
                        .get(&sp.index)
                        .and_then(|m| m.get(iri))
                        .filter(|v| v.len() == sp.native_dim)
                    {
                        map.insert(sp.index.as_str(), v.as_slice());
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                if let Some(u) = self.project_image_unit(&map) {
                    for d in 0..self.core_dim {
                        sum[d] += u[d] as f64;
                    }
                    count += 1;
                }
            }
            if count > 0 {
                for x in &mut sum {
                    *x /= count as f64;
                }
            }
            (sum, count)
        };

        let (mu_pos, n_pos) = avg_set(pos_iris);
        if n_pos == 0 {
            return Err("none of the positive images had complete Pan vectors for the bridge spokes".into());
        }
        let (mu_neg, n_neg) = if neg_iris.is_empty() {
            (vec![0.0_f64; self.core_dim], 0)
        } else {
            let res = avg_set(neg_iris);
            if res.1 == 0 {
                return Err("none of the negative images had complete Pan vectors for the bridge spokes".into());
            }
            res
        };

        let mut diff = vec![0.0_f64; self.core_dim];
        let mut ns = 0.0_f64;
        for d in 0..self.core_dim {
            diff[d] = mu_pos[d] - mu_neg[d];
            ns += diff[d] * diff[d];
        }
        let norm = ns.sqrt();
        if norm <= 1e-12 {
            return Err("positive and negative image sets have identical canonical mean".into());
        }
        let unit: Vec<f32> = diff.iter().map(|&x| (x / norm) as f32).collect();
        Ok((unit, n_pos, n_neg))
    }

    /// Pull a unit canonical `M_core` direction back into native Krea2 `Qwen3-VL-4B`
    /// coordinates across all passing (or explicitly requested) bridge taps.
    pub fn pullback_taps(
        &self,
        d_core_unit: &[f32],
        taps_filter: Option<&[usize]>,
    ) -> Result<Vec<(usize, Vec<f32>)>, String> {
        if d_core_unit.len() != self.core_dim {
            return Err(format!(
                "direction length {} != bridge core_dim {}",
                d_core_unit.len(),
                self.core_dim
            ));
        }
        let mut out: Vec<(usize, Vec<f32>)> = Vec::new();
        for tap in &self.taps {
            if let Some(allowed) = taps_filter {
                if !allowed.contains(&tap.summary.tap_index) {
                    continue;
                }
            } else if !tap.summary.passed_gate {
                continue;
            }
            let d_ext = tap.summary.native_dim;
            let mut acc = vec![0.0_f64; d_ext];
            for r in 0..self.core_dim {
                let coeff = d_core_unit[r] as f64;
                if coeff == 0.0 {
                    continue;
                }
                let row = &tap.q_ext[r * d_ext..(r + 1) * d_ext];
                for j in 0..d_ext {
                    acc[j] += coeff * (row[j] as f64);
                }
            }
            let norm = acc.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm <= 1e-12 {
                continue;
            }
            let unit: Vec<f32> = acc.iter().map(|&x| (x / norm) as f32).collect();
            out.push((tap.summary.tap_index, unit));
        }
        if out.is_empty() {
            return Err("no matching calibrated taps available in bridge".into());
        }
        Ok(out)
    }

    /// Package a canonical `M_core` direction into the full `Krea2SteerPayload`
    /// (including `vectorMapJson`, `_meta` provenance, `steerDigest`, and
    /// Forge-Neo `alwaysonScripts`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_steer_payload(
        &self,
        judge: &str,
        axes: Vec<SteerAxisContribution>,
        axes_spec: &str,
        d_core_unit: &[f32],
        eta: f32,
        taps_filter: Option<&[usize]>,
        positive_matched: Option<usize>,
        negative_matched: Option<usize>,
    ) -> Result<Krea2SteerPayload, String> {
        let eta_clamped = eta.clamp(-MAX_STEER_ETA, MAX_STEER_ETA);
        let tap_vecs = self.pullback_taps(d_core_unit, taps_filter)?;

        let mut tap_ids: Vec<usize> = Vec::with_capacity(tap_vecs.len());
        let mut map = serde_json::Map::new();
        let mut hasher = Sha256::new();
        hasher.update(self.bridge_digest.as_bytes());
        hasher.update(judge.as_bytes());
        hasher.update(axes_spec.as_bytes());
        hasher.update(eta_clamped.to_le_bytes());

        for (ti, vec) in &tap_vecs {
            tap_ids.push(*ti);
            let b64 = encode_f16le_b64(vec);
            hasher.update(ti.to_le_bytes());
            hasher.update(b64.as_bytes());
            map.insert(ti.to_string(), serde_json::Value::String(b64));
        }
        let digest_hex = format!("{:x}", hasher.finalize());
        let steer_digest = digest_hex[..12].to_string();

        map.insert(
            "_meta".to_string(),
            serde_json::json!({
                "judge": judge,
                "axes": axes_spec,
                "digest": steer_digest,
                "bridgeDigest": self.bridge_digest,
            }),
        );
        let vector_map_json = serde_json::Value::Object(map).to_string();
        let taps_csv = tap_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");

        // Forge-Neo PunctumSteerScript::process_before_every_sampling arg order:
        // (enabled, eta, vector_b64, tap_indices)
        let alwayson_scripts = serde_json::json!({
            "Punctum Steer": {
                "args": [true, (eta_clamped as f64 * 10_000.0).round() / 10_000.0, vector_map_json, taps_csv]
            }
        });

        Ok(Krea2SteerPayload {
            judge: judge.to_string(),
            axes,
            axes_spec: axes_spec.to_string(),
            eta: (eta_clamped * 10_000.0).round() / 10_000.0,
            taps: tap_ids,
            bridge_digest: self.bridge_digest.clone(),
            steer_digest,
            vector_map_json,
            alwayson_scripts,
            positive_matched,
            negative_matched,
            dit_eta: None,
            dit_blocks: None,
            dit_bridge_digest: None,
        })
    }

    /// Attach Stage 2 `S_vis` DiT spatial image-token steering vectors (`dit_<block>`,
    /// `_dit_eta`, `_dit_steps`) directly into an existing Stage 1 `Krea2SteerPayload`.
    pub fn attach_dit_shell(
        &self,
        payload: &mut Krea2SteerPayload,
        d_shell_unit: &[f32],
        dit_eta: f32,
        blocks_filter: Option<&[usize]>,
        dit_steps: Option<&[usize]>,
    ) -> Result<(), String> {
        let eta_clamped = dit_eta.clamp(-MAX_STEER_ETA, MAX_STEER_ETA);
        if eta_clamped.abs() < 1e-6 {
            return Ok(());
        }
        let block_vecs = self.pullback_taps(d_shell_unit, blocks_filter)?;
        let mut parsed: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&payload.vector_map_json)
                .map_err(|e| format!("invalid vectorMapJson: {e}"))?;

        let mut hasher = Sha256::new();
        hasher.update(payload.steer_digest.as_bytes());
        hasher.update(self.bridge_digest.as_bytes());
        hasher.update(eta_clamped.to_le_bytes());

        let mut active_blocks = Vec::with_capacity(block_vecs.len());
        for (bi, vec) in &block_vecs {
            active_blocks.push(*bi);
            let b64 = encode_f16le_b64(vec);
            hasher.update(bi.to_le_bytes());
            hasher.update(b64.as_bytes());
            parsed.insert(format!("dit_{bi}"), serde_json::Value::String(b64));
        }
        let rounded_eta = (eta_clamped as f64 * 10_000.0).round() / 10_000.0;
        let steps_vec: Vec<usize> = dit_steps
            .filter(|s| !s.is_empty())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![2, 3, 4, 5]);
        parsed.insert("_dit_eta".to_string(), serde_json::json!(rounded_eta));
        parsed.insert("_dit_steps".to_string(), serde_json::json!(steps_vec));

        let combined_digest = format!("{:x}", hasher.finalize())[..12].to_string();
        if let Some(serde_json::Value::Object(meta)) = parsed.get_mut("_meta") {
            meta.insert(
                "digest".to_string(),
                serde_json::Value::String(combined_digest.clone()),
            );
            meta.insert(
                "ditBridgeDigest".to_string(),
                serde_json::Value::String(self.bridge_digest.clone()),
            );
        }

        let new_json = serde_json::Value::Object(parsed).to_string();
        if let Some(args) = payload
            .alwayson_scripts
            .get_mut("Punctum Steer")
            .and_then(|ps| ps.get_mut("args"))
            .and_then(serde_json::Value::as_array_mut)
        {
            if args.len() >= 3 {
                args[2] = serde_json::Value::String(new_json.clone());
            }
        }
        payload.vector_map_json = new_json;
        payload.steer_digest = combined_digest;
        payload.dit_eta = Some(rounded_eta as f32);
        payload.dit_blocks = Some(active_blocks);
        payload.dit_bridge_digest = Some(self.bridge_digest.clone());
        Ok(())
    }
}

/// Parse an axis steering spec such as `"punctum"`, `"punctum:0.20"`, or
/// `"punctum:0.15,aesthetic:0.10,arousal:-0.05"` into `(axis_slug, weight)` pairs.
pub fn parse_axes_spec(spec: &str, default_weight: f32) -> Result<Vec<(String, f32)>, String> {
    let mut out = Vec::new();
    for raw_part in spec.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        let (axis_raw, w) = if let Some((a, w_str)) = part.split_once(':') {
            let parsed: f32 = w_str
                .trim()
                .parse()
                .map_err(|_| format!("invalid weight in '{part}'"))?;
            if !parsed.is_finite() {
                return Err(format!("non-finite weight in '{part}'"));
            }
            (a.trim(), parsed)
        } else {
            (part, default_weight)
        };
        if axis_raw.is_empty() {
            return Err(format!("empty axis name in '{part}'"));
        }
        let slug = crate::store::canonical_axis_slug(axis_raw);
        if w.abs() > 1e-6 {
            out.push((slug, w));
        }
    }
    if out.is_empty() {
        return Err("axes spec must include at least one non-zero axis weight".into());
    }
    Ok(out)
}

/// Format parsed `(axis, weight)` pairs back into canonical provenance form
/// (e.g. `"punctum:0.20,aesthetic:0.10"`).
pub fn format_axes_spec(items: &[(String, f32)]) -> String {
    items
        .iter()
        .map(|(a, w)| format!("{a}:{w:.2}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Combine weighted unit directions in canonical `M_core`:
/// `d_blend = sum_i w_i * d_i`, returning `(unit_dir, natural_eta)`.
pub fn blend_core_directions(weighted: &[(Vec<f32>, f32)]) -> Result<(Vec<f32>, f32), String> {
    if weighted.is_empty() {
        return Err("no directions to blend".into());
    }
    let k = weighted[0].0.len();
    let mut acc = vec![0.0_f64; k];
    for (dir, w) in weighted {
        if dir.len() != k {
            return Err("mismatched core direction dimensions".into());
        }
        let wf = *w as f64;
        for d in 0..k {
            acc[d] += wf * (dir[d] as f64);
        }
    }
    let norm = acc.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-9 {
        return Err("blended steering directions cancelled to zero".into());
    }
    let unit: Vec<f32> = acc.iter().map(|&x| (x / norm) as f32).collect();
    Ok((unit, norm as f32))
}

fn fit_single_tap(
    ws: &ConsensusWorkspace,
    vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
    tap_index: usize,
    layer_index: usize,
    ext_anchors: &[(String, Vec<f32>)],
    null_draws: usize,
) -> Result<(DecodedBridgeTap, usize), String> {
    let k = ws.core_dim;
    if ext_anchors.is_empty() {
        return Err(format!("tap {tap_index}: no external anchors supplied"));
    }
    let d_ext = ext_anchors[0].1.len();
    if d_ext < 4 || ext_anchors.iter().any(|(_, v)| v.len() != d_ext) {
        return Err(format!("tap {tap_index}: inconsistent external vector dimensions"));
    }

    let mut matched_ext: Vec<&[f32]> = Vec::new();
    let mut matched_core: Vec<Vec<f64>> = Vec::new();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();

    for (iri, v_ext) in ext_anchors {
        if !seen.insert(iri.as_str()) {
            continue;
        }
        let mut sp_map = HashMap::with_capacity(ws.spokes.len());
        let mut ok = true;
        for sp in &ws.spokes {
            if let Some(v) = vectors_by_index
                .get(&sp.index)
                .and_then(|m| m.get(iri))
                .filter(|v| v.len() == sp.native_dim)
            {
                sp_map.insert(sp.index.as_str(), v.as_slice());
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        if let Some((uc, _, _)) = ws.project_spectral_image(&sp_map) {
            let norm = uc.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            if norm > 1e-9 {
                matched_ext.push(v_ext.as_slice());
                matched_core.push(uc.iter().map(|&x| (x as f64) / norm).collect());
            }
        }
    }

    let n = matched_ext.len();
    if n < 32 {
        return Err(format!(
            "tap {tap_index}: only {n} external anchors matched live Pan vectors (need at least 32)"
        ));
    }
    let k_eff = k.min(d_ext).min((n / 10).max(8)).min(n.saturating_sub(2));

    let fit_subset = |rows: &[usize]| -> Option<(Vec<f64>, DMatrix<f64>)> {
        let m = rows.len();
        if m <= k_eff + 1 {
            return None;
        }
        let mut mu = vec![0.0_f64; d_ext];
        for &r in rows {
            for j in 0..d_ext {
                mu[j] += matched_ext[r][j] as f64;
            }
        }
        for x in &mut mu {
            *x /= m as f64;
        }
        let mut xc = DMatrix::<f64>::zeros(m, d_ext);
        let mut y_mat = DMatrix::<f64>::zeros(m, k);
        for (loc, &r) in rows.iter().enumerate() {
            for j in 0..d_ext {
                xc[(loc, j)] = (matched_ext[r][j] as f64) - mu[j];
            }
            for c in 0..k {
                y_mat[(loc, c)] = matched_core[r][c];
            }
        }
        // Guard against causal-LLM massive-activation / attention-sink outlier
        // dimensions whose variance exceeds 3x the median active dimension:
        // scale only those outlier coordinates down to the median scale and
        // fold the diagonal preconditioner into `q_ext` so neither calibration
        // row-norms nor reverse steering vectors are hijacked by sink dims.
        let mut sigmas = vec![0.0_f64; d_ext];
        for j in 0..d_ext {
            let mut ss = 0.0_f64;
            for loc in 0..m {
                let v = xc[(loc, j)];
                ss += v * v;
            }
            sigmas[j] = (ss / (m as f64)).sqrt();
        }
        let mut active_sigmas: Vec<f64> = sigmas.iter().copied().filter(|&s| s > 1e-12).collect();
        active_sigmas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_sigma = if active_sigmas.is_empty() {
            0.0
        } else {
            active_sigmas[active_sigmas.len() / 2]
        };
        let mut col_scale = vec![1.0_f64; d_ext];
        if med_sigma > 1e-12 {
            let outlier_thresh = 3.0 * med_sigma;
            for j in 0..d_ext {
                if sigmas[j] > outlier_thresh {
                    let s = med_sigma / sigmas[j];
                    col_scale[j] = s;
                    for loc in 0..m {
                        xc[(loc, j)] *= s;
                    }
                }
            }
        }
        let (_, v_k) = top_k_right_singular(&xc, k_eff, 0x4B52_4541_0001 ^ (m as u64));
        if v_k.ncols() < k_eff {
            return None;
        }
        let mut xp = &xc * &v_k;
        for i in 0..m {
            let mut ns = 0.0_f64;
            for c in 0..k_eff {
                ns += xp[(i, c)] * xp[(i, c)];
            }
            let nm = ns.sqrt();
            if nm > 1e-9 {
                for c in 0..k_eff {
                    xp[(i, c)] /= nm;
                }
            }
        }
        let cross = y_mat.transpose() * xp;
        let svd = cross.svd(true, true);
        let (u, v_t) = (svd.u?, svd.v_t?);
        let r_ext = u * v_t;
        let mut q_ext = r_ext * v_k.transpose();
        for j in 0..d_ext {
            let s = col_scale[j];
            if (s - 1.0).abs() > 1e-12 {
                for r in 0..k {
                    q_ext[(r, j)] *= s;
                }
            }
        }
        Some((mu, q_ext))
    };

    let all_rows: Vec<usize> = (0..n).collect();
    let (_, full_q) = fit_subset(&all_rows)
        .ok_or_else(|| format!("tap {tap_index}: failed to fit Procrustes map"))?;

    let project_unit = |mu: &[f64], q: &DMatrix<f64>, r: usize| -> Vec<f64> {
        let mut xc = DMatrix::<f64>::zeros(d_ext, 1);
        for j in 0..d_ext {
            xc[(j, 0)] = (matched_ext[r][j] as f64) - mu[j];
        }
        let z = q * xc;
        let mut lin = vec![0.0_f64; k];
        let mut ns = 0.0_f64;
        for c in 0..k {
            lin[c] = z[(c, 0)];
            ns += lin[c] * lin[c];
        }
        let nm = ns.sqrt();
        if nm > 1e-9 {
            lin.iter().map(|&v| v / nm).collect()
        } else {
            vec![0.0_f64; k]
        }
    };

    let folds = 5_usize.min(n).max(2);
    let mut oof_proj: Vec<Vec<f64>> = vec![vec![0.0_f64; k]; n];
    let mut holdout_sum = 0.0_f64;
    let mut holdout_cnt = 0_usize;
    for fold in 0..folds {
        let train_rows: Vec<usize> = (0..n).filter(|i| i % folds != fold).collect();
        let test_rows: Vec<usize> = (0..n).filter(|i| i % folds == fold).collect();
        if let Some((mu_f, q_f)) = fit_subset(&train_rows) {
            for &r in &test_rows {
                let z = project_unit(&mu_f, &q_f, r);
                let cos: f64 = z.iter().zip(&matched_core[r]).map(|(&a, &b)| a * b).sum();
                holdout_sum += cos;
                holdout_cnt += 1;
                oof_proj[r] = z;
            }
        }
    }
    let holdout_cosine = if holdout_cnt > 0 {
        holdout_sum / (holdout_cnt as f64)
    } else {
        0.0
    };

    let draws = null_draws.max(250);
    let mut rng = StdRng::seed_from_u64(0x4B52_4541_4E55_4C4C ^ (n as u64) ^ (tap_index as u64));
    let mut perm: Vec<usize> = (0..n).collect();
    let mut ge_cnt = 0_usize;
    for _ in 0..draws {
        perm.shuffle(&mut rng);
        let mut s = 0.0_f64;
        for r in 0..n {
            let target = &matched_core[perm[r]];
            for c in 0..k {
                s += oof_proj[r][c] * target[c];
            }
        }
        if (s / (n as f64)) >= holdout_cosine {
            ge_cnt += 1;
        }
    }
    let rotation_null_p = ((ge_cnt + 1) as f64) / ((draws + 1) as f64);
    let passed_gate = holdout_cosine > 0.05 && rotation_null_p < 0.005;

    let mut q_ext_flat = Vec::with_capacity(k * d_ext);
    for r in 0..k {
        for j in 0..d_ext {
            q_ext_flat.push(full_q[(r, j)] as f32);
        }
    }

    Ok((
        DecodedBridgeTap {
            summary: BridgeTapSummary {
                tap_index,
                layer_index,
                native_dim: d_ext,
                effective_rank: k_eff,
                holdout_cosine,
                rotation_null_p,
                passed_gate,
            },
            q_ext: q_ext_flat,
        },
        n,
    ))
}

fn fit_single_shell_tap(
    sp: &crate::consensus::FittedSpoke,
    dino_map: &HashMap<String, Vec<f32>>,
    block_index: usize,
    step_index: usize,
    ext_anchors: &[(String, Vec<f32>)],
    null_draws: usize,
) -> Result<(DecodedBridgeTap, usize), String> {
    let k = sp.shell_dim;
    if ext_anchors.is_empty() {
        return Err(format!("DiT block {block_index}: no external anchors supplied"));
    }
    let d_ext = ext_anchors[0].1.len();
    if d_ext < 4 || ext_anchors.iter().any(|(_, v)| v.len() != d_ext) {
        return Err(format!(
            "DiT block {block_index}: inconsistent external vector dimensions"
        ));
    }

    let mut matched_ext: Vec<&[f32]> = Vec::new();
    let mut matched_shell: Vec<Vec<f64>> = Vec::new();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();

    for (iri, v_ext) in ext_anchors {
        if !seen.insert(iri.as_str()) {
            continue;
        }
        let Some(v_dino) = dino_map.get(iri).filter(|v| v.len() == sp.native_dim) else {
            continue;
        };
        let mut zs = vec![0.0_f64; k];
        for r in 0..k {
            let row = &sp.w_shell[r * sp.native_dim..(r + 1) * sp.native_dim];
            let mut acc = 0.0_f64;
            for j in 0..sp.native_dim {
                acc += (row[j] as f64) * ((v_dino[j] - sp.mean[j]) as f64);
            }
            zs[r] = acc;
        }
        let norm = zs.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-9 {
            matched_ext.push(v_ext.as_slice());
            matched_shell.push(zs.iter().map(|&x| x / norm).collect());
        }
    }

    let n = matched_ext.len();
    if n < 32 {
        return Err(format!(
            "DiT block {block_index}: only {n} external anchors matched Pan DINOv3 vectors (need at least 32)"
        ));
    }
    let k_eff = k.min(d_ext).min((n / 8).max(8)).min(n.saturating_sub(2));

    let fit_subset = |rows: &[usize]| -> Option<(Vec<f64>, DMatrix<f64>)> {
        let m = rows.len();
        if m <= k_eff + 1 {
            return None;
        }
        let mut mu = vec![0.0_f64; d_ext];
        for &r in rows {
            for j in 0..d_ext {
                mu[j] += matched_ext[r][j] as f64;
            }
        }
        for x in &mut mu {
            *x /= m as f64;
        }
        let mut xc = DMatrix::<f64>::zeros(m, d_ext);
        let mut y_mat = DMatrix::<f64>::zeros(m, k);
        for (loc, &r) in rows.iter().enumerate() {
            for j in 0..d_ext {
                xc[(loc, j)] = (matched_ext[r][j] as f64) - mu[j];
            }
            for c in 0..k {
                y_mat[(loc, c)] = matched_shell[r][c];
            }
        }
        let mut sigmas = vec![0.0_f64; d_ext];
        for j in 0..d_ext {
            let mut ss = 0.0_f64;
            for loc in 0..m {
                let v = xc[(loc, j)];
                ss += v * v;
            }
            sigmas[j] = (ss / (m as f64)).sqrt();
        }
        let mut active_sigmas: Vec<f64> = sigmas.iter().copied().filter(|&s| s > 1e-12).collect();
        active_sigmas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_sigma = if active_sigmas.is_empty() {
            0.0
        } else {
            active_sigmas[active_sigmas.len() / 2]
        };
        let mut col_scale = vec![1.0_f64; d_ext];
        if med_sigma > 1e-12 {
            let outlier_thresh = 3.0 * med_sigma;
            for j in 0..d_ext {
                if sigmas[j] > outlier_thresh {
                    let s = med_sigma / sigmas[j];
                    col_scale[j] = s;
                    for loc in 0..m {
                        xc[(loc, j)] *= s;
                    }
                }
            }
        }
        let (_, v_k) = top_k_right_singular(&xc, k_eff, 0x4449_5453_0001 ^ (m as u64));
        if v_k.ncols() < k_eff {
            return None;
        }
        let mut xp = &xc * &v_k;
        for i in 0..m {
            let mut ns = 0.0_f64;
            for c in 0..k_eff {
                ns += xp[(i, c)] * xp[(i, c)];
            }
            let nm = ns.sqrt();
            if nm > 1e-9 {
                for c in 0..k_eff {
                    xp[(i, c)] /= nm;
                }
            }
        }
        let cross = y_mat.transpose() * xp;
        let svd = cross.svd(true, true);
        let (u, v_t) = (svd.u?, svd.v_t?);
        let r_ext = u * v_t;
        let mut q_ext = r_ext * v_k.transpose();
        for j in 0..d_ext {
            let s = col_scale[j];
            if (s - 1.0).abs() > 1e-12 {
                for r in 0..k {
                    q_ext[(r, j)] *= s;
                }
            }
        }
        Some((mu, q_ext))
    };

    let all_rows: Vec<usize> = (0..n).collect();
    let (_, full_q) = fit_subset(&all_rows)
        .ok_or_else(|| format!("DiT block {block_index}: failed to fit Procrustes map"))?;

    let project_unit = |mu: &[f64], q: &DMatrix<f64>, r: usize| -> Vec<f64> {
        let mut xc = DMatrix::<f64>::zeros(d_ext, 1);
        for j in 0..d_ext {
            xc[(j, 0)] = (matched_ext[r][j] as f64) - mu[j];
        }
        let z = q * xc;
        let mut lin = vec![0.0_f64; k];
        let mut ns = 0.0_f64;
        for c in 0..k {
            lin[c] = z[(c, 0)];
            ns += lin[c] * lin[c];
        }
        let nm = ns.sqrt();
        if nm > 1e-9 {
            lin.iter().map(|&v| v / nm).collect()
        } else {
            vec![0.0_f64; k]
        }
    };

    let folds = 5_usize.min(n).max(2);
    let mut oof_proj: Vec<Vec<f64>> = vec![vec![0.0_f64; k]; n];
    let mut holdout_sum = 0.0_f64;
    let mut holdout_cnt = 0_usize;
    for fold in 0..folds {
        let train_rows: Vec<usize> = (0..n).filter(|i| i % folds != fold).collect();
        let test_rows: Vec<usize> = (0..n).filter(|i| i % folds == fold).collect();
        if let Some((mu_f, q_f)) = fit_subset(&train_rows) {
            for &r in &test_rows {
                let z = project_unit(&mu_f, &q_f, r);
                let cos: f64 = z.iter().zip(&matched_shell[r]).map(|(&a, &b)| a * b).sum();
                holdout_sum += cos;
                holdout_cnt += 1;
                oof_proj[r] = z;
            }
        }
    }
    let holdout_cosine = if holdout_cnt > 0 {
        holdout_sum / (holdout_cnt as f64)
    } else {
        0.0
    };

    let draws = null_draws.max(250);
    let mut rng = StdRng::seed_from_u64(0x4449_5453_4E55_4C4C ^ (n as u64) ^ (block_index as u64));
    let mut perm: Vec<usize> = (0..n).collect();
    let mut ge_cnt = 0_usize;
    for _ in 0..draws {
        perm.shuffle(&mut rng);
        let mut s = 0.0_f64;
        for r in 0..n {
            let target = &matched_shell[perm[r]];
            for c in 0..k {
                s += oof_proj[r][c] * target[c];
            }
        }
        if (s / (n as f64)) >= holdout_cosine {
            ge_cnt += 1;
        }
    }
    let rotation_null_p = ((ge_cnt + 1) as f64) / ((draws + 1) as f64);
    let passed_gate = holdout_cosine > 0.02 && rotation_null_p < 0.01;

    let mut q_ext_flat = Vec::with_capacity(k * d_ext);
    for r in 0..k {
        for j in 0..d_ext {
            q_ext_flat.push(full_q[(r, j)] as f32);
        }
    }

    Ok((
        DecodedBridgeTap {
            summary: BridgeTapSummary {
                tap_index: block_index,
                layer_index: step_index,
                native_dim: d_ext,
                effective_rank: k_eff,
                holdout_cosine,
                rotation_null_p,
                passed_gate,
            },
            q_ext: q_ext_flat,
        },
        n,
    ))
}

fn compute_bridge_digest(
    core_dim: usize,
    spokes: &[DecodedBridgeSpoke],
    taps: &[DecodedBridgeTap],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(COMPASS_BRIDGE_VERSION.as_bytes());
    hasher.update(core_dim.to_le_bytes());
    for sp in spokes {
        hasher.update(sp.index.as_bytes());
        hasher.update(sp.native_dim.to_le_bytes());
        for &v in &sp.q_core {
            hasher.update(v.to_le_bytes());
        }
    }
    for tap in taps {
        hasher.update(tap.summary.tap_index.to_le_bytes());
        hasher.update(tap.summary.layer_index.to_le_bytes());
        for &v in &tap.q_ext {
            hasher.update(v.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())[..12].to_string()
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consensus::{ConsensusConfig, ConsensusSpokeSpec, SpokeRole};
    use rand::Rng;

    fn make_synthetic_setup() -> (
        ConsensusWorkspace,
        HashMap<String, HashMap<String, Vec<f32>>>,
        Vec<(String, Vec<f32>)>,
        Vec<f32>,
    ) {
        let mut rng = StdRng::seed_from_u64(0xC04A_5501);
        let n = 80_usize;
        let k_true = 10_usize;
        let d_a = 24_usize;
        let d_b = 20_usize;
        let d_ext = 28_usize;

        let make_ortho = |rows: usize, cols: usize, rng: &mut StdRng| -> DMatrix<f64> {
            let mut m = DMatrix::<f64>::zeros(rows, cols);
            for r in 0..rows {
                for c in 0..cols {
                    m[(r, c)] = rng.gen_range(-1.0..1.0);
                }
            }
            let qr = m.qr();
            qr.q().columns(0, cols).into_owned()
        };

        let a_proj = make_ortho(d_a, k_true, &mut rng);
        let b_proj = make_ortho(d_b, k_true, &mut rng);
        let e_proj = make_ortho(d_ext, k_true, &mut rng);

        let mut map_a = HashMap::new();
        let mut map_b = HashMap::new();
        let mut ext_anchors = Vec::with_capacity(n);

        for i in 0..n {
            let iri = format!("https://subtexture.org/demo/store/pan/Image/img{i:03}");
            let mut z = DMatrix::<f64>::zeros(k_true, 1);
            for c in 0..k_true {
                z[(c, 0)] = rng.gen_range(-1.0..1.0);
            }
            let va = &a_proj * &z;
            let vb = &b_proj * &z;
            let ve = &e_proj * &z;
            map_a.insert(
                iri.clone(),
                (0..d_a)
                    .map(|j| (va[(j, 0)] + rng.gen_range(-0.02..0.02)) as f32)
                    .collect(),
            );
            map_b.insert(
                iri.clone(),
                (0..d_b)
                    .map(|j| (vb[(j, 0)] + rng.gen_range(-0.02..0.02)) as f32)
                    .collect(),
            );
            ext_anchors.push((
                iri,
                (0..d_ext)
                    .map(|j| (ve[(j, 0)] + rng.gen_range(-0.02..0.02)) as f32)
                    .collect(),
            ));
        }

        let mut vectors_by_index = HashMap::new();
        vectors_by_index.insert("spoke-a".to_string(), map_a);
        vectors_by_index.insert("spoke-b".to_string(), map_b);

        let cfg = ConsensusConfig {
            enabled: true,
            core_dim: k_true,
            shell_dino_residual_dim: 4,
            min_anchors: 32,
            target_anchors: 200,
            rotation_null_draws: 100,
            latency_weighting: false,
            spokes: vec![
                ConsensusSpokeSpec {
                    name: "a".into(),
                    index: "spoke-a".into(),
                    family: "a".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
                ConsensusSpokeSpec {
                    name: "b".into(),
                    index: "spoke-b".into(),
                    family: "b".into(),
                    role: SpokeRole::CoreAndShell,
                    optional: false,
                },
            ],
            ..ConsensusConfig::default()
        };
        let ws = ConsensusWorkspace::fit(&vectors_by_index, &cfg).expect("fit workspace");
        let mut dir = vec![0.0_f32; k_true];
        dir[0] = 0.8;
        dir[1] = -0.6;
        (ws, vectors_by_index, ext_anchors, dir)
    }

    #[test]
    fn bridge_preserves_identity_and_handles_orthogonal_judge_rotation() {
        let (ws, vectors, ext_anchors, dir) = make_synthetic_setup();
        let bridge = Krea2CompassBridge::fit_from_workspace_and_taps(
            "demo/store",
            "punctum",
            "http://127.0.0.1:7407/forge-neo/sdapi/v1/punctum-encode",
            &ws,
            &vectors,
            &[(8, 26, ext_anchors)],
            250,
        )
        .expect("fit bridge");

        assert!(bridge.taps[0].summary.passed_gate);
        assert!(bridge.taps[0].summary.holdout_cosine > 0.85);

        // Self-identity: transferring from the same workspace recovers `dir` to machine precision.
        let transferred = bridge
            .transfer_core_direction(&ws, &dir)
            .expect("self transfer");
        let self_cos: f32 = transferred.iter().zip(&dir).map(|(a, b)| a * b).sum();
        assert!(self_cos > 0.9999, "expected exact self-transfer, got {self_cos}");

        // Orthogonal rotation of a second judge's workspace basis (R * Q_core, R * u_core)
        // must transfer back to the exact same canonical direction.
        let mut rng = StdRng::seed_from_u64(0x5E1C_1E01);
        let k = ws.core_dim;
        let mut raw_r = DMatrix::<f64>::zeros(k, k);
        for r in 0..k {
            for c in 0..k {
                raw_r[(r, c)] = rng.gen_range(-1.0..1.0);
            }
        }
        let rot = raw_r.qr().q();
        let mut ws_rot = ws.clone();
        for sp in &mut ws_rot.spokes {
            let mut q_mat = DMatrix::<f64>::zeros(k, sp.native_dim);
            for r in 0..k {
                for j in 0..sp.native_dim {
                    q_mat[(r, j)] = sp.q_core[r * sp.native_dim + j] as f64;
                }
            }
            let rq = &rot * q_mat;
            for r in 0..k {
                for j in 0..sp.native_dim {
                    sp.q_core[r * sp.native_dim + j] = rq[(r, j)] as f32;
                }
            }
        }
        let mut u_rot = vec![0.0_f32; k];
        for r in 0..k {
            let mut acc = 0.0_f64;
            for c in 0..k {
                acc += rot[(r, c)] * (dir[c] as f64);
            }
            u_rot[r] = acc as f32;
        }
        let from_rot = bridge
            .transfer_core_direction(&ws_rot, &u_rot)
            .expect("rotated transfer");
        let rot_cos: f32 = from_rot.iter().zip(&dir).map(|(a, b)| a * b).sum();
        assert!(rot_cos > 0.9999, "expected rotation invariance, got {rot_cos}");

        // Disk round-trip + payload emission check.
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("krea2-compass-bridge.json");
        bridge.save_to_path(&path).expect("save bridge");
        let reloaded = Krea2CompassBridge::load_from_path(&path)
            .expect("load bridge")
            .expect("some bridge");
        assert_eq!(reloaded.bridge_digest, bridge.bridge_digest);

        let payload = reloaded
            .build_steer_payload(
                "demo/store",
                vec![SteerAxisContribution {
                    axis: "punctum".into(),
                    weight: 0.20,
                    trials: 100,
                }],
                "punctum:0.20",
                &transferred,
                0.20,
                None,
                None,
                None,
            )
            .expect("build payload");
        let args = payload.alwayson_scripts["Punctum Steer"]["args"]
            .as_array()
            .expect("args array");
        assert_eq!(args.len(), 4);
        assert_eq!(args[0], serde_json::json!(true));
        assert_eq!(args[3], serde_json::json!("8"));
    }

    #[test]
    fn parse_axes_and_blend_work() {
        let parsed = parse_axes_spec("punctum:0.15,aesthetic:0.10,arousal:-0.05", 0.20)
            .expect("parse");
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0], ("punctum".into(), 0.15));
        assert_eq!(parsed[2], ("arousal".into(), -0.05));
        assert_eq!(
            format_axes_spec(&parsed),
            "punctum:0.15,aesthetic:0.10,arousal:-0.05"
        );

        let (u, eta) = blend_core_directions(&[
            (vec![1.0, 0.0, 0.0], 0.15),
            (vec![0.0, 1.0, 0.0], 0.20),
        ])
        .expect("blend");
        assert!((eta - 0.25).abs() < 1e-5);
        assert!((u[0] - 0.6).abs() < 1e-5);
        assert!((u[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn outlier_sink_dimensions_do_not_hijack_procrustes_or_steering_vector() {
        let (ws, vectors, mut ext_anchors, dir) = make_synthetic_setup();
        let mut rng = StdRng::seed_from_u64(0x6E44_A312);
        // Append two massive attention-sink outlier dimensions (mean ~2500, std ~250)
        // so raw uncentered vectors have cosine > 0.999 and raw variance is > 50,000x
        // larger than semantic dimensions.
        for (_, vec) in &mut ext_anchors {
            vec.push(2500.0 + rng.gen_range(-400.0..400.0));
            vec.push(-1800.0 + rng.gen_range(-350.0..350.0));
        }
        let d_total = ext_anchors[0].1.len();

        let bridge = Krea2CompassBridge::fit_from_workspace_and_taps(
            "demo/store",
            "punctum",
            "http://127.0.0.1:7406/percept/text-encode",
            &ws,
            &vectors,
            &[(32, 32, ext_anchors)],
            250,
        )
        .expect("fit bridge despite outlier dims");

        assert!(bridge.taps[0].summary.passed_gate);
        assert!(
            bridge.taps[0].summary.holdout_cosine > 0.80,
            "expected high semantic holdout cosine despite outlier dims, got {}",
            bridge.taps[0].summary.holdout_cosine
        );

        let transferred = bridge
            .transfer_core_direction(&ws, &dir)
            .expect("transfer dir");
        // Verify reverse steering direction (`Q_ext^T * transferred`) puts negligible
        // energy into the two trailing outlier sink dimensions.
        let q = &bridge.taps[0].q_ext;
        let k = ws.core_dim;
        let mut raw = vec![0.0_f64; d_total];
        for r in 0..k {
            let dr = transferred[r] as f64;
            let row = &q[r * d_total..(r + 1) * d_total];
            for j in 0..d_total {
                raw[j] += row[j] as f64 * dr;
            }
        }
        let total_energy: f64 = raw.iter().map(|x| x * x).sum();
        let sink_energy = raw[d_total - 2] * raw[d_total - 2] + raw[d_total - 1] * raw[d_total - 1];
        assert!(
            sink_energy / total_energy < 0.01,
            "expected <1% steering energy in sink dimensions, got {}",
            sink_energy / total_energy
        );
    }

    #[test]
    fn shell_bridge_fits_svis_and_attaches_dit_payload() {
        let (ws, vectors, ext_anchors, dir) = make_synthetic_setup();
        let core_bridge = Krea2CompassBridge::fit_from_workspace_and_taps(
            "demo/store",
            "punctum",
            "http://127.0.0.1:7407/forge-neo/sdapi/v1/punctum-encode",
            &ws,
            &vectors,
            &[(8, 26, ext_anchors.clone())],
            250,
        )
        .expect("fit core bridge");

        // Build synthetic DiT block descriptors correlated with spoke-b's S_vis residual (`w_shell`).
        let sp_b = ws
            .spokes
            .iter()
            .find(|s| s.shell_dim > 0)
            .expect("CoreAndShell spoke");
        let k_s = sp_b.shell_dim;
        let d_dit = 32_usize;
        let mut rng = StdRng::seed_from_u64(0xD170_B13C);
        let mut embed_mat = DMatrix::<f64>::zeros(d_dit, k_s);
        for r in 0..d_dit {
            for c in 0..k_s {
                embed_mat[(r, c)] = rng.gen_range(-1.0..1.0);
            }
        }
        let b_map = vectors.get(&sp_b.index).expect("spoke-b vectors");
        let mut dit_anchors: Vec<(String, Vec<f32>)> = Vec::new();
        for (iri, v_b) in b_map {
            let mut zs = DMatrix::<f64>::zeros(k_s, 1);
            for r in 0..k_s {
                let row = &sp_b.w_shell[r * sp_b.native_dim..(r + 1) * sp_b.native_dim];
                let mut acc = 0.0_f64;
                for j in 0..sp_b.native_dim {
                    acc += (row[j] as f64) * ((v_b[j] - sp_b.mean[j]) as f64);
                }
                zs[(r, 0)] = acc;
            }
            let y = &embed_mat * zs;
            let vec_f32: Vec<f32> = (0..d_dit)
                .map(|j| (y[(j, 0)] + rng.gen_range(-0.02..0.02)) as f32)
                .collect();
            dit_anchors.push((iri.clone(), vec_f32));
        }
        dit_anchors.sort_by(|a, b| a.0.cmp(&b.0));

        let dit_bridge = Krea2CompassBridge::fit_shell_from_workspace_and_taps(
            "demo/store",
            "punctum",
            "SingleStreamDiT.blocks",
            &ws,
            &vectors,
            &[(19, 3, dit_anchors)],
            250,
        )
        .expect("fit S_vis DiT shell bridge");
        assert!(dit_bridge.taps[0].summary.passed_gate);
        assert!(dit_bridge.taps[0].summary.holdout_cosine > 0.70);

        let transferred_core = core_bridge
            .transfer_core_direction(&ws, &dir)
            .expect("transfer core");
        let mut payload = core_bridge
            .build_steer_payload(
                "demo/store",
                vec![SteerAxisContribution {
                    axis: "punctum".into(),
                    weight: 0.20,
                    trials: 120,
                }],
                "punctum:0.20",
                &transferred_core,
                0.20,
                None,
                None,
                None,
            )
            .expect("build stage 1 payload");

        let mut native_resid = vec![0.0_f32; sp_b.native_dim];
        for j in 0..sp_b.native_dim {
            native_resid[j] = sp_b.w_shell[j];
        }
        let d_shell = dit_bridge
            .project_native_spoke_direction(&sp_b.index, &native_resid)
            .expect("project shell dir");
        dit_bridge
            .attach_dit_shell(&mut payload, &d_shell, 0.08, None, None)
            .expect("attach stage 2 DiT shell");

        assert_eq!(payload.dit_blocks, Some(vec![19]));
        let parsed: serde_json::Value =
            serde_json::from_str(&payload.vector_map_json).expect("valid json");
        assert!(parsed.get("8").is_some(), "Stage 1 text tap preserved");
        assert!(parsed.get("dit_19").is_some(), "Stage 2 DiT block attached");
        assert_eq!(parsed["_dit_eta"], serde_json::json!(0.08));
        assert!(parsed["_meta"]["ditBridgeDigest"].is_string());
    }
}
