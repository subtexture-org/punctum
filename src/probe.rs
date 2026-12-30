//! Generalizing multi-index preference probe & active 60/20/20 + MMR queue sampler.
//!
//! Architecture:
//!   - **5-head bootstrap ensemble of L2-regularized additive linear probes**
//!     (`u_h(x) = b_h + sum_m w_{h,m} dot x_m`) trained over any configured set
//!     of Pan embedding indexes (`qwen3-vl-embedding-2b`, `dinov3-vith16plus-s512-clsmean`,
//!     etc.), using unified **Solo Bernoulli + Duel/Trio/Quad Plackett-Luce** losses
//!     with 21-day exponential temporal decay.
//!   - **In-place Pan scoring:** `TrainedProbe::pan_index_heads_and_bias()` hands
//!     the per-index weight vectors + biases to `pand` `POST /pan/{org}/{store}/score`,
//!     which scores every non-rejected image in-place without concatenating matrices.
//!   - **Active Queue (`sample_queue_from_shortlist`):** 60% `gray-zone`,
//!     20% `confirm`, 20% `explore` — deduplicated via MMR (`gamma = 0.4`) with
//!     a cosine distance floor (`> 0.04`) inside every multi-image slate.

use crate::consensus::{
    latency_margin_weight, ConsensusConfig, ConsensusDiagnostics, ConsensusWorkspace,
};
use crate::model::{
    binary_entropy_normalized, plackett_luce_grad_wrt_utilities, sigmoid, temporal_sample_weight,
    CandidateSlot, SamplingStrategy, TrialFormat, TrialOutcome, TrialRecord,
};
#[cfg(test)]
use crate::model::ImageScore;
use crate::vectors::PanIndexHeads;
use chrono::{DateTime, FixedOffset};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const ENSEMBLE_HEADS: usize = 5;
#[cfg(test)]
const DEFAULT_L2_LAMBDA: f32 = 0.08;
const TRAIN_EPOCHS: usize = 45;
const TRAIN_LR: f32 = 0.25;
const MMR_GAMMA: f64 = 0.4;
const MIN_COSINE_DISTANCE: f32 = 0.12;
const HARD_DEDUP_COSINE_DISTANCE: f32 = 0.005;
/// Equalizes expected L2 block energy (`||z_m||_2 ~ BLOCK_NORM_SCALE`) across
/// unit-norm L2 embeddings (`qwen3-vl`, `dinov3`) and standardized `raw` feature
/// channels (`1 / sqrt(dim)`), preventing high-dimensional raw channels from
/// drowning out scene and composition during gradient descent.
pub const PROBE_SCALING_VERSION: &str = "unit-block-v2";
pub const CONSENSUS_SCALING_VERSION: &str = "consensus-core-v1";
pub const CONSENSUS_V2_SCALING_VERSION: &str = "consensus-core-v2";
const BLOCK_NORM_SCALE: f32 = 4.0;
const CV_FOLDS: usize = 5;
const CONSENSUS_CORE_VIRTUAL_INDEX: &str = "__consensus_core__";
const CONSENSUS_SHELL_VIRTUAL_INDEX: &str = "__consensus_shell__";
const CONSENSUS_RESID_VIRTUAL_PREFIX: &str = "__consensus_resid__";

#[derive(Clone, Debug, Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct QueueSlate {
    pub sampling_strategy: SamplingStrategy,
    pub candidates: Vec<CandidateSlot>,
}

#[derive(Clone, Debug, Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct QueueResponse {
    pub slates: Vec<QueueSlate>,
}

#[derive(Clone, Debug)]
pub struct ProbeIndexSpec {
    pub index: String,
    pub dim: usize,
    pub l2_lambda: f32,
    pub optional: bool,
    pub raw: bool,
}

#[derive(Clone, Debug)]
struct MultiIndexLinearHead {
    /// Parallel to `TrainedProbe::index_specs`: one weight vector per active index
    /// (with per-feature standardization scale already folded in for `raw` indexes).
    weights_by_index: Vec<Vec<f32>>,
    /// Parallel to `TrainedProbe::index_specs`: `Some(pb)` for `optional` indexes
    /// (with raw standardization offset folded in), `None` for required indexes.
    present_bias_by_index: Vec<Option<f32>>,
    /// Empirical mean raw logit (`dot(w_m, x_m) + pb_m`) across training images where
    /// index `m` is present, so single-image per-channel attribution is centered at zero.
    baseline_logit_by_index: Vec<f32>,
    bias: f32,
}

#[derive(Clone, Debug, Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ChannelBreakdown {
    pub channel: String,
    pub index: String,
    pub present: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_present: Option<bool>,
    /// Mean logit contribution relative to the training-set average for this channel.
    pub centered_logit: f64,
    /// Exact uncentered additive term (`dot(w_m, x_m) + present_bias_m`).
    pub raw_logit: f64,
    /// Standard deviation of this channel's logit across the 5 bootstrap heads.
    pub head_std: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_centered_logit: Option<f64>,
    /// Winner-minus-loser logit contribution on this channel (`compare` provided).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_logit: Option<f64>,
    /// Share of positive channel lift (`[0, 1]`) carried by this channel.
    pub positive_share: f64,
}

#[derive(Clone, Debug, Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ImageAttribution {
    pub axis: String,
    pub image_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_image_id: Option<String>,
    pub mean_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_mean_score: Option<f64>,
    pub mean_logit: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_mean_logit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_logit: Option<f64>,
    pub base_bias: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dominant_channel: Option<String>,
    /// Preference lift explained by the shared cross-modal Consensus Core (`M_core`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub core_studium_logit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_core_studium_logit: Option<f64>,
    /// Preference lift explained by language/semantic spoke residuals orthogonal to `M_core`
    /// (`S_sem`, populated under lossless spectral `consensus-core-v2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic_residual_logit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_semantic_residual_logit: Option<f64>,
    /// Preference lift explained strictly by visual craft (`S_vis`: orthogonal DINOv3
    /// residual + color/light + pose/depth + expression).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual_craft_shell_logit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_visual_craft_shell_logit: Option<f64>,
    /// Optional subject-identity lift (`buffalo-l-primary-v1`), kept separate from craft.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identity_logit: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_identity_logit: Option<f64>,
    /// Perceiver Horizon `p(x) ∈ (0, 1)` measuring cross-spoke dispersion and residual craft.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perceiver_horizon_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_perceiver_horizon_p: Option<f64>,
    pub channels: Vec<ChannelBreakdown>,
}

pub fn channel_slug_for_index(index: &str) -> String {
    match index {
        "qwen3-vl-embedding-8b" | "qwen3-vl-embedding-2b" => "scene".into(),
        "dinov3-vith16plus-s512-clsmean" => "composition".into(),
        "siglip2-so400m-patch14-384" => "semantics-vis".into(),
        "topiq-nr" => "quality".into(),
        "color-light-craft-v1" => "light-color".into(),
        "pose-depth-geo-v1" => "pose-framing".into(),
        "buffalo-l-primary-v1" => "identity".into(),
        "face-affect-v1" => "expression".into(),
        other => other.into(),
    }
}

#[derive(Clone, Debug)]
struct ConsensusHeadState {
    spectral_lossless: bool,
    u_core: Vec<f32>,
    u_shell: Vec<f32>,
    u_spoke_resids: Vec<Vec<f32>>,
    core_baseline: f32,
    shell_baseline: f32,
    spoke_resid_baselines: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct TrainedProbe {
    /// Ordered active index specs participating in this probe.
    index_specs: Vec<ProbeIndexSpec>,
    heads: Vec<MultiIndexLinearHead>,
    scaling_version: String,
    cv_accuracy: Option<f64>,
    cv_pairs: usize,
    consensus: Option<Arc<ConsensusWorkspace>>,
    consensus_heads: Vec<ConsensusHeadState>,
}

#[derive(Clone, Debug)]
pub struct ShortlistCandidate {
    pub image_iri: String,
    pub mean: f64,
    pub std: f64,
    pub percentile: f64,
    pub uncertainty: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Shortlist {
    pub top: Vec<ShortlistCandidate>,
    pub gray_zone: Vec<ShortlistCandidate>,
    pub random: Vec<ShortlistCandidate>,
    pub vectors: HashMap<String, Vec<f32>>,
    /// Primary-index vectors of images previously skipped by this judge across any axis,
    /// used to damp gray-zone sampling around skipped clusters.
    pub skipped_vectors: Vec<Vec<f32>>,
}

pub fn uncertainty_from_mean_std(mean: f64, std: f64) -> f64 {
    let entropy = binary_entropy_normalized(mean);
    (0.65 * entropy + 0.35 * (std * 4.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

enum MultiTrainingExample {
    Solo {
        /// Parallel to `active_specs`: `Some(vec)` when present, `None` when an optional index is absent.
        vecs: Vec<Option<Vec<f32>>>,
        liked: bool,
        weight: f32,
    },
    Slate {
        /// `candidates[c][m]` = `Some(vec)` when present, `None` when an optional index is absent.
        candidates: Vec<Vec<Option<Vec<f32>>>>,
        winner_idx: usize,
        weight: f32,
    },
}

const MIN_OPTIONAL_TRAINING_VECTORS: usize = 5;

impl TrainedProbe {
    pub fn index_names(&self) -> Vec<String> {
        self.index_specs.iter().map(|s| s.index.clone()).collect()
    }

    pub fn index_specs(&self) -> &[ProbeIndexSpec] {
        &self.index_specs
    }

    pub fn scaling_version(&self) -> &str {
        &self.scaling_version
    }

    pub fn cv_accuracy(&self) -> Option<f64> {
        self.cv_accuracy
    }

    pub fn cv_pairs(&self) -> usize {
        self.cv_pairs
    }

    pub fn consensus_diagnostics(&self) -> Option<&ConsensusDiagnostics> {
        self.consensus.as_ref().map(|ws| &ws.diagnostics)
    }

    pub fn consensus_workspace(&self) -> Option<&ConsensusWorkspace> {
        self.consensus.as_deref()
    }

    /// Mean `u_core` preference direction across the 5 bootstrap ensemble heads.
    pub fn mean_core_direction(&self) -> Option<Vec<f32>> {
        let ws = self.consensus.as_deref()?;
        if self.consensus_heads.is_empty() || ws.core_dim == 0 {
            return None;
        }
        let k = ws.core_dim;
        let mut sum = vec![0.0_f64; k];
        let mut count = 0_usize;
        for ch in &self.consensus_heads {
            if ch.u_core.len() == k {
                for j in 0..k {
                    sum[j] += ch.u_core[j] as f64;
                }
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        Some(sum.iter().map(|&v| (v / (count as f64)) as f32).collect())
    }

    /// Mean orthogonal visual-craft residual preference direction (`S_vis`) in the
    /// native coordinates of `spoke_index` (e.g. `dinov3-vith16plus-s512-clsmean`)
    /// across the 5 bootstrap ensemble heads.
    pub fn mean_visual_shell_native_direction(&self, spoke_index: &str) -> Option<Vec<f32>> {
        let ws = self.consensus.as_deref()?;
        let si = ws.spokes.iter().position(|s| s.index == spoke_index)?;
        let sp = &ws.spokes[si];
        let d_native = sp.native_dim;
        if self.consensus_heads.is_empty() || d_native == 0 {
            return None;
        }
        let mut shell_offset = 0_usize;
        for prev in &ws.spokes[..si] {
            shell_offset += prev.shell_dim;
        }

        let mut sum = vec![0.0_f64; d_native];
        let mut count = 0_usize;
        for ch in &self.consensus_heads {
            if ch.spectral_lossless {
                if let Some(resid) = ch.u_spoke_resids.get(si).filter(|v| v.len() == d_native) {
                    for j in 0..d_native {
                        sum[j] += resid[j] as f64;
                    }
                    count += 1;
                }
            } else if sp.shell_dim > 0
                && ch.u_shell.len() >= shell_offset + sp.shell_dim
                && sp.w_shell.len() == sp.shell_dim * d_native
            {
                let sl = &ch.u_shell[shell_offset..shell_offset + sp.shell_dim];
                for r in 0..sp.shell_dim {
                    let wr = sl[r] as f64;
                    let row = &sp.w_shell[r * d_native..(r + 1) * d_native];
                    for j in 0..d_native {
                        sum[j] += wr * (row[j] as f64);
                    }
                }
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let avg: Vec<f32> = sum.iter().map(|&v| (v / (count as f64)) as f32).collect();
        let norm: f64 = avg.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return None;
        }
        Some(avg)
    }

    /// Build the exact `indexes: [{ index, heads, optional?, present_bias? }]` + `bias`
    /// payload for `pand` `POST /score`.
    pub fn pan_index_heads_and_bias(&self) -> (Vec<PanIndexHeads>, Vec<f32>) {
        let mut indexes = Vec::with_capacity(self.index_specs.len());
        for (m, spec) in self.index_specs.iter().enumerate() {
            let heads = self
                .heads
                .iter()
                .map(|h| h.weights_by_index[m].clone())
                .collect();
            let present_bias = if spec.optional {
                Some(
                    self.heads
                        .iter()
                        .map(|h| h.present_bias_by_index[m].unwrap_or(0.0))
                        .collect(),
                )
            } else {
                None
            };
            indexes.push(PanIndexHeads {
                index: spec.index.clone(),
                heads,
                optional: spec.optional,
                present_bias,
            });
        }
        let bias = self.heads.iter().map(|h| h.bias).collect();
        (indexes, bias)
    }

    /// Fit a 5-head additive multi-index bootstrap ensemble from `trials`.
    /// Supports both required (`optional == false`) and sparse (`optional == true`)
    /// indexes, as well as `raw == true` feature vectors (standardized per dimension
    /// during fitting and folded back into exported weights + bias for `pand`).
    /// Returns `None` if fewer than 3 usable examples have vectors in every required index.
    pub fn fit_multi_index(
        specs: &[ProbeIndexSpec],
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        trials: &[TrialRecord],
        now: DateTime<FixedOffset>,
    ) -> Option<Self> {
        Self::fit_multi_index_with_consensus(specs, vectors_by_index, trials, now, None)
    }

    /// Fit generalizing 5-head multi-index ensemble probe, optionally routing
    /// configured cross-modal spokes through `M_core ⊕ S_vis` Generalized Procrustes
    /// consensus and folding the fitted weights analytically back into native Pan
    /// index coordinates for zero-overhead `POST /score` execution.
    pub fn fit_multi_index_with_consensus(
        specs: &[ProbeIndexSpec],
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        trials: &[TrialRecord],
        now: DateTime<FixedOffset>,
        consensus_cfg: Option<&ConsensusConfig>,
    ) -> Option<Self> {
        if specs.is_empty()
            || specs.iter().any(|s| s.dim == 0)
            || !specs.iter().any(|s| !s.optional)
        {
            return None;
        }

        // Collect unique image IRIs appearing in usable trials to compute
        // per-feature standardization stats and drop under-populated optional indexes.
        let mut trial_iris: HashSet<&str> = HashSet::new();
        for t in trials {
            if t.is_afk {
                continue;
            }
            for c in &t.candidates {
                trial_iris.insert(c.image_id.as_str());
            }
        }

        // Keep all required indexes; keep optional indexes only if enough judged
        // images actually have vectors in them to estimate stable weights/stats.
        let mut active_specs: Vec<ProbeIndexSpec> = Vec::with_capacity(specs.len());
        for spec in specs {
            if !spec.optional {
                active_specs.push(spec.clone());
                continue;
            }
            let present_count = vectors_by_index
                .get(&spec.index)
                .map(|m| {
                    trial_iris
                        .iter()
                        .filter(|&&iri| m.get(iri).is_some_and(|v| v.len() == spec.dim))
                        .count()
                })
                .unwrap_or(0);
            if present_count >= MIN_OPTIONAL_TRAINING_VECTORS {
                active_specs.push(spec.clone());
            }
        }

        let use_latency_weight = consensus_cfg.is_some_and(|c| c.latency_weighting);

        // Try fitting the `M_core ⊕ S_vis` ConsensusWorkspace when enabled and all
        // participating spokes are required active indexes in this probe.
        let maybe_ws: Option<Arc<ConsensusWorkspace>> = consensus_cfg.and_then(|cfg| {
            if !cfg.enabled {
                return None;
            }
            let mut filtered_cfg = cfg.clone();
            filtered_cfg.spokes.retain(|sp| {
                active_specs
                    .iter()
                    .any(|a| a.index == sp.index && !a.optional && !a.raw)
            });
            if filtered_cfg.spokes.len() < 2 {
                return None;
            }
            let mut ws = ConsensusWorkspace::fit(vectors_by_index, &filtered_cfg)?;
            // Self-protecting alignment gate: only fold through M_core when cross-spoke
            // alignment is genuinely above null.
            if ws.diagnostics.holdout_cosine <= 0.05 || ws.diagnostics.rotation_null_p >= 0.05 {
                return None;
            }
            let (lat_rho, lat_n) = ws.compute_latency_horizon_spearman(vectors_by_index, trials);
            ws.diagnostics.latency_horizon_spearman = lat_rho;
            ws.diagnostics.latency_horizon_trials = lat_n;
            Some(Arc::new(ws))
        });

        if let Some(ws) = maybe_ws {
            let use_spectral = consensus_cfg.is_some_and(|c| c.spectral_lossless);
            let probe_opt = if use_spectral {
                let c_l2 = consensus_cfg.map(|c| c.core_l2_lambda).unwrap_or(0.05);
                let r_l2 = consensus_cfg.map(|c| c.residual_l2_lambda).unwrap_or(0.14);
                Self::fit_spectral_consensus_probe(
                    &active_specs,
                    vectors_by_index,
                    trials,
                    &trial_iris,
                    now,
                    use_latency_weight,
                    c_l2,
                    r_l2,
                    ws,
                )
            } else {
                Self::fit_folded_consensus_probe(
                    &active_specs,
                    vectors_by_index,
                    trials,
                    &trial_iris,
                    now,
                    use_latency_weight,
                    ws,
                )
            };
            if let Some(probe) = probe_opt {
                return Some(probe);
            }
        }

        // Compute per-dimension (mean, inv_std) for each `raw` index across training images.
        let mut norm_stats: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::with_capacity(active_specs.len());
        for spec in &active_specs {
            if !spec.raw {
                norm_stats.push(None);
                continue;
            }
            let mut mean = vec![0.0_f64; spec.dim];
            let mut m2 = vec![0.0_f64; spec.dim];
            let mut count = 0_usize;
            if let Some(map) = vectors_by_index.get(&spec.index) {
                for &iri in &trial_iris {
                    if let Some(v) = map.get(iri) {
                        if v.len() == spec.dim {
                            count += 1;
                            let n = count as f64;
                            for j in 0..spec.dim {
                                let x = v[j] as f64;
                                let delta = x - mean[j];
                                mean[j] += delta / n;
                                m2[j] += delta * (x - mean[j]);
                            }
                        }
                    }
                }
            }
            let mean_f32: Vec<f32> = mean.iter().map(|&m| m as f32).collect();
            let block_factor = BLOCK_NORM_SCALE / (spec.dim.max(1) as f32).sqrt();
            let inv_std_f32: Vec<f32> = if count >= 2 {
                m2.iter()
                    .map(|&s| {
                        let std = (s / (count as f64)).sqrt();
                        if std > 1e-6 {
                            ((1.0 / std) as f32) * block_factor
                        } else {
                            0.0_f32
                        }
                    })
                    .collect()
            } else {
                vec![0.0_f32; spec.dim]
            };
            norm_stats.push(Some((mean_f32, inv_std_f32)));
        }

        let gather_image = |iri: &str| -> Option<Vec<Option<Vec<f32>>>> {
            let mut out = Vec::with_capacity(active_specs.len());
            for (m, spec) in active_specs.iter().enumerate() {
                let maybe_v = vectors_by_index
                    .get(&spec.index)
                    .and_then(|map| map.get(iri))
                    .filter(|v| v.len() == spec.dim);
                match maybe_v {
                    Some(v) => {
                        if let Some((ref mean, ref inv_std)) = norm_stats[m] {
                            let mut z = Vec::with_capacity(spec.dim);
                            for j in 0..spec.dim {
                                z.push((v[j] - mean[j]) * inv_std[j]);
                            }
                            out.push(Some(z));
                        } else {
                            out.push(Some(v.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
                        }
                    }
                    None => {
                        if spec.optional {
                            out.push(None);
                        } else {
                            return None;
                        }
                    }
                }
            }
            Some(out)
        };

        let mut examples: Vec<MultiTrainingExample> = Vec::new();

        for t in trials {
            if t.is_afk {
                continue;
            }
            let age_days = (now - t.created_date).num_seconds().max(0) as f64 / 86_400.0;
            let lat_w = if use_latency_weight {
                latency_margin_weight(t.decision_milliseconds)
            } else {
                1.0
            };
            let weight = (temporal_sample_weight(age_days, None, 21.0, 7.0, 0.5) * lat_w) as f32;
            if weight < 1e-4 {
                continue;
            }
            match (t.trial_format, t.trial_outcome) {
                (TrialFormat::Solo, TrialOutcome::Liked | TrialOutcome::Disliked) => {
                    if let Some(c) = t.candidates.first() {
                        if let Some(vecs) = gather_image(&c.image_id) {
                            examples.push(MultiTrainingExample::Solo {
                                vecs,
                                liked: t.trial_outcome == TrialOutcome::Liked,
                                weight,
                            });
                        }
                    }
                }
                (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::Selected) => {
                    if let Some(win_iri) = &t.winner_id {
                        let mut cands = Vec::with_capacity(t.candidates.len());
                        let mut win_idx = None;
                        for c in &t.candidates {
                            if let Some(vecs) = gather_image(&c.image_id) {
                                if &c.image_id == win_iri {
                                    win_idx = Some(cands.len());
                                }
                                cands.push(vecs);
                            }
                        }
                        if let Some(wi) = win_idx {
                            if cands.len() >= 2 {
                                examples.push(MultiTrainingExample::Slate {
                                    candidates: cands,
                                    winner_idx: wi,
                                    weight,
                                });
                            }
                        }
                    }
                }
                (
                    TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad,
                    TrialOutcome::None | TrialOutcome::All,
                ) => {
                    let liked = t.trial_outcome == TrialOutcome::All;
                    for c in &t.candidates {
                        if let Some(vecs) = gather_image(&c.image_id) {
                            examples.push(MultiTrainingExample::Solo {
                                vecs,
                                liked,
                                weight: weight * 0.5,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        if examples.len() < 3 {
            return None;
        }

        let mut rng = StdRng::seed_from_u64(0x5055_4E43_5455_4D01 ^ (examples.len() as u64));
        let mut heads = Vec::with_capacity(ENSEMBLE_HEADS);

        for head_idx in 0..ENSEMBLE_HEADS {
            let mut mult = vec![0.0_f32; examples.len()];
            if head_idx == 0 {
                mult.fill(1.0);
            } else {
                for _ in 0..examples.len() {
                    let pick = rng.gen_range(0..examples.len());
                    mult[pick] += 1.0;
                }
            }
            let mut head = fit_single_multi_head(&active_specs, &examples, &mult);
            // Fold block-energy scaling (`(x - mean) * inv_std` for `raw` channels,
            // `BLOCK_NORM_SCALE` for unit-norm L2 channels) directly into exported
            // weights and biases so `pand` scores unscaled vectors identically.
            for (m, spec) in active_specs.iter().enumerate() {
                if let Some((ref mean, ref inv_std)) = norm_stats[m] {
                    let mut offset = 0.0_f64;
                    for j in 0..spec.dim {
                        let scaled_w = head.weights_by_index[m][j] * inv_std[j];
                        head.weights_by_index[m][j] = scaled_w;
                        offset -= (scaled_w as f64) * (mean[j] as f64);
                    }
                    if spec.optional {
                        let pb = head.present_bias_by_index[m].unwrap_or(0.0);
                        head.present_bias_by_index[m] = Some(pb + offset as f32);
                    } else {
                        head.bias += offset as f32;
                    }
                } else {
                    for w_j in &mut head.weights_by_index[m] {
                        *w_j *= BLOCK_NORM_SCALE;
                    }
                }
                // Record empirical mean raw logit across all training images (0.0 when optional index absent).
                let mut sum_raw = 0.0_f64;
                if let Some(map) = vectors_by_index.get(&spec.index) {
                    let pb_m = head.present_bias_by_index[m].unwrap_or(0.0);
                    for &iri in &trial_iris {
                        if let Some(v) = map.get(iri) {
                            if v.len() == spec.dim {
                                sum_raw += (dot(&head.weights_by_index[m], v) + pb_m) as f64;
                            }
                        }
                    }
                }
                head.baseline_logit_by_index[m] = if !trial_iris.is_empty() {
                    (sum_raw / (trial_iris.len() as f64)) as f32
                } else {
                    0.0
                };
            }
            heads.push(head);
        }

        let (cv_accuracy, cv_pairs) = compute_5fold_cv_accuracy(&active_specs, &examples);

        Some(Self {
            index_specs: active_specs,
            heads,
            scaling_version: PROBE_SCALING_VERSION.to_string(),
            cv_accuracy,
            cv_pairs,
            consensus: None,
            consensus_heads: Vec::new(),
        })
    }

    /// Fit a 5-head ensemble in `M_core ⊕ S_vis ⊕ deterministic` space and fold
    /// the consensus weights analytically back into native Pan index coordinates.
    #[allow(clippy::too_many_arguments)]
    fn fit_folded_consensus_probe(
        active_specs: &[ProbeIndexSpec],
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        trials: &[TrialRecord],
        trial_iris: &HashSet<&str>,
        now: DateTime<FixedOffset>,
        use_latency_weight: bool,
        ws: Arc<ConsensusWorkspace>,
    ) -> Option<Self> {
        let spoke_names: HashSet<&str> = ws.spoke_index_set().into_iter().collect();

        // Virtual specs: [M_core, (optional S_vis shell), ...non-spoke deterministic/identity specs]
        let mut virt_specs: Vec<ProbeIndexSpec> = Vec::new();
        virt_specs.push(ProbeIndexSpec {
            index: CONSENSUS_CORE_VIRTUAL_INDEX.into(),
            dim: ws.core_dim,
            l2_lambda: 0.08,
            optional: false,
            raw: false,
        });
        let has_shell = ws.shell_dim > 0;
        if has_shell {
            virt_specs.push(ProbeIndexSpec {
                index: CONSENSUS_SHELL_VIRTUAL_INDEX.into(),
                dim: ws.shell_dim,
                l2_lambda: 0.12,
                optional: false,
                raw: false,
            });
        }
        let non_spoke_offset = virt_specs.len();
        let mut non_spoke_orig_indices: Vec<usize> = Vec::new();
        for (orig_m, spec) in active_specs.iter().enumerate() {
            if !spoke_names.contains(spec.index.as_str()) {
                non_spoke_orig_indices.push(orig_m);
                virt_specs.push(spec.clone());
            }
        }

        // Compute per-dimension (mean, inv_std) for raw non-spoke specs.
        let mut norm_stats: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; virt_specs.len()];
        for (vm, spec) in virt_specs.iter().enumerate().skip(non_spoke_offset) {
            if !spec.raw {
                continue;
            }
            let mut mean = vec![0.0_f64; spec.dim];
            let mut m2 = vec![0.0_f64; spec.dim];
            let mut count = 0_usize;
            if let Some(map) = vectors_by_index.get(&spec.index) {
                for &iri in trial_iris {
                    if let Some(v) = map.get(iri) {
                        if v.len() == spec.dim {
                            count += 1;
                            let n = count as f64;
                            for j in 0..spec.dim {
                                let x = v[j] as f64;
                                let delta = x - mean[j];
                                mean[j] += delta / n;
                                m2[j] += delta * (x - mean[j]);
                            }
                        }
                    }
                }
            }
            let mean_f32: Vec<f32> = mean.iter().map(|&m| m as f32).collect();
            let block_factor = BLOCK_NORM_SCALE / (spec.dim.max(1) as f32).sqrt();
            let inv_std_f32: Vec<f32> = if count >= 2 {
                m2.iter()
                    .map(|&s| {
                        let std = (s / (count as f64)).sqrt();
                        if std > 1e-6 {
                            ((1.0 / std) as f32) * block_factor
                        } else {
                            0.0_f32
                        }
                    })
                    .collect()
            } else {
                vec![0.0_f32; spec.dim]
            };
            norm_stats[vm] = Some((mean_f32, inv_std_f32));
        }

        // Pre-project every unique trial image into virtual consensus coordinates once.
        let mut projected_cache: HashMap<&str, (Vec<f32>, Vec<f32>)> =
            HashMap::with_capacity(trial_iris.len());
        for &iri in trial_iris {
            let mut sp_map = HashMap::with_capacity(ws.spokes.len());
            let mut all_present = true;
            for sp in &ws.spokes {
                if let Some(v) = vectors_by_index
                    .get(&sp.index)
                    .and_then(|m| m.get(iri))
                    .filter(|v| v.len() == sp.native_dim)
                {
                    sp_map.insert(sp.index.as_str(), v.as_slice());
                } else {
                    all_present = false;
                    break;
                }
            }
            if all_present {
                if let Some((zc, zs, _)) = ws.project_image(&sp_map) {
                    projected_cache.insert(iri, (zc, zs));
                }
            }
        }

        let gather_virtual = |iri: &str| -> Option<Vec<Option<Vec<f32>>>> {
            let (zc, zs) = projected_cache.get(iri)?;
            let mut out = Vec::with_capacity(virt_specs.len());
            out.push(Some(zc.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
            if has_shell {
                out.push(Some(zs.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
            }
            for (vm, spec) in virt_specs.iter().enumerate().skip(non_spoke_offset) {
                let maybe_v = vectors_by_index
                    .get(&spec.index)
                    .and_then(|map| map.get(iri))
                    .filter(|v| v.len() == spec.dim);
                match maybe_v {
                    Some(v) => {
                        if let Some((ref mean, ref inv_std)) = norm_stats[vm] {
                            let mut z = Vec::with_capacity(spec.dim);
                            for j in 0..spec.dim {
                                z.push((v[j] - mean[j]) * inv_std[j]);
                            }
                            out.push(Some(z));
                        } else {
                            out.push(Some(v.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
                        }
                    }
                    None => {
                        if spec.optional {
                            out.push(None);
                        } else {
                            return None;
                        }
                    }
                }
            }
            Some(out)
        };

        let mut examples: Vec<MultiTrainingExample> = Vec::new();
        for t in trials {
            if t.is_afk {
                continue;
            }
            let age_days = (now - t.created_date).num_seconds().max(0) as f64 / 86_400.0;
            let lat_w = if use_latency_weight {
                latency_margin_weight(t.decision_milliseconds)
            } else {
                1.0
            };
            let weight = (temporal_sample_weight(age_days, None, 21.0, 7.0, 0.5) * lat_w) as f32;
            if weight < 1e-4 {
                continue;
            }
            match (t.trial_format, t.trial_outcome) {
                (TrialFormat::Solo, TrialOutcome::Liked | TrialOutcome::Disliked) => {
                    if let Some(c) = t.candidates.first() {
                        if let Some(vecs) = gather_virtual(&c.image_id) {
                            examples.push(MultiTrainingExample::Solo {
                                vecs,
                                liked: t.trial_outcome == TrialOutcome::Liked,
                                weight,
                            });
                        }
                    }
                }
                (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::Selected) => {
                    if let Some(win_iri) = &t.winner_id {
                        let mut cands = Vec::with_capacity(t.candidates.len());
                        let mut win_idx = None;
                        for c in &t.candidates {
                            if let Some(vecs) = gather_virtual(&c.image_id) {
                                if &c.image_id == win_iri {
                                    win_idx = Some(cands.len());
                                }
                                cands.push(vecs);
                            }
                        }
                        if let Some(wi) = win_idx {
                            if cands.len() >= 2 {
                                examples.push(MultiTrainingExample::Slate {
                                    candidates: cands,
                                    winner_idx: wi,
                                    weight,
                                });
                            }
                        }
                    }
                }
                (
                    TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad,
                    TrialOutcome::None | TrialOutcome::All,
                ) => {
                    let liked = t.trial_outcome == TrialOutcome::All;
                    for c in &t.candidates {
                        if let Some(vecs) = gather_virtual(&c.image_id) {
                            examples.push(MultiTrainingExample::Solo {
                                vecs,
                                liked,
                                weight: weight * 0.5,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        if examples.len() < 3 {
            return None;
        }

        let mut rng = StdRng::seed_from_u64(0x5055_4E43_5455_4D01 ^ (examples.len() as u64));
        let mut folded_heads = Vec::with_capacity(ENSEMBLE_HEADS);
        let mut consensus_heads = Vec::with_capacity(ENSEMBLE_HEADS);

        for head_idx in 0..ENSEMBLE_HEADS {
            let mut mult = vec![0.0_f32; examples.len()];
            if head_idx == 0 {
                mult.fill(1.0);
            } else {
                for _ in 0..examples.len() {
                    let pick = rng.gen_range(0..examples.len());
                    mult[pick] += 1.0;
                }
            }
            let vhead = fit_single_multi_head(&virt_specs, &examples, &mult);

            // Unscale virtual consensus weights by BLOCK_NORM_SCALE.
            let u_core: Vec<f32> = vhead.weights_by_index[0]
                .iter()
                .map(|&w| w * BLOCK_NORM_SCALE)
                .collect();
            let u_shell: Vec<f32> = if has_shell {
                vhead.weights_by_index[1]
                    .iter()
                    .map(|&w| w * BLOCK_NORM_SCALE)
                    .collect()
            } else {
                Vec::new()
            };

            // Empirical mean core & shell logits across projected training images.
            let mut sum_core = 0.0_f64;
            let mut sum_shell = 0.0_f64;
            for (zc, zs) in projected_cache.values() {
                sum_core += dot(&u_core, zc) as f64;
                if has_shell {
                    sum_shell += dot(&u_shell, zs) as f64;
                }
            }
            let denom = projected_cache.len().max(1) as f64;
            let core_baseline = (sum_core / denom) as f32;
            let shell_baseline = if has_shell {
                (sum_shell / denom) as f32
            } else {
                0.0
            };

            consensus_heads.push(ConsensusHeadState {
                spectral_lossless: false,
                u_core: u_core.clone(),
                u_shell: u_shell.clone(),
                u_spoke_resids: Vec::new(),
                core_baseline,
                shell_baseline,
                spoke_resid_baselines: Vec::new(),
            });

            // Fold consensus weights analytically back into native Pan index slots.
            let mut native_weights: Vec<Vec<f32>> = active_specs
                .iter()
                .map(|s| vec![0.0_f32; s.dim])
                .collect();
            let mut native_pb: Vec<Option<f32>> = vec![None; active_specs.len()];
            let mut native_baselines = vec![0.0_f32; active_specs.len()];
            let mut native_bias = vhead.bias;

            // Track shell slice offset across multiple CoreAndShell spokes if ever configured.
            let mut shell_offset = 0_usize;
            for sp in &ws.spokes {
                let sp_shell_slice = if sp.shell_dim > 0 {
                    let sl = &u_shell[shell_offset..(shell_offset + sp.shell_dim).min(u_shell.len())];
                    shell_offset += sp.shell_dim;
                    sl
                } else {
                    &[]
                };
                let (w_nat, b_off) = sp.fold_into_native(&u_core, sp_shell_slice);
                if let Some(orig_m) = active_specs.iter().position(|s| s.index == sp.index) {
                    native_weights[orig_m] = w_nat;
                    native_bias += b_off;
                }
            }

            // Copy and fold non-spoke specs (color-light, pose-depth, buffalo-l, face-affect).
            for (k, &orig_m) in non_spoke_orig_indices.iter().enumerate() {
                let vm = non_spoke_offset + k;
                let spec = &active_specs[orig_m];
                let mut w_m = vhead.weights_by_index[vm].clone();
                let mut pb_m = vhead.present_bias_by_index[vm];
                if let Some((ref mean, ref inv_std)) = norm_stats[vm] {
                    let mut offset = 0.0_f64;
                    for j in 0..spec.dim {
                        let scaled_w = w_m[j] * inv_std[j];
                        w_m[j] = scaled_w;
                        offset -= (scaled_w as f64) * (mean[j] as f64);
                    }
                    if spec.optional {
                        pb_m = Some(pb_m.unwrap_or(0.0) + offset as f32);
                    } else {
                        native_bias += offset as f32;
                    }
                } else {
                    for w_j in &mut w_m {
                        *w_j *= BLOCK_NORM_SCALE;
                    }
                }
                native_weights[orig_m] = w_m;
                native_pb[orig_m] = pb_m;
            }

            // Compute empirical native baseline logits for per-channel attribution.
            for (m, spec) in active_specs.iter().enumerate() {
                let mut sum_raw = 0.0_f64;
                if let Some(map) = vectors_by_index.get(&spec.index) {
                    let pb_m = native_pb[m].unwrap_or(0.0);
                    for &iri in trial_iris {
                        if let Some(v) = map.get(iri) {
                            if v.len() == spec.dim {
                                sum_raw += (dot(&native_weights[m], v) + pb_m) as f64;
                            }
                        }
                    }
                }
                native_baselines[m] = if !trial_iris.is_empty() {
                    (sum_raw / (trial_iris.len() as f64)) as f32
                } else {
                    0.0
                };
            }

            folded_heads.push(MultiIndexLinearHead {
                weights_by_index: native_weights,
                present_bias_by_index: native_pb,
                baseline_logit_by_index: native_baselines,
                bias: native_bias,
            });
        }

        let (cv_accuracy, cv_pairs) = compute_5fold_cv_accuracy(&virt_specs, &examples);

        Some(Self {
            index_specs: active_specs.to_vec(),
            heads: folded_heads,
            scaling_version: CONSENSUS_SCALING_VERSION.to_string(),
            cv_accuracy,
            cv_pairs,
            consensus: Some(ws),
            consensus_heads,
        })
    }

    /// Fit a 5-head ensemble in lossless natural-spectrum orthogonal coordinates
    /// (`M_core ⊕ S_sem ⊕ S_vis ⊕ deterministic`) with structured group-ridge
    /// regularization `(core_l2_lambda, residual_l2_lambda)`, folding weights
    /// analytically back into native Pan index coordinates with zero information loss.
    #[allow(clippy::too_many_arguments)]
    fn fit_spectral_consensus_probe(
        active_specs: &[ProbeIndexSpec],
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        trials: &[TrialRecord],
        trial_iris: &HashSet<&str>,
        now: DateTime<FixedOffset>,
        use_latency_weight: bool,
        core_l2_lambda: f32,
        residual_l2_lambda: f32,
        ws: Arc<ConsensusWorkspace>,
    ) -> Option<Self> {
        let spoke_names: HashSet<&str> = ws.spoke_index_set().into_iter().collect();
        let m_spokes = ws.spokes.len();

        // Virtual specs: [M_core, spoke_resid_0, ..., spoke_resid_{M-1}, ...non-spoke specs]
        let mut virt_specs: Vec<ProbeIndexSpec> = Vec::new();
        virt_specs.push(ProbeIndexSpec {
            index: CONSENSUS_CORE_VIRTUAL_INDEX.into(),
            dim: ws.core_dim,
            l2_lambda: core_l2_lambda,
            optional: false,
            raw: false,
        });
        for (si, sp) in ws.spokes.iter().enumerate() {
            virt_specs.push(ProbeIndexSpec {
                index: format!("{CONSENSUS_RESID_VIRTUAL_PREFIX}{si}"),
                dim: sp.native_dim,
                l2_lambda: residual_l2_lambda,
                optional: false,
                raw: false,
            });
        }
        let non_spoke_offset = virt_specs.len();
        let mut non_spoke_orig_indices: Vec<usize> = Vec::new();
        for (orig_m, spec) in active_specs.iter().enumerate() {
            if !spoke_names.contains(spec.index.as_str()) {
                non_spoke_orig_indices.push(orig_m);
                virt_specs.push(spec.clone());
            }
        }

        // Compute per-dimension (mean, inv_std) for raw non-spoke specs.
        let mut norm_stats: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; virt_specs.len()];
        for (vm, spec) in virt_specs.iter().enumerate().skip(non_spoke_offset) {
            if !spec.raw {
                continue;
            }
            let mut mean = vec![0.0_f64; spec.dim];
            let mut m2 = vec![0.0_f64; spec.dim];
            let mut count = 0_usize;
            if let Some(map) = vectors_by_index.get(&spec.index) {
                for &iri in trial_iris {
                    if let Some(v) = map.get(iri) {
                        if v.len() == spec.dim {
                            count += 1;
                            let n = count as f64;
                            for j in 0..spec.dim {
                                let x = v[j] as f64;
                                let delta = x - mean[j];
                                mean[j] += delta / n;
                                m2[j] += delta * (x - mean[j]);
                            }
                        }
                    }
                }
            }
            let mean_f32: Vec<f32> = mean.iter().map(|&m| m as f32).collect();
            let block_factor = BLOCK_NORM_SCALE / (spec.dim.max(1) as f32).sqrt();
            let inv_std_f32: Vec<f32> = if count >= 2 {
                m2.iter()
                    .map(|&s| {
                        let std = (s / (count as f64)).sqrt();
                        if std > 1e-6 {
                            ((1.0 / std) as f32) * block_factor
                        } else {
                            0.0_f32
                        }
                    })
                    .collect()
            } else {
                vec![0.0_f32; spec.dim]
            };
            norm_stats[vm] = Some((mean_f32, inv_std_f32));
        }

        // Pre-project every unique trial image into lossless spectral coordinates once.
        let mut projected_cache: HashMap<&str, (Vec<f32>, Vec<Vec<f32>>)> =
            HashMap::with_capacity(trial_iris.len());
        for &iri in trial_iris {
            let mut sp_map = HashMap::with_capacity(m_spokes);
            let mut all_present = true;
            for sp in &ws.spokes {
                if let Some(v) = vectors_by_index
                    .get(&sp.index)
                    .and_then(|m| m.get(iri))
                    .filter(|v| v.len() == sp.native_dim)
                {
                    sp_map.insert(sp.index.as_str(), v.as_slice());
                } else {
                    all_present = false;
                    break;
                }
            }
            if all_present {
                if let Some((uc, resids, _)) = ws.project_spectral_image(&sp_map) {
                    projected_cache.insert(iri, (uc, resids));
                }
            }
        }

        let gather_virtual = |iri: &str| -> Option<Vec<Option<Vec<f32>>>> {
            let (uc, resids) = projected_cache.get(iri)?;
            let mut out = Vec::with_capacity(virt_specs.len());
            out.push(Some(uc.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
            for r in resids {
                out.push(Some(r.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
            }
            for (vm, spec) in virt_specs.iter().enumerate().skip(non_spoke_offset) {
                let maybe_v = vectors_by_index
                    .get(&spec.index)
                    .and_then(|map| map.get(iri))
                    .filter(|v| v.len() == spec.dim);
                match maybe_v {
                    Some(v) => {
                        if let Some((ref mean, ref inv_std)) = norm_stats[vm] {
                            let mut z = Vec::with_capacity(spec.dim);
                            for j in 0..spec.dim {
                                z.push((v[j] - mean[j]) * inv_std[j]);
                            }
                            out.push(Some(z));
                        } else {
                            out.push(Some(v.iter().map(|&x| x * BLOCK_NORM_SCALE).collect()));
                        }
                    }
                    None => {
                        if spec.optional {
                            out.push(None);
                        } else {
                            return None;
                        }
                    }
                }
            }
            Some(out)
        };

        let mut examples: Vec<MultiTrainingExample> = Vec::new();
        for t in trials {
            if t.is_afk {
                continue;
            }
            let age_days = (now - t.created_date).num_seconds().max(0) as f64 / 86_400.0;
            let lat_w = if use_latency_weight {
                latency_margin_weight(t.decision_milliseconds)
            } else {
                1.0
            };
            let weight = (temporal_sample_weight(age_days, None, 21.0, 7.0, 0.5) * lat_w) as f32;
            if weight < 1e-4 {
                continue;
            }
            match (t.trial_format, t.trial_outcome) {
                (TrialFormat::Solo, TrialOutcome::Liked | TrialOutcome::Disliked) => {
                    if let Some(c) = t.candidates.first() {
                        if let Some(vecs) = gather_virtual(&c.image_id) {
                            examples.push(MultiTrainingExample::Solo {
                                vecs,
                                liked: t.trial_outcome == TrialOutcome::Liked,
                                weight,
                            });
                        }
                    }
                }
                (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::Selected) => {
                    if let Some(win_iri) = &t.winner_id {
                        let mut cands = Vec::with_capacity(t.candidates.len());
                        let mut win_idx = None;
                        for c in &t.candidates {
                            if let Some(vecs) = gather_virtual(&c.image_id) {
                                if &c.image_id == win_iri {
                                    win_idx = Some(cands.len());
                                }
                                cands.push(vecs);
                            }
                        }
                        if let Some(wi) = win_idx {
                            if cands.len() >= 2 {
                                examples.push(MultiTrainingExample::Slate {
                                    candidates: cands,
                                    winner_idx: wi,
                                    weight,
                                });
                            }
                        }
                    }
                }
                (
                    TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad,
                    TrialOutcome::None | TrialOutcome::All,
                ) => {
                    let liked = t.trial_outcome == TrialOutcome::All;
                    for c in &t.candidates {
                        if let Some(vecs) = gather_virtual(&c.image_id) {
                            examples.push(MultiTrainingExample::Solo {
                                vecs,
                                liked,
                                weight: weight * 0.5,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        if examples.len() < 3 {
            return None;
        }

        let mut rng = StdRng::seed_from_u64(0x5055_4E43_5455_4D01 ^ (examples.len() as u64));
        let mut folded_heads = Vec::with_capacity(ENSEMBLE_HEADS);
        let mut consensus_heads = Vec::with_capacity(ENSEMBLE_HEADS);

        for head_idx in 0..ENSEMBLE_HEADS {
            let mut mult = vec![0.0_f32; examples.len()];
            if head_idx == 0 {
                mult.fill(1.0);
            } else {
                for _ in 0..examples.len() {
                    let pick = rng.gen_range(0..examples.len());
                    mult[pick] += 1.0;
                }
            }
            let vhead = fit_single_multi_head(&virt_specs, &examples, &mult);

            let u_core: Vec<f32> = vhead.weights_by_index[0]
                .iter()
                .map(|&w| w * BLOCK_NORM_SCALE)
                .collect();
            let mut u_spoke_resids: Vec<Vec<f32>> = Vec::with_capacity(m_spokes);
            for si in 0..m_spokes {
                u_spoke_resids.push(
                    vhead.weights_by_index[1 + si]
                        .iter()
                        .map(|&w| w * BLOCK_NORM_SCALE)
                        .collect(),
                );
            }

            let mut sum_core = 0.0_f64;
            let mut sum_resids = vec![0.0_f64; m_spokes];
            for (uc, resids) in projected_cache.values() {
                sum_core += dot(&u_core, uc) as f64;
                for si in 0..m_spokes {
                    sum_resids[si] += dot(&u_spoke_resids[si], &resids[si]) as f64;
                }
            }
            let denom = projected_cache.len().max(1) as f64;
            let core_baseline = (sum_core / denom) as f32;
            let spoke_resid_baselines: Vec<f32> =
                sum_resids.iter().map(|&s| (s / denom) as f32).collect();

            let resid_slices: Vec<&[f32]> = u_spoke_resids.iter().map(|v| v.as_slice()).collect();
            let (folded_spoke_w, spoke_bias_off) =
                ws.fold_spectral_weights(&u_core, &resid_slices);

            consensus_heads.push(ConsensusHeadState {
                spectral_lossless: true,
                u_core,
                u_shell: Vec::new(),
                u_spoke_resids,
                core_baseline,
                shell_baseline: 0.0,
                spoke_resid_baselines,
            });

            let mut native_weights: Vec<Vec<f32>> = active_specs
                .iter()
                .map(|s| vec![0.0_f32; s.dim])
                .collect();
            let mut native_pb: Vec<Option<f32>> = vec![None; active_specs.len()];
            let mut native_baselines = vec![0.0_f32; active_specs.len()];
            let mut native_bias = vhead.bias + spoke_bias_off;

            for (si, sp) in ws.spokes.iter().enumerate() {
                if let Some(orig_m) = active_specs.iter().position(|s| s.index == sp.index) {
                    native_weights[orig_m] = folded_spoke_w[si].clone();
                }
            }

            for (k, &orig_m) in non_spoke_orig_indices.iter().enumerate() {
                let vm = non_spoke_offset + k;
                let spec = &active_specs[orig_m];
                let mut w_m = vhead.weights_by_index[vm].clone();
                let mut pb_m = vhead.present_bias_by_index[vm];
                if let Some((ref mean, ref inv_std)) = norm_stats[vm] {
                    let mut offset = 0.0_f64;
                    for j in 0..spec.dim {
                        let scaled_w = w_m[j] * inv_std[j];
                        w_m[j] = scaled_w;
                        offset -= (scaled_w as f64) * (mean[j] as f64);
                    }
                    if spec.optional {
                        pb_m = Some(pb_m.unwrap_or(0.0) + offset as f32);
                    } else {
                        native_bias += offset as f32;
                    }
                } else {
                    for w_j in &mut w_m {
                        *w_j *= BLOCK_NORM_SCALE;
                    }
                }
                native_weights[orig_m] = w_m;
                native_pb[orig_m] = pb_m;
            }

            for (m, spec) in active_specs.iter().enumerate() {
                let mut sum_raw = 0.0_f64;
                if let Some(map) = vectors_by_index.get(&spec.index) {
                    let pb_m = native_pb[m].unwrap_or(0.0);
                    for &iri in trial_iris {
                        if let Some(v) = map.get(iri) {
                            if v.len() == spec.dim {
                                sum_raw += (dot(&native_weights[m], v) + pb_m) as f64;
                            }
                        }
                    }
                }
                native_baselines[m] = if !trial_iris.is_empty() {
                    (sum_raw / (trial_iris.len() as f64)) as f32
                } else {
                    0.0
                };
            }

            folded_heads.push(MultiIndexLinearHead {
                weights_by_index: native_weights,
                present_bias_by_index: native_pb,
                baseline_logit_by_index: native_baselines,
                bias: native_bias,
            });
        }

        let (cv_accuracy, cv_pairs) = compute_5fold_cv_accuracy(&virt_specs, &examples);

        Some(Self {
            index_specs: active_specs.to_vec(),
            heads: folded_heads,
            scaling_version: CONSENSUS_V2_SCALING_VERSION.to_string(),
            cv_accuracy,
            cv_pairs,
            consensus: Some(ws),
            consensus_heads,
        })
    }

    #[cfg(test)]
    pub fn fit_from_vectors(
        index_name: &str,
        dim: usize,
        vectors: &HashMap<String, Vec<f32>>,
        trials: &[TrialRecord],
        now: DateTime<FixedOffset>,
    ) -> Option<Self> {
        let mut map = HashMap::new();
        map.insert(index_name.to_string(), vectors.clone());
        Self::fit_multi_index(
            &[ProbeIndexSpec {
                index: index_name.to_string(),
                dim,
                l2_lambda: DEFAULT_L2_LAMBDA,
                optional: false,
                raw: false,
            }],
            &map,
            trials,
            now,
        )
    }

    #[cfg(test)]
    pub fn score_multi_vectors(
        &self,
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        iris: &[String],
    ) -> HashMap<String, ImageScore> {
        let h_count = self.heads.len().max(1) as f64;
        let mut out = HashMap::with_capacity(iris.len());
        for iri in iris {
            let mut per_idx: Vec<Option<&Vec<f32>>> = Vec::with_capacity(self.index_specs.len());
            let mut ok = true;
            for spec in &self.index_specs {
                if let Some(v) = vectors_by_index.get(&spec.index).and_then(|m| m.get(iri)) {
                    per_idx.push(Some(v));
                } else if spec.optional {
                    per_idx.push(None);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let probs: Vec<f64> = self
                .heads
                .iter()
                .map(|h| {
                    let mut u = h.bias;
                    for (m, maybe_v) in per_idx.iter().enumerate() {
                        if let Some(v) = maybe_v {
                            u += dot(&h.weights_by_index[m], v);
                            if let Some(pb) = h.present_bias_by_index[m] {
                                u += pb;
                            }
                        }
                    }
                    sigmoid(u as f64)
                })
                .collect();
            let mean_p = probs.iter().sum::<f64>() / h_count;
            let var_p = probs.iter().map(|p| (p - mean_p).powi(2)).sum::<f64>() / h_count;
            let std_p = var_p.sqrt();
            out.insert(
                iri.clone(),
                ImageScore {
                    global_score: mean_p,
                    store_percentile: mean_p,
                    uncertainty: uncertainty_from_mean_std(mean_p, std_p),
                },
            );
        }
        out
    }
    /// Decompose one image (or a winner-vs-loser pair) into exact additive per-channel
    /// log-odds across all active indexes in this probe.
    pub fn attribute_pair(
        &self,
        axis: &str,
        image_id: &str,
        compare_id: Option<&str>,
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
    ) -> Option<ImageAttribution> {
        let gather = |iri: &str| -> Option<Vec<Option<&Vec<f32>>>> {
            let mut out = Vec::with_capacity(self.index_specs.len());
            for spec in &self.index_specs {
                match vectors_by_index
                    .get(&spec.index)
                    .and_then(|m| m.get(iri))
                    .filter(|v| v.len() == spec.dim)
                {
                    Some(v) => out.push(Some(v)),
                    None if spec.optional => out.push(None),
                    None => return None,
                }
            }
            Some(out)
        };

        let img_vecs = gather(image_id)?;
        let cmp_vecs = match compare_id {
            Some(cid) => Some(gather(cid)?),
            None => None,
        };

        let h_len = self.heads.len().max(1);
        let h_f = h_len as f64;
        let m_len = self.index_specs.len();

        let eval_heads = |vecs: &[Option<&Vec<f32>>]| -> (f64, f64, Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let mut raw_by_m = vec![Vec::with_capacity(h_len); m_len];
            let mut cen_by_m = vec![Vec::with_capacity(h_len); m_len];
            let mut tot_logits = Vec::with_capacity(h_len);
            let mut tot_probs = Vec::with_capacity(h_len);

            for h in &self.heads {
                let mut u = h.bias as f64;
                for (m, maybe_v) in vecs.iter().enumerate() {
                    let raw = match maybe_v {
                        Some(v) => {
                            let mut term = dot(&h.weights_by_index[m], v) as f64;
                            if let Some(pb) = h.present_bias_by_index[m] {
                                term += pb as f64;
                            }
                            term
                        }
                        None => 0.0,
                    };
                    let cen = if maybe_v.is_some() {
                        raw - (h.baseline_logit_by_index[m] as f64)
                    } else {
                        -(h.baseline_logit_by_index[m] as f64)
                    };
                    raw_by_m[m].push(raw);
                    cen_by_m[m].push(cen);
                    u += raw;
                }
                tot_logits.push(u);
                tot_probs.push(sigmoid(u));
            }
            let mean_u = tot_logits.iter().sum::<f64>() / h_f;
            let mean_p = tot_probs.iter().sum::<f64>() / h_f;
            (mean_p, mean_u, raw_by_m, cen_by_m)
        };

        let (mean_score, mean_logit, raw_a, cen_a) = eval_heads(&img_vecs);
        let cmp_eval = cmp_vecs.as_ref().map(|cv| eval_heads(cv));
        let base_bias = self.heads.iter().map(|h| h.bias as f64).sum::<f64>() / h_f;

        let mut raw_means = Vec::with_capacity(m_len);
        let mut cen_means = Vec::with_capacity(m_len);
        let mut head_stds = Vec::with_capacity(m_len);
        let mut cmp_cen_means = Vec::with_capacity(m_len);
        let mut deltas = Vec::with_capacity(m_len);

        for m in 0..m_len {
            let rm = raw_a[m].iter().sum::<f64>() / h_f;
            let cm = cen_a[m].iter().sum::<f64>() / h_f;
            let var = raw_a[m].iter().map(|x| (x - rm).powi(2)).sum::<f64>() / h_f;
            raw_means.push(rm);
            cen_means.push(cm);
            head_stds.push(var.sqrt());

            if let Some((_, _, ref raw_b, ref cen_b)) = cmp_eval {
                let rmb = raw_b[m].iter().sum::<f64>() / h_f;
                let cmb = cen_b[m].iter().sum::<f64>() / h_f;
                cmp_cen_means.push(Some(cmb));
                deltas.push(Some(rm - rmb));
            } else {
                cmp_cen_means.push(None);
                deltas.push(None);
            }
        }

        let pos_denom: f64 = if cmp_eval.is_some() {
            deltas
                .iter()
                .filter_map(|d| *d)
                .map(|d| d.max(0.0))
                .sum::<f64>()
        } else {
            cen_means.iter().map(|c| c.max(0.0)).sum::<f64>()
        };

        let mut channels = Vec::with_capacity(m_len);
        let mut best_driver: Option<(f64, String)> = None;

        for (m, spec) in self.index_specs.iter().enumerate() {
            let slug = channel_slug_for_index(&spec.index);
            let driver_val = deltas[m].unwrap_or(cen_means[m]);
            let pos_share = if pos_denom > 1e-9 {
                driver_val.max(0.0) / pos_denom
            } else {
                0.0
            };
            if best_driver.as_ref().is_none_or(|(b, _)| driver_val > *b) {
                best_driver = Some((driver_val, slug.clone()));
            }
            channels.push(ChannelBreakdown {
                channel: slug,
                index: spec.index.clone(),
                present: img_vecs[m].is_some(),
                compare_present: cmp_vecs.as_ref().map(|cv| cv[m].is_some()),
                centered_logit: (cen_means[m] * 10000.0).round() / 10000.0,
                raw_logit: (raw_means[m] * 10000.0).round() / 10000.0,
                head_std: (head_stds[m] * 10000.0).round() / 10000.0,
                compare_centered_logit: cmp_cen_means[m].map(|v| (v * 10000.0).round() / 10000.0),
                delta_logit: deltas[m].map(|v| (v * 10000.0).round() / 10000.0),
                positive_share: (pos_share * 10000.0).round() / 10000.0,
            });
        }

        let (compare_mean_score, compare_mean_logit, delta_logit) = match cmp_eval {
            Some((cp, cu, _, _)) => (
                Some((cp * 10000.0).round() / 10000.0),
                Some((cu * 10000.0).round() / 10000.0),
                Some(((mean_logit - cu) * 10000.0).round() / 10000.0),
            ),
            None => (None, None, None),
        };

        // Compute Studium (M_core), Semantic Residual (S_sem), Visual Craft Shell (S_vis),
        // Identity, and Perceiver Horizon p(x).
        let round4 = |v: f64| (v * 10000.0).round() / 10000.0;
        let eval_consensus = |vecs: &[Option<&Vec<f32>>]| -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
            let Some(ref ws) = self.consensus else {
                return (None, None, None, None);
            };
            if self.consensus_heads.is_empty() {
                return (None, None, None, None);
            }
            let mut sp_map = HashMap::with_capacity(ws.spokes.len());
            for (m, spec) in self.index_specs.iter().enumerate() {
                if let Some(v) = vecs[m] {
                    sp_map.insert(spec.index.as_str(), v.as_slice());
                }
            }
            let ch_f = self.consensus_heads.len() as f64;
            if self.consensus_heads[0].spectral_lossless {
                let Some((uc, resids, p_hor)) = ws.project_spectral_image(&sp_map) else {
                    return (None, None, None, None);
                };
                let core_cen = self
                    .consensus_heads
                    .iter()
                    .map(|ch| (dot(&ch.u_core, &uc) - ch.core_baseline) as f64)
                    .sum::<f64>()
                    / ch_f;
                let mut sem_cen = 0.0_f64;
                let mut vis_cen = 0.0_f64;
                let mut has_sem = false;
                for (si, sp) in ws.spokes.iter().enumerate() {
                    let r_cen = self
                        .consensus_heads
                        .iter()
                        .map(|ch| {
                            (dot(&ch.u_spoke_resids[si], &resids[si])
                                - ch.spoke_resid_baselines[si]) as f64
                        })
                        .sum::<f64>()
                        / ch_f;
                    match sp.role {
                        crate::consensus::SpokeRole::CoreAndShell => vis_cen += r_cen,
                        crate::consensus::SpokeRole::Core => {
                            has_sem = true;
                            sem_cen += r_cen;
                        }
                    }
                }
                return (
                    Some(core_cen),
                    has_sem.then_some(sem_cen),
                    Some(vis_cen),
                    Some(p_hor),
                );
            }
            let Some((zc, zs, p_hor)) = ws.project_image(&sp_map) else {
                return (None, None, None, None);
            };
            let core_cen = self
                .consensus_heads
                .iter()
                .map(|ch| (dot(&ch.u_core, &zc) - ch.core_baseline) as f64)
                .sum::<f64>()
                / ch_f;
            let shell_cen = if ws.shell_dim > 0 {
                self.consensus_heads
                    .iter()
                    .map(|ch| (dot(&ch.u_shell, &zs) - ch.shell_baseline) as f64)
                    .sum::<f64>()
                    / ch_f
            } else {
                0.0
            };
            (Some(core_cen), None, Some(shell_cen), Some(p_hor))
        };

        let (core_a, sem_res_a, shell_res_a, horizon_a) = eval_consensus(&img_vecs);
        let (core_b, sem_res_b, shell_res_b, horizon_b) = match cmp_vecs.as_ref() {
            Some(cv) => eval_consensus(cv),
            None => (None, None, None, None),
        };

        let mut det_craft_a = 0.0_f64;
        let mut det_craft_b = 0.0_f64;
        let mut has_det_craft = false;
        let mut id_a: Option<f64> = None;
        let mut id_b: Option<f64> = None;
        for (m, spec) in self.index_specs.iter().enumerate() {
            match channel_slug_for_index(&spec.index).as_str() {
                "light-color" | "pose-framing" | "expression" => {
                    has_det_craft = true;
                    det_craft_a += cen_means[m];
                    if let Some(cb) = cmp_cen_means[m] {
                        det_craft_b += cb;
                    }
                }
                "identity" => {
                    id_a = Some(round4(cen_means[m]));
                    id_b = cmp_cen_means[m].map(round4);
                }
                _ => {}
            }
        }

        let visual_craft_shell_logit = match (shell_res_a, has_det_craft) {
            (Some(sr), _) => Some(round4(sr + det_craft_a)),
            (None, true) => Some(round4(det_craft_a)),
            (None, false) => None,
        };
        let compare_visual_craft_shell_logit = if cmp_vecs.is_some() {
            match (shell_res_b, has_det_craft) {
                (Some(sr), _) => Some(round4(sr + det_craft_b)),
                (None, true) => Some(round4(det_craft_b)),
                (None, false) => None,
            }
        } else {
            None
        };

        Some(ImageAttribution {
            axis: axis.to_string(),
            image_id: image_id.to_string(),
            compare_image_id: compare_id.map(String::from),
            mean_score: round4(mean_score),
            compare_mean_score,
            mean_logit: round4(mean_logit),
            compare_mean_logit,
            delta_logit,
            base_bias: round4(base_bias),
            dominant_channel: best_driver.map(|(_, s)| s),
            core_studium_logit: core_a.map(round4),
            compare_core_studium_logit: core_b.map(round4),
            semantic_residual_logit: sem_res_a.map(round4),
            compare_semantic_residual_logit: sem_res_b.map(round4),
            visual_craft_shell_logit,
            compare_visual_craft_shell_logit,
            identity_logit: id_a,
            compare_identity_logit: id_b,
            perceiver_horizon_p: horizon_a.map(round4),
            compare_perceiver_horizon_p: horizon_b.map(round4),
            channels,
        })
    }
}

fn fit_single_multi_head(
    specs: &[ProbeIndexSpec],
    examples: &[MultiTrainingExample],
    mult: &[f32],
) -> MultiIndexLinearHead {
    let n_idx = specs.len();
    let mut w: Vec<Vec<f32>> = specs.iter().map(|s| vec![0.0_f32; s.dim]).collect();
    let mut pb: Vec<f32> = vec![0.0_f32; n_idx];
    let mut b = 0.0_f32;

    let total_w: f32 = examples
        .iter()
        .zip(mult.iter())
        .map(|(ex, &m)| {
            let ew = match ex {
                MultiTrainingExample::Solo { weight, .. }
                | MultiTrainingExample::Slate { weight, .. } => *weight,
            };
            ew * m
        })
        .sum::<f32>()
        .max(1.0);

    let mut grad_w: Vec<Vec<f32>> = specs.iter().map(|s| vec![0.0_f32; s.dim]).collect();
    let mut grad_pb: Vec<f32> = vec![0.0_f32; n_idx];

    for epoch in 0..TRAIN_EPOCHS {
        for gw in &mut grad_w {
            gw.fill(0.0);
        }
        grad_pb.fill(0.0);
        let mut grad_b = 0.0_f32;

        for (ex, &m) in examples.iter().zip(mult.iter()) {
            if m <= 0.0 {
                continue;
            }
            match ex {
                MultiTrainingExample::Solo { vecs, liked, weight } => {
                    let mut u = b;
                    for k in 0..n_idx {
                        if let Some(ref v) = vecs[k] {
                            u += dot(&w[k], v);
                            if specs[k].optional {
                                u += pb[k];
                            }
                        }
                    }
                    let p = sigmoid(u as f64) as f32;
                    let y = if *liked { 1.0_f32 } else { 0.0_f32 };
                    let coeff = (y - p) * (*weight) * m;
                    for k in 0..n_idx {
                        if let Some(ref v) = vecs[k] {
                            for (gw, &x) in grad_w[k].iter_mut().zip(v.iter()) {
                                *gw += coeff * x;
                            }
                            if specs[k].optional {
                                grad_pb[k] += coeff;
                            }
                        }
                    }
                    grad_b += coeff;
                }
                MultiTrainingExample::Slate {
                    candidates,
                    winner_idx,
                    weight,
                } => {
                    let utils: Vec<f64> = candidates
                        .iter()
                        .map(|c_vecs| {
                            let mut u = b;
                            for k in 0..n_idx {
                                if let Some(ref v) = c_vecs[k] {
                                    u += dot(&w[k], v);
                                    if specs[k].optional {
                                        u += pb[k];
                                    }
                                }
                            }
                            u as f64
                        })
                        .collect();
                    let pl_grads = plackett_luce_grad_wrt_utilities(&utils, *winner_idx);
                    for (c_vecs, g) in candidates.iter().zip(pl_grads.into_iter()) {
                        let coeff = (g as f32) * (*weight) * m;
                        for k in 0..n_idx {
                            if let Some(ref v) = c_vecs[k] {
                                for (gw, &x) in grad_w[k].iter_mut().zip(v.iter()) {
                                    *gw += coeff * x;
                                }
                                if specs[k].optional {
                                    grad_pb[k] += coeff;
                                }
                            }
                        }
                    }
                }
            }
        }

        let active_n = mult.iter().filter(|&&m| m > 0.0).count().max(1);
        let size_factor = (250.0 / (active_n.max(25) as f32)).sqrt().clamp(1.0, 2.5);
        let step = TRAIN_LR / (1.0 + 0.04 * epoch as f32);
        for k in 0..n_idx {
            let lambda = specs[k].l2_lambda * size_factor;
            for i in 0..specs[k].dim {
                let g = grad_w[k][i] / total_w - lambda * w[k][i];
                w[k][i] += step * g;
            }
            if specs[k].optional {
                let g_pb = grad_pb[k] / total_w - lambda * pb[k];
                pb[k] += step * g_pb;
            }
        }
        b += step * (grad_b / total_w);
    }

    let present_bias_by_index = specs
        .iter()
        .enumerate()
        .map(|(k, s)| s.optional.then_some(pb[k]))
        .collect();

    MultiIndexLinearHead {
        weights_by_index: w,
        present_bias_by_index,
        baseline_logit_by_index: vec![0.0_f32; n_idx],
        bias: b,
    }
}

/// Evaluate deterministic 5-fold cross-validated pairwise duel accuracy on held-out
/// `Slate` trials so `/axes` and `/status` report an honest unseen reliability score.
fn compute_5fold_cv_accuracy(
    specs: &[ProbeIndexSpec],
    examples: &[MultiTrainingExample],
) -> (Option<f64>, usize) {
    let slate_count = examples
        .iter()
        .filter(|ex| matches!(ex, MultiTrainingExample::Slate { .. }))
        .count();
    if slate_count < CV_FOLDS || examples.len() < CV_FOLDS {
        return (None, 0);
    }

    let n = examples.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(0x5055_4E43_5F43_5601 ^ (n as u64));
    order.shuffle(&mut rng);
    let mut fold_of = vec![0_usize; n];
    for (rank, &idx) in order.iter().enumerate() {
        fold_of[idx] = rank % CV_FOLDS;
    }

    let mut correct = 0.0_f64;
    let mut total_pairs = 0_usize;
    let n_idx = specs.len();

    for fold in 0..CV_FOLDS {
        let mult: Vec<f32> = fold_of
            .iter()
            .map(|&f| if f == fold { 0.0_f32 } else { 1.0_f32 })
            .collect();
        if !mult.iter().any(|&m| m > 0.0) {
            continue;
        }
        let head = fit_single_multi_head(specs, examples, &mult);
        for (i, ex) in examples.iter().enumerate() {
            if fold_of[i] != fold {
                continue;
            }
            if let MultiTrainingExample::Slate {
                candidates,
                winner_idx,
                ..
            } = ex
            {
                let eval_cand = |c_vecs: &[Option<Vec<f32>>]| -> f32 {
                    let mut u = head.bias;
                    for k in 0..n_idx {
                        if let Some(ref v) = c_vecs[k] {
                            u += dot(&head.weights_by_index[k], v);
                            if let Some(pb) = head.present_bias_by_index[k] {
                                u += pb;
                            }
                        }
                    }
                    u
                };
                let win_u = eval_cand(&candidates[*winner_idx]);
                for (c_idx, c_vecs) in candidates.iter().enumerate() {
                    if c_idx == *winner_idx {
                        continue;
                    }
                    let lose_u = eval_cand(c_vecs);
                    total_pairs += 1;
                    if win_u > lose_u {
                        correct += 1.0;
                    } else if (win_u - lose_u).abs() <= 1e-7 {
                        correct += 0.5;
                    }
                }
            }
        }
    }

    if total_pairs == 0 {
        (None, 0)
    } else {
        let acc = ((correct / (total_pairs as f64)) * 10000.0).round() / 10000.0;
        (Some(acc), total_pairs)
    }
}

/// Assemble `limit` active-learning slates (`solo`, `duel`, `trio`, or `quad`)
/// from a Pan-scored `Shortlist`:
///   - Warm-start (`!has_model`): balanced `"explore"` slates from `random`.
///   - Trained (`has_model`): 60% `gray-zone`, 20% `confirm` (`top`), 20% `explore` (`random`),
///     deduplicated via MMR (`gamma = 0.4`) with cosine distance floor (`> 0.04`)
///     inside every multi-image slate.
pub fn sample_queue_from_shortlist(
    shortlist: &Shortlist,
    judged_iris: &HashSet<String>,
    format: TrialFormat,
    limit: usize,
    has_model: bool,
) -> Vec<QueueSlate> {
    let k = format.expected_candidates();
    let limit = limit.clamp(1, 100);

    let mut items: Vec<ShortlistCandidate> = Vec::new();
    let mut iri_to_idx: HashMap<String, usize> = HashMap::new();
    let mut push_item = |c: &ShortlistCandidate| -> usize {
        if let Some(&idx) = iri_to_idx.get(&c.image_iri) {
            return idx;
        }
        let idx = items.len();
        iri_to_idx.insert(c.image_iri.clone(), idx);
        items.push(c.clone());
        idx
    };

    const SKIP_NEIGHBOR_SIM_THRESHOLD: f64 = 0.72;
    const SKIP_NEIGHBOR_DAMP_WEIGHT: f64 = 2.0;

    let mut gray_pool: Vec<(usize, f64)> = Vec::new();
    for c in &shortlist.gray_zone {
        let idx = push_item(c);
        if !judged_iris.contains(&c.image_iri) {
            let mut eff_unc = c.uncertainty;
            if !shortlist.skipped_vectors.is_empty() {
                if let Some(v) = shortlist.vectors.get(&c.image_iri) {
                    let max_skip_sim = shortlist
                        .skipped_vectors
                        .iter()
                        .map(|sv| dot(v, sv) as f64)
                        .fold(0.0_f64, f64::max);
                    if max_skip_sim > SKIP_NEIGHBOR_SIM_THRESHOLD {
                        eff_unc -= SKIP_NEIGHBOR_DAMP_WEIGHT
                            * (max_skip_sim - SKIP_NEIGHBOR_SIM_THRESHOLD);
                    }
                }
            }
            gray_pool.push((idx, eff_unc));
        }
    }

    let mut confirm_pool: Vec<(usize, f64)> = Vec::new();
    for c in &shortlist.top {
        let idx = push_item(c);
        if !judged_iris.contains(&c.image_iri) {
            confirm_pool.push((idx, c.mean));
        }
    }

    let mut explore_pool: Vec<usize> = Vec::new();
    for c in &shortlist.random {
        let idx = push_item(c);
        if !judged_iris.contains(&c.image_iri) {
            explore_pool.push(idx);
        }
    }

    if items.len() < k {
        return Vec::new();
    }

    if explore_pool.len() < k {
        explore_pool = (0..items.len()).collect();
    }

    let mut rng = rand::thread_rng();
    gray_pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    confirm_pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    explore_pool.shuffle(&mut rng);

    let (n_gray, n_confirm, n_explore) = if !has_model {
        (0, 0, limit)
    } else if limit == 1 {
        let roll: u32 = rng.gen_range(0..100);
        if roll < 60 {
            (1, 0, 0)
        } else if roll < 80 {
            (0, 1, 0)
        } else {
            (0, 0, 1)
        }
    } else {
        let ng = (limit * 60 + 50) / 100;
        let nc = (limit * 20 + 50) / 100;
        let ne = limit.saturating_sub(ng + nc);
        (ng, nc, ne)
    };

    let mut used_in_batch: HashSet<usize> = HashSet::new();
    let mut selected_anchor_vecs: Vec<Vec<f32>> = Vec::new();
    let mut slates = Vec::with_capacity(limit);

    let build_slate = |strategy: SamplingStrategy,
                           primary_candidates: &[(usize, f64)],
                           fallback: &[usize],
                           used: &mut HashSet<usize>,
                           anchors: &mut Vec<Vec<f32>>,
                           rng: &mut rand::rngs::ThreadRng|
     -> Option<QueueSlate> {
        let mut chosen_idxs: Vec<usize> = Vec::with_capacity(k);
        let mut chosen_vecs: Vec<Vec<f32>> = Vec::with_capacity(k);

        let mut best_anchor: Option<(usize, Option<Vec<f32>>, f64)> = None;
        for &(idx, base_score) in primary_candidates.iter().take(64) {
            if used.contains(&idx) {
                continue;
            }
            if let Some(v) = shortlist.vectors.get(&items[idx].image_iri) {
                let max_sim = anchors
                    .iter()
                    .map(|a| dot(v, a) as f64)
                    .fold(0.0_f64, f64::max);
                let mmr = base_score - MMR_GAMMA * max_sim;
                if best_anchor.as_ref().is_none_or(|b| mmr > b.2) {
                    best_anchor = Some((idx, Some(v.clone()), mmr));
                }
            } else if best_anchor.as_ref().is_none_or(|b| base_score > b.2) {
                best_anchor = Some((idx, None, base_score));
            }
        }

        if let Some((idx, v_opt, _)) = best_anchor {
            used.insert(idx);
            chosen_idxs.push(idx);
            if let Some(v) = v_opt {
                chosen_vecs.push(v.clone());
                anchors.push(v);
            }
        }

        let candidate_iter = primary_candidates
            .iter()
            .map(|&(i, _)| i)
            .chain(fallback.iter().copied());

        for idx in candidate_iter {
            if chosen_idxs.len() >= k {
                break;
            }
            if used.contains(&idx) || chosen_idxs.contains(&idx) {
                continue;
            }
            if let Some(v) = shortlist.vectors.get(&items[idx].image_iri) {
                let too_close = chosen_vecs
                    .iter()
                    .any(|cv| (1.0 - dot(cv, v)) < MIN_COSINE_DISTANCE);
                if too_close {
                    continue;
                }
                chosen_vecs.push(v.clone());
            }
            used.insert(idx);
            chosen_idxs.push(idx);
        }

        if chosen_idxs.len() < k {
            for idx in 0..items.len() {
                if chosen_idxs.len() >= k {
                    break;
                }
                if chosen_idxs.contains(&idx) {
                    continue;
                }
                if let Some(v) = shortlist.vectors.get(&items[idx].image_iri) {
                    let is_dup = chosen_vecs
                        .iter()
                        .any(|cv| (1.0 - dot(cv, v)) < HARD_DEDUP_COSINE_DISTANCE);
                    if is_dup {
                        continue;
                    }
                    chosen_vecs.push(v.clone());
                }
                used.insert(idx);
                chosen_idxs.push(idx);
            }
        }
        if chosen_idxs.len() < k {
            return None;
        }

        chosen_idxs.shuffle(rng);
        let candidates: Vec<CandidateSlot> = chosen_idxs
            .into_iter()
            .enumerate()
            .map(|(slot_index, idx)| {
                let it = &items[idx];
                CandidateSlot {
                    image_id: it.image_iri.clone(),
                    slot_index,
                    prior_score: Some(it.mean),
                }
            })
            .collect();

        Some(QueueSlate {
            sampling_strategy: strategy,
            candidates,
        })
    };

    for _ in 0..n_gray {
        if let Some(s) = build_slate(
            SamplingStrategy::GrayZone,
            &gray_pool,
            &explore_pool,
            &mut used_in_batch,
            &mut selected_anchor_vecs,
            &mut rng,
        ) {
            slates.push(s);
        }
    }
    for _ in 0..n_confirm {
        if let Some(s) = build_slate(
            SamplingStrategy::Confirm,
            &confirm_pool,
            &explore_pool,
            &mut used_in_batch,
            &mut selected_anchor_vecs,
            &mut rng,
        ) {
            slates.push(s);
        }
    }
    let explore_ranked: Vec<(usize, f64)> = explore_pool.iter().map(|&i| (i, 0.5)).collect();
    for _ in 0..n_explore {
        if let Some(s) = build_slate(
            SamplingStrategy::Explore,
            &explore_ranked,
            &explore_pool,
            &mut used_in_batch,
            &mut selected_anchor_vecs,
            &mut rng,
        ) {
            slates.push(s);
        }
    }

    slates.shuffle(&mut rng);
    slates
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::now;
    use crate::vectors::l2_normalize_in_place;

    #[test]
    fn probe_generalizes_and_samples_quad_trio_solo_from_shortlist() {
        let mut qwen_vecs: HashMap<String, Vec<f32>> = HashMap::new();
        let mut dino_vecs: HashMap<String, Vec<f32>> = HashMap::new();
        let mut all_iris = Vec::new();
        let mut iris_a = Vec::new();
        let mut iris_b = Vec::new();
        for i in 0..10 {
            let iri = format!("https://subtexture.org/acme/maker/pan/Image/a{i}");
            let mut q = vec![1.0, 0.05 * i as f32, 0.0, 0.0];
            l2_normalize_in_place(&mut q);
            let mut d = vec![0.0, 1.0, 0.05 * i as f32, 0.0, 0.0, 0.0];
            l2_normalize_in_place(&mut d);
            qwen_vecs.insert(iri.clone(), q);
            dino_vecs.insert(iri.clone(), d);
            iris_a.push(iri.clone());
            all_iris.push(iri);
        }
        for i in 0..10 {
            let iri = format!("https://subtexture.org/acme/maker/pan/Image/b{i}");
            let mut q = vec![0.0, 0.0, 1.0, 0.05 * i as f32];
            l2_normalize_in_place(&mut q);
            let mut d = vec![0.0, 0.0, 0.0, 1.0, 0.05 * i as f32, 0.0];
            l2_normalize_in_place(&mut d);
            qwen_vecs.insert(iri.clone(), q);
            dino_vecs.insert(iri.clone(), d);
            iris_b.push(iri.clone());
            all_iris.push(iri);
        }

        let ts = now();
        let mut trials = Vec::new();
        for i in 0..5 {
            trials.push(TrialRecord {
                id: format!("t-like-{i}"),
                axis_id: "punctum".into(),
                run_id: None,
                stimulus_id: None,
                author: "alice".into(),
                trial_format: TrialFormat::Solo,
                trial_outcome: TrialOutcome::Liked,
                candidates: vec![CandidateSlot {
                    image_id: iris_a[i].clone(),
                    slot_index: 0,
                    prior_score: None,
                }],
                winner_id: None,
                sampling_strategy: Some(SamplingStrategy::Explore),
                decision_milliseconds: Some(800),
                is_afk: false,
                created_date: ts,
            });
            trials.push(TrialRecord {
                id: format!("t-dislike-{i}"),
                axis_id: "punctum".into(),
                run_id: None,
                stimulus_id: None,
                author: "alice".into(),
                trial_format: TrialFormat::Solo,
                trial_outcome: TrialOutcome::Disliked,
                candidates: vec![CandidateSlot {
                    image_id: iris_b[i].clone(),
                    slot_index: 0,
                    prior_score: None,
                }],
                winner_id: None,
                sampling_strategy: Some(SamplingStrategy::Explore),
                decision_milliseconds: Some(800),
                is_afk: false,
                created_date: ts,
            });
        }

        // Verify multi-index additive training (4-d qwen + 6-d dino).
        let mut by_idx = HashMap::new();
        by_idx.insert("qwen".to_string(), qwen_vecs.clone());
        by_idx.insert("dino".to_string(), dino_vecs);
        let specs = vec![
            ProbeIndexSpec {
                index: "qwen".to_string(),
                dim: 4,
                l2_lambda: DEFAULT_L2_LAMBDA,
                optional: false,
                raw: false,
            },
            ProbeIndexSpec {
                index: "dino".to_string(),
                dim: 6,
                l2_lambda: DEFAULT_L2_LAMBDA,
                optional: false,
                raw: false,
            },
        ];
        let probe = TrainedProbe::fit_multi_index(&specs, &by_idx, &trials, ts).expect("multi probe fits");
        let (pan_heads, bias) = probe.pan_index_heads_and_bias();
        assert_eq!(pan_heads.len(), 2);
        assert_eq!(pan_heads[0].index, "qwen");
        assert_eq!(pan_heads[0].heads.len(), ENSEMBLE_HEADS);
        assert_eq!(pan_heads[1].index, "dino");
        assert_eq!(bias.len(), ENSEMBLE_HEADS);

        let scores = probe.score_multi_vectors(&by_idx, &all_iris);
        let score_unjudged_a = scores[&iris_a[8]].global_score;
        let score_unjudged_b = scores[&iris_b[8]].global_score;
        assert!(
            score_unjudged_a > score_unjudged_b + 0.15,
            "expected multi-index generalization: A={score_unjudged_a:.3} vs B={score_unjudged_b:.3}"
        );

        let mut shortlist = Shortlist {
            vectors: qwen_vecs,
            ..Default::default()
        };
        for (iri, sc) in &scores {
            let cand = ShortlistCandidate {
                image_iri: iri.clone(),
                mean: sc.global_score,
                std: 0.05,
                percentile: sc.store_percentile,
                uncertainty: sc.uncertainty,
            };
            shortlist.random.push(cand.clone());
            if sc.global_score > 0.6 {
                shortlist.top.push(cand);
            } else {
                shortlist.gray_zone.push(cand);
            }
        }

        let judged: HashSet<String> = trials
            .iter()
            .map(|t| t.candidates[0].image_id.clone())
            .collect();

        let quads = sample_queue_from_shortlist(&shortlist, &judged, TrialFormat::Quad, 2, true);
        assert_eq!(quads.len(), 2);
        for q in &quads {
            assert_eq!(q.candidates.len(), 4);
        }

        let trios = sample_queue_from_shortlist(&shortlist, &judged, TrialFormat::Trio, 2, true);
        assert_eq!(trios.len(), 2);
        for t in &trios {
            assert_eq!(t.candidates.len(), 3);
        }

        let solos = sample_queue_from_shortlist(&shortlist, &HashSet::new(), TrialFormat::Solo, 5, true);
        assert_eq!(solos.len(), 5);
        for s in &solos {
            assert_eq!(s.candidates.len(), 1);
        }
    }

    #[test]
    fn gray_zone_damps_skipped_cluster_neighbors() {
        let mut shortlist = Shortlist::default();
        shortlist.gray_zone.push(ShortlistCandidate {
            image_iri: "https://subtexture.org/demo/store/pan/Image/skipnear".into(),
            mean: 0.50,
            std: 0.25,
            percentile: 0.50,
            uncertainty: 0.99,
        });
        shortlist.gray_zone.push(ShortlistCandidate {
            image_iri: "https://subtexture.org/demo/store/pan/Image/freshone".into(),
            mean: 0.52,
            std: 0.20,
            percentile: 0.52,
            uncertainty: 0.85,
        });
        shortlist.vectors.insert(
            "https://subtexture.org/demo/store/pan/Image/skipnear".into(),
            vec![1.0, 0.0, 0.0, 0.0],
        );
        shortlist.vectors.insert(
            "https://subtexture.org/demo/store/pan/Image/freshone".into(),
            vec![0.0, 1.0, 0.0, 0.0],
        );
        shortlist.skipped_vectors.push(vec![1.0, 0.0, 0.0, 0.0]);

        let slates = sample_queue_from_shortlist(
            &shortlist,
            &HashSet::new(),
            TrialFormat::Solo,
            2,
            true,
        );
        let gray_slate = slates
            .iter()
            .find(|s| s.sampling_strategy == SamplingStrategy::GrayZone)
            .expect("expected a GrayZone slate");
        assert_eq!(
            gray_slate.candidates[0].image_id,
            "https://subtexture.org/demo/store/pan/Image/freshone"
        );
    }

    #[test]
    fn optional_raw_index_standardizes_and_learns_present_bias() {
        let ts = now();
        let mut qwen_vecs = HashMap::new();
        let mut affect_vecs = HashMap::new();
        let mut trials = Vec::new();
        let mut all_iris = Vec::new();

        // 8 images WITH optional raw affect (high feature[0] around +1000 -> liked),
        // 8 images WITHOUT optional raw affect (neutral qwen -> disliked).
        for i in 0..8 {
            let iri_pos = format!("https://subtexture.org/acme/studio/pan/Image/face_{i}");
            let iri_neg = format!("https://subtexture.org/acme/studio/pan/Image/noface_{i}");
            qwen_vecs.insert(iri_pos.clone(), vec![1.0, 0.0, 0.0, 0.0]);
            qwen_vecs.insert(iri_neg.clone(), vec![1.0, 0.0, 0.0, 0.0]);
            // Large unnormalized scale (1000.0 + jitter) to prove raw standardization works.
            affect_vecs.insert(iri_pos.clone(), vec![1000.0 + (i as f32) * 10.0, 50.0]);
            all_iris.push(iri_pos.clone());
            all_iris.push(iri_neg.clone());

            if i < 6 {
                trials.push(TrialRecord {
                    id: format!("https://subtexture.org/acme/judge/punctum/Trial/p{i}"),
                    run_id: Some("https://subtexture.org/acme/judge/punctum/Run/r1".into()),
                    axis_id: "https://subtexture.org/acme/judge/punctum/Axis/punctum".into(),
                    stimulus_id: None,
                    trial_format: TrialFormat::Solo,
                    trial_outcome: TrialOutcome::Liked,
                    winner_id: None,
                    sampling_strategy: Some(SamplingStrategy::Explore),
                    decision_milliseconds: Some(400),
                    is_afk: false,
                    created_date: ts,
                    author: "judge".into(),
                    candidates: vec![CandidateSlot {
                        slot_index: 0,
                        image_id: iri_pos,
                        prior_score: None,
                    }],
                });
                trials.push(TrialRecord {
                    id: format!("https://subtexture.org/acme/judge/punctum/Trial/n{i}"),
                    run_id: Some("https://subtexture.org/acme/judge/punctum/Run/r1".into()),
                    axis_id: "https://subtexture.org/acme/judge/punctum/Axis/punctum".into(),
                    stimulus_id: None,
                    trial_format: TrialFormat::Solo,
                    trial_outcome: TrialOutcome::Disliked,
                    winner_id: None,
                    sampling_strategy: Some(SamplingStrategy::Explore),
                    decision_milliseconds: Some(400),
                    is_afk: false,
                    created_date: ts,
                    author: "judge".into(),
                    candidates: vec![CandidateSlot {
                        slot_index: 0,
                        image_id: iri_neg,
                        prior_score: None,
                    }],
                });
            }
        }

        let mut by_idx = HashMap::new();
        by_idx.insert("qwen".to_string(), qwen_vecs);
        by_idx.insert("face-affect-v1".to_string(), affect_vecs);

        let specs = vec![
            ProbeIndexSpec {
                index: "qwen".to_string(),
                dim: 4,
                l2_lambda: DEFAULT_L2_LAMBDA,
                optional: false,
                raw: false,
            },
            ProbeIndexSpec {
                index: "face-affect-v1".to_string(),
                dim: 2,
                l2_lambda: 0.15,
                optional: true,
                raw: true,
            },
        ];

        let probe = TrainedProbe::fit_multi_index(&specs, &by_idx, &trials, ts)
            .expect("probe with optional raw index fits");
        assert_eq!(probe.scaling_version(), PROBE_SCALING_VERSION);
        let (pan_heads, bias) = probe.pan_index_heads_and_bias();
        assert_eq!(pan_heads.len(), 2);
        assert!(!pan_heads[0].optional);
        assert!(pan_heads[0].present_bias.is_none());
        assert!(pan_heads[1].optional);
        assert_eq!(pan_heads[1].present_bias.as_ref().unwrap().len(), ENSEMBLE_HEADS);
        assert_eq!(bias.len(), ENSEMBLE_HEADS);

        // Held-out image with face_7 must score clearly above held-out noface_7.
        let scores = probe.score_multi_vectors(&by_idx, &all_iris);
        let s_face = scores["https://subtexture.org/acme/studio/pan/Image/face_7"].global_score;
        let s_noface = scores["https://subtexture.org/acme/studio/pan/Image/noface_7"].global_score;
        assert!(
            s_face > s_noface + 0.08,
            "expected optional present_bias separation: face={s_face:.3} vs noface={s_noface:.3}"
        );

        // Per-channel attribution on face_7 vs noface_7 must attribute 100% of delta to `expression`!
        let attr = probe
            .attribute_pair(
                "punctum",
                "https://subtexture.org/acme/studio/pan/Image/face_7",
                Some("https://subtexture.org/acme/studio/pan/Image/noface_7"),
                &by_idx,
            )
            .expect("attribution succeeds");
        assert_eq!(attr.dominant_channel.as_deref(), Some("expression"));
        let sum_raw: f64 = attr.base_bias + attr.channels.iter().map(|c| c.raw_logit).sum::<f64>();
        assert!(
            (sum_raw - attr.mean_logit).abs() < 1e-3,
            "additive raw_logit sum {sum_raw} != mean_logit {}",
            attr.mean_logit
        );
        assert_eq!(attr.channels[0].delta_logit, Some(0.0));
        assert!(attr.channels[1].delta_logit.unwrap() > 0.25);
        assert_eq!(attr.channels[1].positive_share, 1.0);
    }

    #[test]
    fn high_dim_raw_noise_does_not_drown_unit_norm_scene_and_cv_reports_accuracy() {
        let ts = now();
        let scene_dim = 256;
        let raw_noise_dim = 1024;
        let mut rng = StdRng::seed_from_u64(4242);
        let mut scene_vecs = HashMap::new();
        let mut noise_vecs = HashMap::new();
        let mut trials = Vec::new();

        for i in 0..30 {
            let win_iri = format!("https://subtexture.org/acme/maker/pan/Image/win_{i}");
            let lose_iri = format!("https://subtexture.org/acme/maker/pan/Image/lose_{i}");

            let mut sw: Vec<f32> = (0..scene_dim).map(|j| if j < 8 { 1.0 } else { rng.gen_range(-0.15..0.15) }).collect();
            let mut sl: Vec<f32> = (0..scene_dim).map(|j| if j < 8 { -1.0 } else { rng.gen_range(-0.15..0.15) }).collect();
            l2_normalize_in_place(&mut sw);
            l2_normalize_in_place(&mut sl);
            scene_vecs.insert(win_iri.clone(), sw);
            scene_vecs.insert(lose_iri.clone(), sl);

            let nw: Vec<f32> = (0..raw_noise_dim).map(|_| rng.gen_range(-50.0..50.0)).collect();
            let nl: Vec<f32> = (0..raw_noise_dim).map(|_| rng.gen_range(-50.0..50.0)).collect();
            noise_vecs.insert(win_iri.clone(), nw);
            noise_vecs.insert(lose_iri.clone(), nl);

            trials.push(TrialRecord {
                id: format!("duel-{i}"),
                axis_id: "punctum".into(),
                run_id: None,
                stimulus_id: None,
                author: "judge".into(),
                trial_format: TrialFormat::Duel,
                trial_outcome: TrialOutcome::Selected,
                candidates: vec![
                    CandidateSlot {
                        image_id: win_iri.clone(),
                        slot_index: 0,
                        prior_score: None,
                    },
                    CandidateSlot {
                        image_id: lose_iri,
                        slot_index: 1,
                        prior_score: None,
                    },
                ],
                winner_id: Some(win_iri),
                sampling_strategy: Some(SamplingStrategy::GrayZone),
                decision_milliseconds: Some(950),
                is_afk: false,
                created_date: ts,
            });
        }

        let mut by_idx = HashMap::new();
        by_idx.insert("qwen3-vl-embedding-2b".to_string(), scene_vecs);
        by_idx.insert("face-affect-v1".to_string(), noise_vecs);
        let specs = vec![
            ProbeIndexSpec {
                index: "qwen3-vl-embedding-2b".into(),
                dim: scene_dim,
                l2_lambda: 0.08,
                optional: false,
                raw: false,
            },
            ProbeIndexSpec {
                index: "face-affect-v1".into(),
                dim: raw_noise_dim,
                l2_lambda: 0.20,
                optional: true,
                raw: true,
            },
        ];

        let probe = TrainedProbe::fit_multi_index(&specs, &by_idx, &trials, ts).expect("probe fits");
        assert_eq!(probe.scaling_version(), PROBE_SCALING_VERSION);
        assert_eq!(probe.cv_pairs(), 30);
        let cv = probe.cv_accuracy().expect("5-fold CV computed");
        assert!(
            cv >= 0.85,
            "expected balanced probe to generalize cleanly despite 1024-d raw noise, got cv={cv}"
        );

        let attr = probe
            .attribute_pair(
                "punctum",
                "https://subtexture.org/acme/maker/pan/Image/win_29",
                Some("https://subtexture.org/acme/maker/pan/Image/lose_29"),
                &by_idx,
            )
            .expect("attribution");
        assert_eq!(attr.dominant_channel.as_deref(), Some("scene"));
    }

    #[test]
    fn consensus_folded_probe_trains_attributes_studium_craft_and_horizon() {
        use crate::consensus::{ConsensusConfig, ConsensusSpokeSpec, SpokeRole};
        use nalgebra::DMatrix;

        let ts = DateTime::parse_from_rfc3339("2026-12-01T12:00:00Z").unwrap();
        let mut rng = StdRng::seed_from_u64(0xC05E_5051);
        let n_pairs = 40;
        let d_lat = 6;
        let d_a = 18;
        let d_b = 24;

        let mut rand_ortho = |rows: usize, cols: usize| -> DMatrix<f64> {
            let mut m = DMatrix::zeros(rows, cols);
            for r in 0..rows {
                for c in 0..cols {
                    m[(r, c)] = rng.gen_range(-1.0..1.0);
                }
            }
            m.qr().q()
        };
        let qa = rand_ortho(d_a, d_lat);
        let qb_full = rand_ortho(d_b, d_lat + 4);
        let qb_core = qb_full.columns(0, d_lat).into_owned();
        let qb_craft = qb_full.columns(d_lat, 4).into_owned();

        let unit = |v: Vec<f32>| -> Vec<f32> {
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            v.into_iter().map(|x| x / n).collect()
        };

        let mut vecs_a = HashMap::new();
        let mut vecs_b = HashMap::new();
        let mut vecs_color = HashMap::new();
        let mut vecs_id = HashMap::new();
        let mut trials = Vec::new();

        for i in 0..n_pairs {
            let win_iri = format!("https://subtexture.org/acme/studio/pan/Image/cw_{i:02}");
            let lose_iri = format!("https://subtexture.org/acme/studio/pan/Image/cl_{i:02}");

            for (is_win, iri) in [(true, &win_iri), (false, &lose_iri)] {
                let sign = if is_win { 1.0 } else { -1.0 };
                let mut z = DMatrix::<f64>::zeros(d_lat, 1);
                z[(0, 0)] = sign * 0.9 + rng.gen_range(-0.15..0.15);
                for c in 1..d_lat {
                    z[(c, 0)] = rng.gen_range(-0.7..0.7);
                }
                let mut craft = DMatrix::<f64>::zeros(4, 1);
                craft[(0, 0)] = sign * 0.7 + rng.gen_range(-0.15..0.15);
                for c in 1..4 {
                    craft[(c, 0)] = rng.gen_range(-0.4..0.4);
                }
                let va_m = &qa * &z;
                let vb_m = &qb_core * &z + &qb_craft * &craft;
                let va: Vec<f32> = (0..d_a)
                    .map(|r| (va_m[(r, 0)] + rng.gen_range(-0.02..0.02)) as f32)
                    .collect();
                let vb: Vec<f32> = (0..d_b)
                    .map(|r| (vb_m[(r, 0)] + rng.gen_range(-0.02..0.02)) as f32)
                    .collect();
                vecs_a.insert(iri.clone(), unit(va));
                vecs_b.insert(iri.clone(), unit(vb));
                vecs_color.insert(iri.clone(), vec![(sign * 0.8) as f32, rng.gen_range(-0.2..0.2)]);
                vecs_id.insert(iri.clone(), vec![rng.gen_range(-0.5..0.5), rng.gen_range(-0.5..0.5)]);
            }

            trials.push(TrialRecord {
                id: format!("https://subtexture.org/acme/judge/punctum/Trial/ct_{i:02}"),
                run_id: None,
                axis_id: "punctum".into(),
                stimulus_id: None,
                author: "judge".into(),
                trial_format: TrialFormat::Duel,
                trial_outcome: TrialOutcome::Selected,
                candidates: vec![
                    CandidateSlot {
                        slot_index: 0,
                        image_id: win_iri.clone(),
                        prior_score: None,
                    },
                    CandidateSlot {
                        slot_index: 1,
                        image_id: lose_iri,
                        prior_score: None,
                    },
                ],
                winner_id: Some(win_iri),
                sampling_strategy: Some(SamplingStrategy::GrayZone),
                decision_milliseconds: Some(1_800 + (i as i64) * 50),
                is_afk: false,
                created_date: ts,
            });
        }

        let mut by_idx = HashMap::new();
        by_idx.insert("qwen3-vl-embedding-2b".into(), vecs_a);
        by_idx.insert("dinov3-vith16plus-s512-clsmean".into(), vecs_b);
        by_idx.insert("color-light-craft-v1".into(), vecs_color);
        by_idx.insert("buffalo-l-primary-v1".into(), vecs_id);

        let specs = vec![
            ProbeIndexSpec {
                index: "qwen3-vl-embedding-2b".into(),
                dim: d_a,
                l2_lambda: 0.08,
                optional: false,
                raw: false,
            },
            ProbeIndexSpec {
                index: "dinov3-vith16plus-s512-clsmean".into(),
                dim: d_b,
                l2_lambda: 0.08,
                optional: false,
                raw: false,
            },
            ProbeIndexSpec {
                index: "color-light-craft-v1".into(),
                dim: 2,
                l2_lambda: 0.15,
                optional: true,
                raw: true,
            },
            ProbeIndexSpec {
                index: "buffalo-l-primary-v1".into(),
                dim: 2,
                l2_lambda: 0.15,
                optional: true,
                raw: true,
            },
        ];

        let cfg = ConsensusConfig {
            enabled: true,
            spectral_lossless: false,
            core_dim: d_lat,
            shell_dino_residual_dim: 4,
            min_anchors: 32,
            target_anchors: 200,
            rotation_null_draws: 200,
            latency_weighting: true,
            spokes: vec![
                ConsensusSpokeSpec {
                    name: "qwen3-vl".into(),
                    index: "qwen3-vl-embedding-2b".into(),
                    family: "qwen3-vl".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
                ConsensusSpokeSpec {
                    name: "dinov3".into(),
                    index: "dinov3-vith16plus-s512-clsmean".into(),
                    family: "dinov3".into(),
                    role: SpokeRole::CoreAndShell,
                    optional: false,
                },
            ],
            ..ConsensusConfig::default()
        };

        let mut cfg_v2 = cfg.clone();
        cfg_v2.spectral_lossless = true;
        let probe_v2 = TrainedProbe::fit_multi_index_with_consensus(
            &specs,
            &by_idx,
            &trials,
            ts,
            Some(&cfg_v2),
        )
        .expect("spectral v2 probe fits");
        assert_eq!(probe_v2.scaling_version(), CONSENSUS_V2_SCALING_VERSION);
        assert!(probe_v2.cv_accuracy().unwrap_or(0.0) >= 0.90);
        let attr_v2 = probe_v2
            .attribute_pair(
                "punctum",
                "https://subtexture.org/acme/studio/pan/Image/cw_00",
                Some("https://subtexture.org/acme/studio/pan/Image/cl_00"),
                &by_idx,
            )
            .expect("v2 attribution");
        assert!(attr_v2.core_studium_logit.is_some());
        assert!(attr_v2.semantic_residual_logit.is_some());
        assert!(attr_v2.visual_craft_shell_logit.is_some());
        let sum_delta = (attr_v2.core_studium_logit.unwrap()
            - attr_v2.compare_core_studium_logit.unwrap())
            + (attr_v2.semantic_residual_logit.unwrap()
                - attr_v2.compare_semantic_residual_logit.unwrap())
            + (attr_v2.visual_craft_shell_logit.unwrap()
                - attr_v2.compare_visual_craft_shell_logit.unwrap())
            + (attr_v2.identity_logit.unwrap() - attr_v2.compare_identity_logit.unwrap());
        assert!(
            (sum_delta - attr_v2.delta_logit.unwrap()).abs() < 5e-3,
            "4-way v2 attribution must sum to delta_logit: sum={sum_delta} delta={:?}",
            attr_v2.delta_logit
        );

        let probe = TrainedProbe::fit_multi_index_with_consensus(
            &specs,
            &by_idx,
            &trials,
            ts,
            Some(&cfg),
        )
        .expect("consensus probe fits");
        assert_eq!(probe.scaling_version(), CONSENSUS_SCALING_VERSION);
        let diag = probe.consensus_diagnostics().expect("consensus diagnostics");
        assert!(diag.active);
        assert!(diag.holdout_cosine > 0.75, "holdout={}", diag.holdout_cosine);
        assert!(diag.rotation_null_p < 0.01, "p_rot={}", diag.rotation_null_p);
        assert!(probe.cv_accuracy().unwrap_or(0.0) >= 0.90);

        // Exported Pan weights must keep native index dimensions (zero disk/API changes).
        let (pan_heads, biases) = probe.pan_index_heads_and_bias();
        assert_eq!(pan_heads.len(), 4);
        assert_eq!(pan_heads[0].heads[0].len(), d_a);
        assert_eq!(pan_heads[1].heads[0].len(), d_b);
        assert_eq!(biases.len(), ENSEMBLE_HEADS);

        // Attribution must decompose into Studium (M_core), Craft Shell (S_vis), Identity, and Horizon p(x).
        let attr = probe
            .attribute_pair(
                "punctum",
                "https://subtexture.org/acme/studio/pan/Image/cw_00",
                Some("https://subtexture.org/acme/studio/pan/Image/cl_00"),
                &by_idx,
            )
            .expect("consensus attribution");
        let studium = attr.core_studium_logit.expect("coreStudiumLogit");
        let craft = attr.visual_craft_shell_logit.expect("visualCraftShellLogit");
        let cmp_studium = attr.compare_core_studium_logit.expect("compareCoreStudiumLogit");
        let cmp_craft = attr.compare_visual_craft_shell_logit.expect("compareVisualCraftShellLogit");
        let horizon = attr.perceiver_horizon_p.expect("perceiverHorizonP");
        assert!(attr.identity_logit.is_some());
        assert!(studium > cmp_studium, "winner studium {studium} > loser {cmp_studium}");
        assert!(craft > cmp_craft, "winner craft {craft} > loser {cmp_craft}");
        assert!(horizon > 0.0 && horizon < 1.0, "horizon p(x) in (0,1): {horizon}");
    }
}
