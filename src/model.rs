//! Core domain types and mathematical primitives for Punctum:
//!   - Plackett-Luce slate probability & gradients (`duel` 2-up, `quad` 4-up)
//!   - Solo Bernoulli threshold probability (`solo` 1-up)
//!   - Two-term temporal sample weighting (rating recency + generation-vintage boost)
//!   - Dual-signal feature combination (`alpha * img_vec + (1 - alpha) * txt_vec`)
//!   - Stratified 60/20/20 + MMR active queue scoring and cluster velocity

use chrono::{DateTime, FixedOffset};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum TrialFormat {
    Solo,
    Duel,
    Trio,
    Quad,
}

impl TrialFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Solo => "solo",
            Self::Duel => "duel",
            Self::Trio => "trio",
            Self::Quad => "quad",
        }
    }

    pub fn expected_candidates(self) -> usize {
        match self {
            Self::Solo => 1,
            Self::Duel => 2,
            Self::Trio => 3,
            Self::Quad => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum TrialOutcome {
    Liked,
    Disliked,
    Selected,
    None,
    All,
    Skipped,
}

impl TrialOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Liked => "liked",
            Self::Disliked => "disliked",
            Self::Selected => "selected",
            Self::None => "none",
            Self::All => "all",
            Self::Skipped => "skipped",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum SamplingStrategy {
    Explore,
    GrayZone,
    NearTwin,
    CrossStore,
    Confirm,
    Retest,
    Experiment,
}

impl SamplingStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explore => "explore",
            Self::GrayZone => "gray-zone",
            Self::NearTwin => "near-twin",
            Self::CrossStore => "cross-store",
            Self::Confirm => "confirm",
            Self::Retest => "retest",
            Self::Experiment => "experiment",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum ContextCondition {
    Human,
    EmbodiedSoul,
    BareSubstrate,
}

impl ContextCondition {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::EmbodiedSoul => "embodied-soul",
            Self::BareSubstrate => "bare-substrate",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct CandidateSlot {
    pub image_id: String,
    pub slot_index: usize,
    #[serde(default)]
    pub prior_score: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct TrialRecord {
    pub id: String,
    pub axis_id: String,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub stimulus_id: Option<String>,
    pub author: String,
    pub trial_format: TrialFormat,
    pub trial_outcome: TrialOutcome,
    pub candidates: Vec<CandidateSlot>,
    #[serde(default)]
    pub winner_id: Option<String>,
    #[serde(default)]
    pub sampling_strategy: Option<SamplingStrategy>,
    #[serde(default)]
    pub decision_milliseconds: Option<i64>,
    pub is_afk: bool,
    pub created_date: DateTime<FixedOffset>,
}

/// Live computed preference score entry for an image IRI, served dynamically via
/// `SERVICE punctum:score` without writing ephemeral float triples into RocksDB.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ImageScore {
    pub global_score: f64,
    pub store_percentile: f64,
    pub uncertainty: f64,
}

impl Default for ImageScore {
    fn default() -> Self {
        Self {
            global_score: 0.5,
            store_percentile: 0.5,
            uncertainty: 1.0,
        }
    }
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Binary Shannon entropy normalized to `[0, 1]`, peaking at `1.0` when `p = 0.5`
/// (the exact gray-zone ridge).
pub fn binary_entropy_normalized(p: f64) -> f64 {
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    -(p * p.ln() + (1.0 - p) * (1.0 - p).ln()) / std::f64::consts::LN_2
}

/// Plackett-Luce choice probabilities across a slate `S` (`duel` k=2 or `quad` k=4).
/// When candidate `winner_idx` wins, gradient wrt `u_j` is `+(1 - P_w)` for the
/// winner and `-P_j` for each unchosen candidate — whose sum equals `-(1 - P_w)`,
/// dividing negative loss automatically in proportion to surprise.
pub fn plackett_luce_probs(utilities: &[f64]) -> Vec<f64> {
    if utilities.is_empty() {
        return Vec::new();
    }
    let max_u = utilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = utilities.iter().map(|&u| (u - max_u).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

pub fn plackett_luce_grad_wrt_utilities(utilities: &[f64], winner_idx: usize) -> Vec<f64> {
    let probs = plackett_luce_probs(utilities);
    probs
        .into_iter()
        .enumerate()
        .map(|(i, p)| if i == winner_idx { 1.0 - p } else { -p })
        .collect()
}

/// Two-term temporal sample weight:
/// `w_i = exp(-lambda_rate * age_days) * (1 + beta * exp(-lambda_gen * |t_rated - t_gen|_days))`
/// Default half-life `tau_rate_days = 21.0`, generation-freshness half-life `tau_gen_days = 7.0`.
pub fn temporal_sample_weight(
    age_days: f64,
    rated_minus_generated_days: Option<f64>,
    tau_rate_days: f64,
    tau_gen_days: f64,
    beta: f64,
) -> f64 {
    let lambda_rate = std::f64::consts::LN_2 / tau_rate_days.max(1e-6);
    let recency = (-lambda_rate * age_days.max(0.0)).exp();
    let gen_boost = match rated_minus_generated_days {
        Some(delta) => {
            let lambda_gen = std::f64::consts::LN_2 / tau_gen_days.max(1e-6);
            1.0 + beta * (-lambda_gen * delta.abs()).exp()
        }
        None => 1.0,
    };
    recency * gen_boost
}

/// Weighted dual-signal normalized vector:
/// `x = Normalize([sqrt(alpha) * l2_norm(img_vec), sqrt(1 - alpha) * l2_norm(txt_vec)])`.
pub fn dual_signal_vector(img_vec: &[f32], txt_vec: &[f32], alpha: f32) -> Vec<f32> {
    let alpha = alpha.clamp(0.0, 1.0);
    let w_img = alpha.sqrt();
    let w_txt = (1.0 - alpha).sqrt();
    let norm_slice = |v: &[f32]| -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        v.iter().map(|x| x / n).collect()
    };
    let a = norm_slice(img_vec);
    let b = norm_slice(txt_vec);
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend(a.into_iter().map(|x| x * w_img));
    out.extend(b.into_iter().map(|x| x * w_txt));
    let total = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in &mut out {
        *x /= total;
    }
    out
}

/// Cluster drift velocity comparing short-window (7d) vs long-window (60d) share:
/// `> +0.25` => `waxing`, `< -0.25` => `waning`, otherwise `steady`.
pub fn cluster_velocity(
    short_mass: f64,
    total_short_mass: f64,
    long_mass: f64,
    total_long_mass: f64,
) -> (f64, &'static str) {
    if total_short_mass <= 1e-12 || total_long_mass <= 1e-12 {
        return (0.0, "steady");
    }
    let short_share = short_mass / total_short_mass;
    let long_share = long_mass / total_long_mass;
    let v = (short_share / (long_share + 1e-9)) - 1.0;
    let trend = if v > 0.25 {
        "waxing"
    } else if v < -0.25 {
        "waning"
    } else {
        "steady"
    };
    (v, trend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plackett_luce_and_temporal_weight() {
        // In a 4-up quad trial, positive winner gradient equals negated sum of loser gradients.
        let utilities = [0.8, 0.7, -0.5, -1.2];
        let grads = plackett_luce_grad_wrt_utilities(&utilities, 0);
        assert!(grads[0] > 0.0);
        assert!(grads[1] < grads[2], "strong runner-up takes larger boundary update than weak filler");
        let sum: f64 = grads.iter().sum();
        assert!(sum.abs() < 1e-12, "sum of Plackett-Luce gradients must be zero, got {sum}");

        // Decay after exactly one 21-day half-life halves the base weight.
        let w0 = temporal_sample_weight(0.0, None, 21.0, 7.0, 0.5);
        let w21 = temporal_sample_weight(21.0, None, 21.0, 7.0, 0.5);
        assert!((w21 / w0 - 0.5).abs() < 1e-9);
    }
}
