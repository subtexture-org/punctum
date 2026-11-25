//! Generalizing preference probe & active 60/20/20 + MMR queue sampler.
//!
//! Architecture:
//!   - **5-head bootstrap ensemble of L2-regularized linear probes** trained on
//!     the vectors of images appearing in a judge's trials (fetched via `pand`
//!     `POST /pan/{org}/{store}/vectors`), using unified **Solo Bernoulli +
//!     Duel/Trio/Quad Plackett-Luce** losses with 21-day exponential temporal decay.
//!   - **In-place Pan scoring:** `TrainedProbe::heads_and_bias()` hands the 5
//!     weight vectors + biases to `pand` `POST /pan/{org}/{store}/score`, which
//!     scores every non-rejected image in-place and returns `top`, `gray_zone`,
//!     and `random` slices (plus optional `all` scores for `SERVICE punctum:score`).
//!   - **Active Queue (`sample_queue_from_shortlist`):** 60% `gray-zone`,
//!     20% `confirm`, 20% `explore` — deduplicated via MMR (`gamma = 0.4`) with
//!     a cosine distance floor (`> 0.04`) inside every `duel`/`trio`/`quad` slate
//!     using only the ~256 shortlist vectors.

use crate::model::{
    binary_entropy_normalized, plackett_luce_grad_wrt_utilities, sigmoid, temporal_sample_weight,
    CandidateSlot, SamplingStrategy, TrialFormat, TrialOutcome, TrialRecord,
};
#[cfg(test)]
use crate::model::ImageScore;
use chrono::{DateTime, FixedOffset};
use rand::seq::SliceRandom;
use rand::Rng;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

const ENSEMBLE_HEADS: usize = 5;
const L2_LAMBDA: f32 = 0.08;
const TRAIN_EPOCHS: usize = 45;
const TRAIN_LR: f32 = 0.25;
const MMR_GAMMA: f64 = 0.4;
const MIN_COSINE_DISTANCE: f32 = 0.04;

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
struct LinearHead {
    weights: Vec<f32>,
    bias: f32,
}

#[derive(Clone, Debug)]
pub struct TrainedProbe {
    dim: usize,
    heads: Vec<LinearHead>,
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
}

pub fn uncertainty_from_mean_std(mean: f64, std: f64) -> f64 {
    let entropy = binary_entropy_normalized(mean);
    (0.65 * entropy + 0.35 * (std * 4.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

enum TrainingExample {
    Solo {
        vec: Vec<f32>,
        liked: bool,
        weight: f32,
    },
    Slate {
        vecs: Vec<Vec<f32>>,
        winner_idx: usize,
        weight: f32,
    },
}

impl TrainedProbe {
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn heads_and_bias(&self) -> (Vec<Vec<f32>>, Vec<f32>) {
        let heads = self.heads.iter().map(|h| h.weights.clone()).collect();
        let bias = self.heads.iter().map(|h| h.bias).collect();
        (heads, bias)
    }

    /// Fit a 5-head bootstrap ensemble probe from `trials` using only the vectors
    /// of images appearing in those trials. Returns `None` if fewer than 3 usable
    /// examples exist.
    pub fn fit_from_vectors(
        dim: usize,
        vectors: &HashMap<String, Vec<f32>>,
        trials: &[TrialRecord],
        now: DateTime<FixedOffset>,
    ) -> Option<Self> {
        if dim == 0 || vectors.is_empty() {
            return None;
        }
        let mut examples: Vec<TrainingExample> = Vec::new();

        for t in trials {
            if t.is_afk {
                continue;
            }
            let age_days = (now - t.created_date).num_seconds().max(0) as f64 / 86_400.0;
            let weight = temporal_sample_weight(age_days, None, 21.0, 7.0, 0.5) as f32;
            if weight < 1e-4 {
                continue;
            }
            match (t.trial_format, t.trial_outcome) {
                (TrialFormat::Solo, TrialOutcome::Liked | TrialOutcome::Disliked) => {
                    if let Some(c) = t.candidates.first() {
                        if let Some(v) = vectors.get(&c.image_id) {
                            if v.len() == dim {
                                examples.push(TrainingExample::Solo {
                                    vec: v.clone(),
                                    liked: t.trial_outcome == TrialOutcome::Liked,
                                    weight,
                                });
                            }
                        }
                    }
                }
                (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::Selected) => {
                    if let Some(win_iri) = &t.winner_id {
                        let mut vecs = Vec::with_capacity(t.candidates.len());
                        let mut win_idx = None;
                        for c in &t.candidates {
                            if let Some(v) = vectors.get(&c.image_id) {
                                if v.len() == dim {
                                    if &c.image_id == win_iri {
                                        win_idx = Some(vecs.len());
                                    }
                                    vecs.push(v.clone());
                                }
                            }
                        }
                        if let Some(wi) = win_idx {
                            if vecs.len() >= 2 {
                                examples.push(TrainingExample::Slate {
                                    vecs,
                                    winner_idx: wi,
                                    weight,
                                });
                            }
                        }
                    }
                }
                (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::None) => {
                    for c in &t.candidates {
                        if let Some(v) = vectors.get(&c.image_id) {
                            if v.len() == dim {
                                examples.push(TrainingExample::Solo {
                                    vec: v.clone(),
                                    liked: false,
                                    weight: weight * 0.5,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if examples.len() < 3 {
            return None;
        }

        let mut rng = rand::thread_rng();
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
            heads.push(fit_single_head(dim, &examples, &mult));
        }

        Some(Self { dim, heads })
    }

    #[cfg(test)]
    pub fn score_vectors(&self, vectors: &HashMap<String, Vec<f32>>) -> HashMap<String, ImageScore> {
        let h_count = self.heads.len().max(1) as f64;
        let mut out = HashMap::with_capacity(vectors.len());
        for (iri, vec) in vectors {
            let probs: Vec<f64> = self
                .heads
                .iter()
                .map(|h| sigmoid((dot(&h.weights, vec) + h.bias) as f64))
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
}

fn fit_single_head(dim: usize, examples: &[TrainingExample], mult: &[f32]) -> LinearHead {
    let mut w = vec![0.0_f32; dim];
    let mut b = 0.0_f32;
    let total_w: f32 = examples
        .iter()
        .zip(mult.iter())
        .map(|(ex, &m)| {
            let ew = match ex {
                TrainingExample::Solo { weight, .. } | TrainingExample::Slate { weight, .. } => *weight,
            };
            ew * m
        })
        .sum::<f32>()
        .max(1.0);

    let mut grad_w = vec![0.0_f32; dim];

    for epoch in 0..TRAIN_EPOCHS {
        grad_w.fill(0.0);
        let mut grad_b = 0.0_f32;

        for (ex, &m) in examples.iter().zip(mult.iter()) {
            if m <= 0.0 {
                continue;
            }
            match ex {
                TrainingExample::Solo { vec, liked, weight } => {
                    let u = dot(&w, vec) + b;
                    let p = sigmoid(u as f64) as f32;
                    let y = if *liked { 1.0_f32 } else { 0.0_f32 };
                    let coeff = (y - p) * (*weight) * m;
                    for (gw, &x) in grad_w.iter_mut().zip(vec.iter()) {
                        *gw += coeff * x;
                    }
                    grad_b += coeff;
                }
                TrainingExample::Slate {
                    vecs,
                    winner_idx,
                    weight,
                } => {
                    let utils: Vec<f64> = vecs.iter().map(|v| (dot(&w, v) + b) as f64).collect();
                    let pl_grads = plackett_luce_grad_wrt_utilities(&utils, *winner_idx);
                    for (v, g) in vecs.iter().zip(pl_grads.into_iter()) {
                        let coeff = (g as f32) * (*weight) * m;
                        for (gw, &x) in grad_w.iter_mut().zip(v.iter()) {
                            *gw += coeff * x;
                        }
                    }
                }
            }
        }

        let step = TRAIN_LR / (1.0 + 0.04 * epoch as f32);
        for i in 0..dim {
            let g = grad_w[i] / total_w - L2_LAMBDA * w[i];
            w[i] += step * g;
        }
        b += step * (grad_b / total_w);
    }

    LinearHead { weights: w, bias: b }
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

    // Deduplicate all candidates by image_iri and build a unified index table.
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

    let mut gray_pool: Vec<(usize, f64)> = Vec::new();
    for c in &shortlist.gray_zone {
        let idx = push_item(c);
        if !judged_iris.contains(&c.image_iri) {
            gray_pool.push((idx, c.uncertainty));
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

    // Fallback pool if all random items were judged.
    if explore_pool.len() < k {
        explore_pool = (0..items.len()).collect();
    }

    let mut rng = rand::thread_rng();
    gray_pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    confirm_pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    explore_pool.shuffle(&mut rng);

    let n_gray = if has_model { (limit * 60 + 50) / 100 } else { 0 };
    let n_confirm = if has_model { (limit * 20 + 50) / 100 } else { 0 };
    let n_explore = limit.saturating_sub(n_gray + n_confirm);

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

        // Pick anchor via MMR over top-64 ranked candidates in this stratum.
        let mut best_anchor: Option<(usize, Vec<f32>, f64)> = None;
        for &(idx, base_score) in primary_candidates.iter().take(64) {
            if used.contains(&idx) {
                continue;
            }
            let Some(v) = shortlist.vectors.get(&items[idx].image_iri) else {
                continue;
            };
            let max_sim = anchors
                .iter()
                .map(|a| dot(v, a) as f64)
                .fold(0.0_f64, f64::max);
            let mmr = base_score - MMR_GAMMA * max_sim;
            if best_anchor.as_ref().is_none_or(|b| mmr > b.2) {
                best_anchor = Some((idx, v.clone(), mmr));
            }
        }

        if let Some((idx, v, _)) = best_anchor {
            used.insert(idx);
            chosen_idxs.push(idx);
            chosen_vecs.push(v.clone());
            anchors.push(v);
        }

        // Fill remaining slots honoring cosine distance floor (> 0.04) so seed-twins
        // are not identical on screen.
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
            let Some(v) = shortlist.vectors.get(&items[idx].image_iri) else {
                continue;
            };
            let too_close = chosen_vecs
                .iter()
                .any(|cv| (1.0 - dot(cv, v)) < MIN_COSINE_DISTANCE);
            if too_close {
                continue;
            }
            used.insert(idx);
            chosen_idxs.push(idx);
            chosen_vecs.push(v.clone());
        }

        // Fallback if strict cosine floor ran dry.
        if chosen_idxs.len() < k {
            for idx in 0..items.len() {
                if chosen_idxs.len() >= k {
                    break;
                }
                if chosen_idxs.contains(&idx) {
                    continue;
                }
                used.insert(idx);
                chosen_idxs.push(idx);
            }
        }
        if chosen_idxs.len() < k {
            return None;
        }

        // Randomize slot order (left/middle/right) to eliminate position bias.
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
        let mut vectors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut iris_a = Vec::new();
        let mut iris_b = Vec::new();
        for i in 0..10 {
            let iri = format!("https://repolex.ai/7r1pl3f0rc3/s3lk13/pan/Image/a{i}");
            let mut v = vec![1.0, 0.05 * i as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            l2_normalize_in_place(&mut v);
            vectors.insert(iri.clone(), v);
            iris_a.push(iri);
        }
        for i in 0..10 {
            let iri = format!("https://repolex.ai/7r1pl3f0rc3/s3lk13/pan/Image/b{i}");
            let mut v = vec![0.0, 0.0, 1.0, 0.05 * i as f32, 0.0, 0.0, 0.0, 0.0];
            l2_normalize_in_place(&mut v);
            vectors.insert(iri.clone(), v);
            iris_b.push(iri);
        }

        let ts = now();
        let mut trials = Vec::new();
        for i in 0..5 {
            trials.push(TrialRecord {
                id: format!("t-like-{i}"),
                axis_id: "punctum".into(),
                run_id: None,
                stimulus_id: None,
                author: "goodlux".into(),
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
                author: "goodlux".into(),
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

        let probe = TrainedProbe::fit_from_vectors(8, &vectors, &trials, ts).expect("probe fits");
        let scores = probe.score_vectors(&vectors);

        let score_unjudged_a = scores[&iris_a[8]].global_score;
        let score_unjudged_b = scores[&iris_b[8]].global_score;
        assert!(
            score_unjudged_a > score_unjudged_b + 0.15,
            "expected generalization: A={score_unjudged_a:.3} vs B={score_unjudged_b:.3}"
        );

        let mut shortlist = Shortlist {
            vectors: vectors.clone(),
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
}
