//! Generalizing preference probe & active 60/20/20 + MMR slate sampler.
//!
//! - Trains a 5-head bootstrap-perturbed L2-regularized linear ensemble over
//!   2,048-d `qwen3-vl-embedding-2b` vectors using **unified Solo Bernoulli +
//!   Duel/Quad Plackett-Luce** losses with 21-day exponential temporal decay.
//! - Propagates `globalScore`, within-squaddie `storePercentile`, and epistemic
//!   `uncertainty` across every image in the `VectorPool` (147,604+ images).
//! - Assembles `solo` (1-up), `duel` (2-up), or `quad` (4-up) active slates
//!   with 60% gray-zone / 20% confirm / 20% explore + MMR (gamma = 0.4) and
//!   cosine distance floor (> 0.04) so seed-twins never collide on one screen.

use crate::model::{
    binary_entropy_normalized, plackett_luce_grad_wrt_utilities, sigmoid, temporal_sample_weight,
    CandidateSlot, ImageScore, SamplingStrategy, TrialFormat, TrialOutcome, TrialRecord,
};
use crate::vectors::{dot, VectorPool};
use chrono::{DateTime, FixedOffset};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

const ENSEMBLE_HEADS: usize = 5;
const MIN_COSINE_DISTANCE_IN_SLATE: f32 = 0.04; // dot < 0.96
const MMR_GAMMA: f64 = 0.4;

#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct QueueSlate {
    pub sampling_strategy: SamplingStrategy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stimulus_id: Option<String>,
    pub candidates: Vec<CandidateSlot>,
}

#[derive(Clone, Debug, Serialize, Deserialize, utoipa::ToSchema)]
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
    pub dim: usize,
    heads: Vec<LinearHead>,
    pub trial_count: usize,
}

enum TrainingExample {
    Solo {
        vec: Vec<f32>,
        liked: bool,
        weight: f64,
    },
    Slate {
        vecs: Vec<Vec<f32>>,
        winner_idx: usize,
        weight: f64,
    },
}

impl TrainedProbe {
    /// Fit a 5-head bootstrap L2-regularized linear ensemble over all trials that
    /// resolve into `pool`, applying 21-day half-life temporal decay.
    pub fn fit(
        trials: &[TrialRecord],
        pool: &VectorPool,
        now_dt: DateTime<FixedOffset>,
    ) -> Option<Self> {
        let mut examples = Vec::new();
        for t in trials {
            // Purge any trial containing a rejected (broken/mutant) image so defects
            // never corrupt the aesthetic taste boundary.
            if t.candidates.iter().any(|c| pool.is_rejected(&c.image_id)) {
                continue;
            }
            let age_days = (now_dt - t.created_date).num_seconds().max(0) as f64 / 86_400.0;
            let weight = temporal_sample_weight(age_days, None, 21.0, 7.0, 0.0);
            if weight < 1e-4 {
                continue;
            }
            match (t.trial_format, t.trial_outcome) {
                (TrialFormat::Solo, TrialOutcome::Liked | TrialOutcome::Disliked) => {
                    if let Some(c) = t.candidates.first() {
                        if let Some(v) = pool.get_vector_by_iri(&c.image_id) {
                            examples.push(TrainingExample::Solo {
                                vec: v,
                                liked: t.trial_outcome == TrialOutcome::Liked,
                                weight,
                            });
                        }
                    }
                }
                (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::Selected) => {
                    if let Some(win_iri) = &t.winner_id {
                        let mut vecs = Vec::with_capacity(t.candidates.len());
                        let mut win_idx = None;
                        for (i, c) in t.candidates.iter().enumerate() {
                            if let Some(v) = pool.get_vector_by_iri(&c.image_id) {
                                if &c.image_id == win_iri {
                                    win_idx = Some(vecs.len());
                                }
                                vecs.push(v);
                            } else {
                                let _ = i;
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
                    // Explicit "none pierced" -> soft negative anchor on each candidate.
                    for c in &t.candidates {
                        if let Some(v) = pool.get_vector_by_iri(&c.image_id) {
                            examples.push(TrainingExample::Solo {
                                vec: v,
                                liked: false,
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

        let dim = pool.dim();
        let l2_reg = 0.05_f32;
        let epochs = 40;
        let lr = 0.15_f32;
        let mut heads = Vec::with_capacity(ENSEMBLE_HEADS);

        for h in 0..ENSEMBLE_HEADS {
            let mut rng = rand::rngs::StdRng::seed_from_u64(0x9E37_79B9_7F4A_7C15 ^ (h as u64));
            // Deterministic bootstrap weights for epistemic disagreement across heads.
            let sample_mults: Vec<f64> = (0..examples.len())
                .map(|_| if h == 0 { 1.0 } else { rng.gen_range(0.5_f64..1.5_f64) })
                .collect();

            let mut w = vec![0.0_f32; dim];
            let mut b = 0.0_f32;
            let mut grad_w = vec![0.0_f32; dim];

            for epoch in 0..epochs {
                let step = lr / (1.0 + 0.04 * epoch as f32);
                grad_w.fill(0.0);
                let mut grad_b = 0.0_f32;
                let mut total_w = 0.0_f64;

                for (ex, &mult) in examples.iter().zip(sample_mults.iter()) {
                    match ex {
                        TrainingExample::Solo { vec, liked, weight } => {
                            let ew = weight * mult;
                            total_w += ew;
                            let u = (dot(&w, vec) + b) as f64;
                            let p = sigmoid(u);
                            let y = if *liked { 1.0 } else { 0.0 };
                            let err = ((y - p) * ew) as f32;
                            for (g, &x) in grad_w.iter_mut().zip(vec.iter()) {
                                *g += err * x;
                            }
                            grad_b += err;
                        }
                        TrainingExample::Slate {
                            vecs,
                            winner_idx,
                            weight,
                        } => {
                            let ew = weight * mult;
                            total_w += ew;
                            let utils: Vec<f64> =
                                vecs.iter().map(|v| (dot(&w, v) + b) as f64).collect();
                            let grads = plackett_luce_grad_wrt_utilities(&utils, *winner_idx);
                            for (v, g_u) in vecs.iter().zip(grads.into_iter()) {
                                let coeff = (g_u * ew) as f32;
                                for (g, &x) in grad_w.iter_mut().zip(v.iter()) {
                                    *g += coeff * x;
                                }
                            }
                        }
                    }
                }

                let inv = 1.0 / (total_w.max(1e-6) as f32);
                for (wi, &gi) in w.iter_mut().zip(grad_w.iter()) {
                    *wi += step * (gi * inv - l2_reg * *wi);
                }
                b += step * (grad_b * inv);
            }

            heads.push(LinearHead { weights: w, bias: b });
        }

        Some(Self {
            dim,
            heads,
            trial_count: examples.len(),
        })
    }

    /// Score every image in `pool` using the hydrated `f16` matrix (or direct fallback),
    /// producing `globalScore`, within-squaddie `storePercentile`, and epistemic `uncertainty`.
    pub fn score_pool(&self, pool: &VectorPool) -> HashMap<String, ImageScore> {
        let (_dim, items, _store_indices, _rejected) = pool.snapshot_items();
        let n = items.len();
        if n == 0 || self.heads.is_empty() {
            return HashMap::new();
        }
        let h_count = self.heads.len() as f64;
        let mut head_probs: Vec<Vec<f64>> = Vec::with_capacity(self.heads.len());

        for head in &self.heads {
            if let Some(dots) = pool.dot_all(&head.weights) {
                let probs: Vec<f64> = dots
                    .into_iter()
                    .map(|d| sigmoid((d + head.bias) as f64))
                    .collect();
                head_probs.push(probs);
            } else {
                let mut probs = Vec::with_capacity(n);
                for i in 0..n {
                    let p = pool
                        .get_vector(i)
                        .map(|v| sigmoid((dot(&head.weights, &v) + head.bias) as f64))
                        .unwrap_or(0.5);
                    probs.push(p);
                }
                head_probs.push(probs);
            }
        }

        let mut raw_scores = Vec::with_capacity(n);
        let mut by_store: HashMap<&str, Vec<(usize, f64)>> = HashMap::new();

        for i in 0..n {
            let mut mean_p = 0.0_f64;
            for hp in &head_probs {
                mean_p += hp[i];
            }
            mean_p /= h_count;

            let mut var_p = 0.0_f64;
            for hp in &head_probs {
                let diff = hp[i] - mean_p;
                var_p += diff * diff;
            }
            let std_p = (var_p / h_count).sqrt();
            let entropy = binary_entropy_normalized(mean_p);
            let uncertainty = (0.65 * entropy + 0.35 * (std_p * 4.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);

            raw_scores.push(ImageScore {
                global_score: mean_p,
                store_percentile: mean_p,
                uncertainty,
            });
            by_store
                .entry(items[i].pan_store.as_str())
                .or_default()
                .push((i, mean_p));
        }

        for (_store, mut bucket) in by_store {
            bucket.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            let m = bucket.len();
            for (rank, (idx, _)) in bucket.into_iter().enumerate() {
                raw_scores[idx].store_percentile = if m <= 1 {
                    raw_scores[idx].global_score
                } else {
                    rank as f64 / (m - 1) as f64
                };
            }
        }

        let mut out = HashMap::with_capacity(n);
        for (item, sc) in items.iter().zip(raw_scores.into_iter()) {
            out.insert(item.image_iri.clone(), sc);
        }
        out
    }
}

/// Assemble `limit` active-learning slates (`solo`, `duel`, or `quad`) from `pool`:
///   - Warm-start (`< 5` judged images): balanced cross-store `"explore"` slates.
///   - Trained (`>= 5` judged images): 60% `gray-zone` (`p in [0.38, 0.62]`),
///     20% `confirm` (`p > 0.80`), 20% `explore` — deduplicated via MMR (`gamma = 0.4`)
///     with cosine distance floor (`> 0.04`) inside every `duel`/`quad` slate.
pub fn sample_queue(
    pool: &VectorPool,
    scores: &HashMap<String, ImageScore>,
    judged_iris: &HashSet<String>,
    format: TrialFormat,
    limit: usize,
    pan_store_filter: Option<&str>,
    allowed_set: Option<&HashSet<String>>,
) -> Vec<QueueSlate> {
    let k = format.expected_candidates();
    let limit = limit.clamp(1, 100);
    let (_dim, items, store_indices, rejected) = pool.snapshot_items();
    if items.is_empty() {
        return Vec::new();
    }

    let mut eligible: Vec<usize> = match pan_store_filter {
        Some(slug) => store_indices.get(slug).cloned().unwrap_or_default(),
        None => (0..items.len()).collect(),
    };
    eligible.retain(|&idx| !rejected.contains(&items[idx].image_iri));
    if let Some(set_iris) = allowed_set {
        eligible.retain(|&idx| set_iris.contains(&items[idx].image_iri));
    }
    if eligible.len() < k {
        return Vec::new();
    }

    let mut rng = rand::thread_rng();
    let has_model = judged_iris.len() >= 5 && scores.len() >= 10;

    // Candidate sub-sample cap for O(1) sub-10ms queue assembly even at 250k+ images.
    let working_cap = 4096usize;
    let working: Vec<usize> = if eligible.len() > working_cap {
        eligible.choose_multiple(&mut rng, working_cap).copied().collect()
    } else {
        eligible
    };

    let n_gray = if has_model { (limit * 60 + 50) / 100 } else { 0 };
    let n_confirm = if has_model { (limit * 20 + 50) / 100 } else { 0 };
    let n_explore = limit.saturating_sub(n_gray + n_confirm);

    let mut gray_pool: Vec<(usize, f64)> = Vec::new();
    let mut confirm_pool: Vec<(usize, f64)> = Vec::new();
    let mut explore_pool: Vec<usize> = Vec::new();

    for &idx in &working {
        let iri = &items[idx].image_iri;
        let is_judged = judged_iris.contains(iri);
        if let Some(sc) = scores.get(iri) {
            if !is_judged && sc.global_score >= 0.38 && sc.global_score <= 0.62 {
                gray_pool.push((idx, sc.uncertainty));
            } else if !is_judged && sc.global_score > 0.80 {
                confirm_pool.push((idx, sc.global_score));
            }
        }
        if !is_judged {
            explore_pool.push(idx);
        }
    }
    if explore_pool.len() < k {
        explore_pool = working.clone();
    }

    gray_pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    confirm_pool.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    explore_pool.shuffle(&mut rng);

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
            let Some(v) = pool.get_vector(idx) else { continue };
            let max_sim = anchors
                .iter()
                .map(|a| dot(&v, a) as f64)
                .fold(0.0_f64, f64::max);
            let mmr = base_score - MMR_GAMMA * max_sim;
            if best_anchor.as_ref().is_none_or(|b| mmr > b.2) {
                best_anchor = Some((idx, v, mmr));
            }
        }

        if let Some((idx, v, _)) = best_anchor {
            used.insert(idx);
            chosen_idxs.push(idx);
            chosen_vecs.push(v.clone());
            anchors.push(v);
        }

        // Fill remaining slots (1 for solo -> done; 2 for duel, 4 for quad) honoring
        // cosine distance floor (> 0.04) so seed-twins aren't identical on screen.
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
            let Some(v) = pool.get_vector(idx) else { continue };
            let too_close = chosen_vecs
                .iter()
                .any(|existing| (1.0 - dot(&v, existing)) < MIN_COSINE_DISTANCE_IN_SLATE);
            if too_close {
                continue;
            }
            used.insert(idx);
            chosen_idxs.push(idx);
            chosen_vecs.push(v);
        }

        if chosen_idxs.len() != k {
            return None;
        }
        // Randomize display slot order to eliminate positional bias.
        chosen_idxs.shuffle(rng);
        let candidates = chosen_idxs
            .into_iter()
            .enumerate()
            .map(|(slot_index, idx)| {
                let iri = items[idx].image_iri.clone();
                let prior_score = scores.get(&iri).map(|s| s.global_score);
                CandidateSlot {
                    image_id: iri,
                    slot_index,
                    prior_score,
                }
            })
            .collect();
        Some(QueueSlate {
            sampling_strategy: strategy,
            stimulus_id: None,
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
    let remaining = limit.saturating_sub(slates.len()).max(n_explore);
    let explore_ranked: Vec<(usize, f64)> = explore_pool.iter().map(|&i| (i, 0.5)).collect();
    while slates.len() < limit && slates.len() < n_gray + n_confirm + remaining {
        let Some(s) = build_slate(
            SamplingStrategy::Explore,
            &explore_ranked,
            &explore_pool,
            &mut used_in_batch,
            &mut selected_anchor_vecs,
            &mut rng,
        ) else {
            break;
        };
        slates.push(s);
    }

    slates.shuffle(&mut rng);
    slates
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::now;

    #[test]
    fn probe_generalizes_to_unjudged_neighbors_and_samples_valid_quads() {
        // Synthetic 8-d pool: cluster A (near +e0) is liked, cluster B (near -e0) is disliked.
        let mut entries = Vec::new();
        for i in 0..12 {
            let sign = if i < 6 { 1.0_f32 } else { -1.0_f32 };
            let mut v = vec![0.0_f32; 8];
            v[0] = sign;
            v[(i % 7) + 1] = 0.25 * (i as f32 + 1.0);
            let store = if i % 2 == 0 {
                "7r1pl3f0rc3/s3lk13"
            } else {
                "7r1pl3f0rc3/kira"
            };
            entries.push((
                format!("https://repolex.ai/{store}/pan/Image/img-{i:02}"),
                store.into(),
                v,
            ));
        }
        let pool = VectorPool::from_synthetic(entries);

        // Judge only 4 images (2 liked in A, 2 disliked in B), leave the other 8 unjudged.
        let (_, items, _, _) = pool.snapshot_items();
        let mut trials = Vec::new();
        for &(idx, liked) in &[(0usize, true), (1, true), (6, false), (7, false)] {
            let iri = items[idx].image_iri.clone();
            trials.push(TrialRecord {
                id: format!("t-{idx}"),
                axis_id: "punctum".into(),
                run_id: Some("run-1".into()),
                stimulus_id: None,
                author: "goodlux".into(),
                trial_format: TrialFormat::Solo,
                trial_outcome: if liked {
                    TrialOutcome::Liked
                } else {
                    TrialOutcome::Disliked
                },
                candidates: vec![CandidateSlot {
                    image_id: iri.clone(),
                    slot_index: 0,
                    prior_score: Some(0.5),
                }],
                winner_id: liked.then_some(iri),
                sampling_strategy: Some(SamplingStrategy::Explore),
                decision_milliseconds: Some(900),
                is_afk: false,
                created_date: now(),
            });
        }

        let probe = TrainedProbe::fit(&trials, &pool, now()).expect("fit probe");
        let scores = probe.score_pool(&pool);

        // Unjudged neighbor in cluster A (img-02) must outscore unjudged image in cluster B (img-08).
        let score_unjudged_a = scores[&items[2].image_iri].global_score;
        let score_unjudged_b = scores[&items[8].image_iri].global_score;
        assert!(
            score_unjudged_a > score_unjudged_b + 0.15,
            "expected generalization: A={score_unjudged_a:.3} vs B={score_unjudged_b:.3}"
        );

        let judged: HashSet<String> = trials
            .iter()
            .map(|t| t.candidates[0].image_id.clone())
            .collect();
        let quads = sample_queue(&pool, &scores, &judged, TrialFormat::Quad, 2, None, None);
        assert_eq!(quads.len(), 2);
        for q in &quads {
            assert_eq!(q.candidates.len(), 4);
        }

        let trios = sample_queue(&pool, &scores, &judged, TrialFormat::Trio, 2, None, None);
        assert_eq!(trios.len(), 2);
        for t in &trios {
            assert_eq!(t.candidates.len(), 3);
        }

        // Marking an image rejected immediately excludes it from future slates.
        let banned = items[2].image_iri.clone();
        pool.mark_rejected(&banned);
        let solos = sample_queue(&pool, &scores, &HashSet::new(), TrialFormat::Solo, 20, None, None);
        assert!(
            solos.iter().all(|s| s.candidates[0].image_id != banned),
            "rejected image must never appear in sampled queue"
        );
    }
}
