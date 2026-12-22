//! Holographic Consensus Space (`M = M_core ⊕ S_vis`) for Punctum.
//!
//! Aligns distinct embedding model families (e.g., `qwen3-vl` and `dinov3`) into a
//! shared `Sim(d_core)` Generalized Procrustes consensus core (`M_core`), extracts
//! an orthogonal visual craft residual shell (`S_vis`) from visual spokes, computes
//! the per-image Perceiver Horizon `p(x) ∈ (0, 1)`, validates cross-spoke alignment
//! with 5-fold holdout + rotation/permutation null draws, and folds consensus probe
//! weights analytically back into native Pan index coordinates with zero extra
//! scoring latency.

use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

const WHITEN_SHRINKAGE: f64 = 1e-3;
const GPA_SWEEPS: usize = 8;
const HORIZON_EPS: f64 = 1e-3;
const SHELL_HORIZON_WEIGHT: f64 = 0.25;
const RSVD_OVERSAMPLE: usize = 20;
const RSVD_POWER_ITERS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpokeRole {
    Core,
    CoreAndShell,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsensusSpokeSpec {
    pub name: String,
    pub index: String,
    pub family: String,
    pub role: SpokeRole,
    #[serde(default)]
    pub optional: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConsensusConfig {
    pub enabled: bool,
    /// When `true`, fit probes in lossless natural-spectrum orthogonal coordinates
    /// (`M_core ⊕ S_sem ⊕ S_vis`) using orthonormal `Q_m = R_m * V_m^T` without
    /// ZCA noise amplification or discarding spoke residuals (`consensus-core-v2`).
    pub spectral_lossless: bool,
    pub core_l2_lambda: f32,
    pub residual_l2_lambda: f32,
    pub core_dim: usize,
    pub shell_dino_residual_dim: usize,
    pub min_anchors: usize,
    pub target_anchors: usize,
    pub rotation_null_draws: usize,
    pub latency_weighting: bool,
    pub spokes: Vec<ConsensusSpokeSpec>,
}

impl Default for ConsensusConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            spectral_lossless: true,
            core_l2_lambda: 0.05,
            residual_l2_lambda: 0.14,
            core_dim: 128,
            shell_dino_residual_dim: 128,
            min_anchors: 32,
            target_anchors: 2500,
            rotation_null_draws: 1000,
            latency_weighting: false,
            spokes: vec![
                ConsensusSpokeSpec {
                    name: "qwen3-vl".into(),
                    index: crate::config::DEFAULT_PRIMARY_INDEX.into(),
                    family: "qwen3-vl".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
                ConsensusSpokeSpec {
                    name: "dinov3".into(),
                    index: crate::config::DEFAULT_DINO_INDEX.into(),
                    family: "dinov3".into(),
                    role: SpokeRole::CoreAndShell,
                    optional: false,
                },
            ],
        }
    }
}

/// Fitted linear projection for one participating spoke into `M_core` (and optional
/// orthogonal craft residual shell `S_vis`).
#[derive(Clone, Debug)]
pub struct FittedSpoke {
    pub name: String,
    pub index: String,
    pub family: String,
    pub role: SpokeRole,
    pub native_dim: usize,
    pub core_dim: usize,
    pub family_weight: f32,
    /// Anchor mean in native coordinates (`native_dim`).
    pub mean: Vec<f32>,
    /// Linear core projector `W_core = (1 / avg_norm) * R_m * P_m` (`core_dim x native_dim`, row-major).
    /// Produces scale-normalized core coordinates directly from `(x - mean)` so probe weights
    /// fold back into native Pan coordinates with zero approximation error.
    pub w_core: Vec<f32>,
    /// Exact orthonormal spectral projector `Q_core = R_m * V_k^T` (`core_dim x native_dim`,
    /// row-major, `Q_core * Q_core^T = I`). Preserves the natural singular-value spectrum
    /// for lossless `M_core ⊕ S_sem ⊕ S_vis` orthogonal decomposition.
    pub q_core: Vec<f32>,
    /// Orthogonal visual craft residual projector (`shell_dim x native_dim`, row-major),
    /// populated only for `SpokeRole::CoreAndShell` spokes.
    pub shell_dim: usize,
    pub w_shell: Vec<f32>,
}

/// Public diagnostic report describing a fitted `M_core ⊕ S_vis` workspace.
#[derive(Clone, Debug, Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ConsensusDiagnostics {
    pub active: bool,
    pub core_dim: usize,
    pub shell_dim: usize,
    pub anchors_used: usize,
    pub spokes: Vec<String>,
    pub families: Vec<String>,
    /// Mean pairwise cross-spoke cosine in `M_core` across anchors after GPA.
    pub mean_anchor_cosine: f64,
    /// 5-fold cross-validated out-of-sample cross-spoke cosine in `M_core`.
    pub holdout_cosine: f64,
    /// Empirical p-value from `rotation_null_draws` paired-permutation / random-rotation draws.
    pub rotation_null_p: f64,
    pub rotation_null_draws: usize,
    /// Spearman correlation between `perceiverHorizonP` and deliberation time (`decisionMilliseconds`)
    /// across non-AFK trials when latency data is available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_horizon_spearman: Option<f64>,
    pub latency_horizon_trials: usize,
}

/// Fitted holographic consensus workspace `M = M_core ⊕ S_vis`.
#[derive(Clone, Debug)]
pub struct ConsensusWorkspace {
    pub core_dim: usize,
    pub shell_dim: usize,
    pub spokes: Vec<FittedSpoke>,
    pub diagnostics: ConsensusDiagnostics,
}

impl FittedSpoke {
    /// Linear core projection `z = W_core * (x - mean)` (`core_dim`).
    pub fn project_core_linear(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.native_dim);
        let mut out = vec![0.0_f32; self.core_dim];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.w_core[r * self.native_dim..(r + 1) * self.native_dim];
            let mut acc = 0.0_f32;
            for j in 0..self.native_dim {
                acc += row[j] * (x[j] - self.mean[j]);
            }
            *slot = acc;
        }
        out
    }

    /// Linear orthogonal visual craft shell projection `s = W_shell * (x - mean)` (`shell_dim`).
    pub fn project_shell_linear(&self, x: &[f32]) -> Vec<f32> {
        if self.shell_dim == 0 || self.w_shell.is_empty() {
            return Vec::new();
        }
        debug_assert_eq!(x.len(), self.native_dim);
        let mut out = vec![0.0_f32; self.shell_dim];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.w_shell[r * self.native_dim..(r + 1) * self.native_dim];
            let mut acc = 0.0_f32;
            for j in 0..self.native_dim {
                acc += row[j] * (x[j] - self.mean[j]);
            }
            *slot = acc;
        }
        out
    }

    /// Orthonormal spectral core projection `c_m = Q_core * (x - mean)` (`core_dim`).
    pub fn project_spectral_core(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.native_dim);
        let mut out = vec![0.0_f32; self.core_dim];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.q_core[r * self.native_dim..(r + 1) * self.native_dim];
            let mut acc = 0.0_f32;
            for j in 0..self.native_dim {
                acc += row[j] * (x[j] - self.mean[j]);
            }
            *slot = acc;
        }
        out
    }

    /// Exact full-rank spoke residual orthogonal to the shared consensus core:
    /// `s_m = (x - mean) - Q_core^T * z_core` (`native_dim`).
    pub fn project_spectral_residual(&self, x: &[f32], z_core: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.native_dim);
        debug_assert_eq!(z_core.len(), self.core_dim);
        let mut out = vec![0.0_f32; self.native_dim];
        for j in 0..self.native_dim {
            out[j] = x[j] - self.mean[j];
        }
        for (r, &zc_r) in z_core.iter().enumerate() {
            if zc_r == 0.0 {
                continue;
            }
            let row = &self.q_core[r * self.native_dim..(r + 1) * self.native_dim];
            for j in 0..self.native_dim {
                out[j] -= zc_r * row[j];
            }
        }
        out
    }

    /// Compute `Q_core * v` (`core_dim`) for an arbitrary native-space weight vector `v`.
    pub fn q_mul_vec(&self, v: &[f32]) -> Vec<f32> {
        debug_assert_eq!(v.len(), self.native_dim);
        let mut out = vec![0.0_f32; self.core_dim];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.q_core[r * self.native_dim..(r + 1) * self.native_dim];
            let mut acc = 0.0_f64;
            for j in 0..self.native_dim {
                acc += (row[j] as f64) * (v[j] as f64);
            }
            *slot = acc as f32;
        }
        out
    }

    /// Accumulate `dst += alpha * Q_core^T * g` in native coordinates.
    pub fn qt_mul_add(&self, g: &[f32], alpha: f32, dst: &mut [f32]) {
        debug_assert_eq!(g.len(), self.core_dim);
        debug_assert_eq!(dst.len(), self.native_dim);
        for (r, &gr) in g.iter().enumerate() {
            let coeff = alpha * gr;
            if coeff == 0.0 {
                continue;
            }
            let row = &self.q_core[r * self.native_dim..(r + 1) * self.native_dim];
            for j in 0..self.native_dim {
                dst[j] += coeff * row[j];
            }
        }
    }

    /// Fold linear probe weights `u_core` (weighted by `family_weight`) and optional `u_shell`
    /// analytically back into native Pan index weights `(w_native, bias_offset)` such that:
    /// `dot(w_native, x) + bias_offset == family_weight * dot(u_core, W_core * (x - mean)) + dot(u_shell, W_shell * (x - mean))`.
    pub fn fold_into_native(&self, u_core: &[f32], u_shell: &[f32]) -> (Vec<f32>, f32) {
        let mut w_native = vec![0.0_f32; self.native_dim];
        let fw = self.family_weight;
        for (r, &uc) in u_core.iter().take(self.core_dim).enumerate() {
            let coeff = fw * uc;
            if coeff == 0.0 {
                continue;
            }
            let row = &self.w_core[r * self.native_dim..(r + 1) * self.native_dim];
            for (wj, &rj) in w_native.iter_mut().zip(row) {
                *wj += coeff * rj;
            }
        }
        for (r, &us) in u_shell.iter().take(self.shell_dim).enumerate() {
            if us == 0.0 {
                continue;
            }
            let row = &self.w_shell[r * self.native_dim..(r + 1) * self.native_dim];
            for (wj, &rj) in w_native.iter_mut().zip(row) {
                *wj += us * rj;
            }
        }
        let dot_mean: f64 = w_native
            .iter()
            .zip(&self.mean)
            .map(|(&w, &m)| (w as f64) * (m as f64))
            .sum();
        (w_native, (-dot_mean) as f32)
    }
}

impl ConsensusWorkspace {
    /// Fit a two-tier `M_core ⊕ S_vis` workspace over aligned multi-spoke anchor vectors.
    /// Returns `None` if fewer than 2 distinct spokes or fewer than `min_anchors` shared anchors exist.
    pub fn fit(
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        cfg: &ConsensusConfig,
    ) -> Option<Self> {
        if !cfg.enabled || cfg.spokes.len() < 2 {
            return None;
        }

        // Keep spokes that exist in `vectors_by_index` with non-empty consistent dimensions.
        let mut active_specs: Vec<(ConsensusSpokeSpec, usize)> = Vec::new();
        for sp in &cfg.spokes {
            if let Some(map) = vectors_by_index.get(&sp.index) {
                if let Some(dim) = map.values().next().map(|v| v.len()).filter(|&d| d > 0) {
                    active_specs.push((sp.clone(), dim));
                }
            }
        }
        if active_specs.len() < 2 {
            return None;
        }

        // Collect sorted intersection of anchor IRIs present with valid dimension in all active spokes.
        let first_map = vectors_by_index.get(&active_specs[0].0.index)?;
        let mut shared_iris: Vec<String> = first_map
            .iter()
            .filter(|(iri, v)| {
                v.len() == active_specs[0].1
                    && active_specs[1..].iter().all(|(sp, dim)| {
                        vectors_by_index
                            .get(&sp.index)
                            .and_then(|m| m.get(*iri))
                            .is_some_and(|vec| vec.len() == *dim)
                    })
            })
            .map(|(iri, _)| iri.clone())
            .collect();
        shared_iris.sort();

        let min_needed = cfg.min_anchors.max(12);
        if shared_iris.len() < min_needed {
            return None;
        }

        // Deterministic stratified subsample down to `target_anchors` if larger.
        let target = cfg.target_anchors.max(min_needed);
        if shared_iris.len() > target {
            let mut rng = StdRng::seed_from_u64(0x4D5F_434F_5245_0001 ^ (shared_iris.len() as u64));
            shared_iris.shuffle(&mut rng);
            shared_iris.truncate(target);
            shared_iris.sort();
        }
        let n_anchors = shared_iris.len();

        // Effective core dimension bounded cleanly by anchor count and minimum native spoke dim.
        let min_native_dim = active_specs.iter().map(|(_, d)| *d).min().unwrap_or(0);
        let core_dim = cfg
            .core_dim
            .min(min_native_dim)
            .min((n_anchors / 2).max(2))
            .max(2);

        // Compute family-balanced weights (spokes sharing one family divide that family's weight).
        let mut family_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (sp, _) in &active_specs {
            *family_counts.entry(sp.family.clone()).or_default() += 1;
        }
        let n_families = family_counts.len().max(1) as f64;
        let family_weights: Vec<f64> = active_specs
            .iter()
            .map(|(sp, _)| 1.0 / (n_families * (*family_counts.get(&sp.family).unwrap_or(&1) as f64)))
            .collect();

        // Step 1: Center each spoke and compute shrunk-whitened top-`core_dim` projector P_m.
        let mut means: Vec<Vec<f64>> = Vec::with_capacity(active_specs.len());
        let mut centered_mats: Vec<DMatrix<f64>> = Vec::with_capacity(active_specs.len());
        let mut right_bases: Vec<DMatrix<f64>> = Vec::with_capacity(active_specs.len()); // D x k
        let mut p_mats: Vec<DMatrix<f64>> = Vec::with_capacity(active_specs.len());      // k x D
        let mut z_unit_mats: Vec<DMatrix<f64>> = Vec::with_capacity(active_specs.len()); // N x k

        for (sp_idx, (sp, dim)) in active_specs.iter().enumerate() {
            let map = vectors_by_index.get(&sp.index)?;
            let mut mean = vec![0.0_f64; *dim];
            for iri in &shared_iris {
                let v = map.get(iri)?;
                for j in 0..*dim {
                    mean[j] += v[j] as f64;
                }
            }
            for m in &mut mean {
                *m /= n_anchors as f64;
            }

            // Build N x D centered matrix.
            let mut xc = DMatrix::<f64>::zeros(n_anchors, *dim);
            for (i, iri) in shared_iris.iter().enumerate() {
                let v = map.get(iri)?;
                for j in 0..*dim {
                    xc[(i, j)] = (v[j] as f64) - mean[j];
                }
            }

            let (sing_vals, v_k) = top_k_right_singular(&xc, core_dim, 0x5356_4400 + sp_idx as u64);
            let k_eff = sing_vals.len();
            if k_eff < core_dim {
                return None;
            }

            // P_m = diag(1 / sqrt(lambda_j + eps)) * V_k^T  (k x D)
            let mut p_m = DMatrix::<f64>::zeros(core_dim, *dim);
            for r in 0..core_dim {
                let lambda = (sing_vals[r] * sing_vals[r]) / (n_anchors as f64);
                let scale = if lambda > 1e-12 {
                    1.0 / (lambda + WHITEN_SHRINKAGE).sqrt()
                } else {
                    0.0
                };
                for j in 0..*dim {
                    p_m[(r, j)] = scale * v_k[(j, r)];
                }
            }

            // Anchor whitened projections Z_m = X_c * P_m^T (N x k), then row-L2-normalize onto S^{k-1}.
            let z_raw = &xc * p_m.transpose();
            let mut z_unit = z_raw.clone();
            for i in 0..n_anchors {
                let mut norm_sq = 0.0_f64;
                for c in 0..core_dim {
                    norm_sq += z_unit[(i, c)] * z_unit[(i, c)];
                }
                let norm = norm_sq.sqrt();
                if norm > 1e-9 {
                    for c in 0..core_dim {
                        z_unit[(i, c)] /= norm;
                    }
                }
            }

            means.push(mean);
            centered_mats.push(xc);
            right_bases.push(v_k);
            p_mats.push(p_m);
            z_unit_mats.push(z_unit);
        }

        // Step 2: Generalized Procrustes Alignment in O(core_dim).
        let rotations = fit_gpa_rotations(&z_unit_mats, &family_weights, core_dim, GPA_SWEEPS);
        let mean_anchor_cosine = mean_cross_spoke_cosine(&z_unit_mats, &rotations);

        // Step 3: 5-fold cross-spoke holdout alignment + paired permutation null gate.
        let holdout_cosine =
            cross_validated_gpa_cosine(&z_unit_mats, &family_weights, core_dim, 5);
        let rotation_null_p = compute_permutation_null_p(
            &z_unit_mats,
            &rotations,
            mean_anchor_cosine,
            cfg.rotation_null_draws,
        );

        // Step 4: Compose final linear W_core = (1 / avg_norm) * R_m * P_m and optional
        // orthogonal visual craft shell W_shell for CoreAndShell spokes.
        let mut fitted_spokes = Vec::with_capacity(active_specs.len());
        let mut total_shell_dim = 0_usize;

        for (m, (sp, dim)) in active_specs.iter().enumerate() {
            let rp = &rotations[m] * &p_mats[m]; // core_dim x D
            let proj = &centered_mats[m] * rp.transpose(); // N x core_dim
            let mut sum_norm = 0.0_f64;
            for i in 0..n_anchors {
                let mut ns = 0.0_f64;
                for c in 0..core_dim {
                    ns += proj[(i, c)] * proj[(i, c)];
                }
                sum_norm += ns.sqrt();
            }
            let avg_norm = (sum_norm / (n_anchors as f64)).max(1e-6);
            let inv_avg = 1.0 / avg_norm;

            let mut w_core = vec![0.0_f32; core_dim * (*dim)];
            for r in 0..core_dim {
                for j in 0..*dim {
                    w_core[r * (*dim) + j] = (rp[(r, j)] * inv_avg) as f32;
                }
            }

            // Orthonormal spectral projector Q_core = R_m * V_k^T (core_dim x D).
            let rv = &rotations[m] * right_bases[m].transpose();
            let mut q_core = vec![0.0_f32; core_dim * (*dim)];
            for r in 0..core_dim {
                for j in 0..*dim {
                    q_core[r * (*dim) + j] = rv[(r, j)] as f32;
                }
            }

            // Orthogonal residual craft shell for CoreAndShell spokes.
            let mut shell_dim = 0_usize;
            let mut w_shell = Vec::new();
            if sp.role == SpokeRole::CoreAndShell && cfg.shell_dino_residual_dim > 0 {
                let rem_dim = dim.saturating_sub(core_dim);
                let target_s = cfg
                    .shell_dino_residual_dim
                    .min(rem_dim)
                    .min((n_anchors / 2).max(2));
                if target_s >= 2 {
                    // Exact orthogonal residual: X_perp = X_c - (X_c * V_k) * V_k^T
                    let coeff = &centered_mats[m] * &right_bases[m]; // N x core_dim
                    let x_perp = &centered_mats[m] - coeff * right_bases[m].transpose();
                    let (s_vals, v_s) =
                        top_k_right_singular(&x_perp, target_s, 0x5348_454C + m as u64);
                    let s_eff = s_vals.len();
                    if s_eff >= 2 {
                        let mut p_s = DMatrix::<f64>::zeros(s_eff, *dim);
                        for r in 0..s_eff {
                            let lam = (s_vals[r] * s_vals[r]) / (n_anchors as f64);
                            let sc = if lam > 1e-12 {
                                1.0 / (lam + WHITEN_SHRINKAGE).sqrt()
                            } else {
                                0.0
                            };
                            for j in 0..*dim {
                                p_s[(r, j)] = sc * v_s[(j, r)];
                            }
                        }
                        let s_proj = &x_perp * p_s.transpose();
                        let mut s_sum = 0.0_f64;
                        for i in 0..n_anchors {
                            let mut ns = 0.0_f64;
                            for c in 0..s_eff {
                                ns += s_proj[(i, c)] * s_proj[(i, c)];
                            }
                            s_sum += ns.sqrt();
                        }
                        let s_inv = 1.0 / (s_sum / (n_anchors as f64)).max(1e-6);
                        w_shell = vec![0.0_f32; s_eff * (*dim)];
                        for r in 0..s_eff {
                            for j in 0..*dim {
                                w_shell[r * (*dim) + j] = (p_s[(r, j)] * s_inv) as f32;
                            }
                        }
                        shell_dim = s_eff;
                        total_shell_dim += s_eff;
                    }
                }
            }

            fitted_spokes.push(FittedSpoke {
                name: sp.name.clone(),
                index: sp.index.clone(),
                family: sp.family.clone(),
                role: sp.role,
                native_dim: *dim,
                core_dim,
                family_weight: family_weights[m] as f32,
                mean: means[m].iter().map(|&v| v as f32).collect(),
                w_core,
                q_core,
                shell_dim,
                w_shell,
            });
        }

        let diagnostics = ConsensusDiagnostics {
            active: true,
            core_dim,
            shell_dim: total_shell_dim,
            anchors_used: n_anchors,
            spokes: fitted_spokes.iter().map(|s| s.name.clone()).collect(),
            families: family_counts.keys().cloned().collect(),
            mean_anchor_cosine,
            holdout_cosine,
            rotation_null_p,
            rotation_null_draws: cfg.rotation_null_draws,
            latency_horizon_spearman: None,
            latency_horizon_trials: 0,
        };

        Some(Self {
            core_dim,
            shell_dim: total_shell_dim,
            spokes: fitted_spokes,
            diagnostics,
        })
    }

    /// Project one image's native spoke vectors into `(z_core, z_shell, perceiver_horizon_p)`.
    /// Returns `None` if no participating spoke vector is present for this image.
    pub fn project_image(
        &self,
        vecs_by_index: &HashMap<&str, &[f32]>,
    ) -> Option<(Vec<f32>, Vec<f32>, f64)> {
        let mut z_core = vec![0.0_f32; self.core_dim];
        let mut unit_sum = vec![0.0_f64; self.core_dim];
        let mut active_weight = 0.0_f64;
        let mut z_shell = Vec::with_capacity(self.shell_dim);
        let mut shell_energy_sum = 0.0_f64;
        let mut core_energy_sum = 0.0_f64;
        let mut any_spoke = false;

        for sp in &self.spokes {
            if let Some(&v) = vecs_by_index.get(sp.index.as_str()) {
                if v.len() == sp.native_dim {
                    any_spoke = true;
                    let z_m = sp.project_core_linear(v);
                    let fw = sp.family_weight;
                    let mut norm_sq = 0.0_f64;
                    for d in 0..self.core_dim {
                        z_core[d] += fw * z_m[d];
                        norm_sq += (z_m[d] as f64) * (z_m[d] as f64);
                    }
                    core_energy_sum += norm_sq;
                    let norm = norm_sq.sqrt();
                    if norm > 1e-8 {
                        for d in 0..self.core_dim {
                            unit_sum[d] += (fw as f64) * ((z_m[d] as f64) / norm);
                        }
                        active_weight += fw as f64;
                    }
                    if sp.shell_dim > 0 {
                        let s_m = sp.project_shell_linear(v);
                        for &sv in &s_m {
                            shell_energy_sum += (sv as f64) * (sv as f64);
                        }
                        z_shell.extend_from_slice(&s_m);
                    }
                } else if sp.shell_dim > 0 {
                    z_shell.resize(z_shell.len() + sp.shell_dim, 0.0);
                }
            } else if sp.shell_dim > 0 {
                z_shell.resize(z_shell.len() + sp.shell_dim, 0.0);
            }
        }

        if !any_spoke {
            return None;
        }

        // Perceiver Horizon p(x) ∈ (0, 1) obeying (1 - p^2) + p^2 = 1:
        // r(x) = ||sum_g w_g z_hat_g|| / sum_g w_g ∈ [0, 1] measures cross-family consensus.
        // Residual visual craft energy outside M_core widens the horizon smoothly.
        let agreement_r = if active_weight > 1e-8 {
            let mag = unit_sum.iter().map(|x| x * x).sum::<f64>().sqrt();
            (mag / active_weight).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let res_frac = if core_energy_sum + shell_energy_sum > 1e-8 {
            (shell_energy_sum / (core_energy_sum + shell_energy_sum)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let captured_sq = (agreement_r * agreement_r * (1.0 - SHELL_HORIZON_WEIGHT * res_frac))
            .clamp(HORIZON_EPS * HORIZON_EPS, 1.0 - HORIZON_EPS * HORIZON_EPS);
        let p_horizon = (1.0 - captured_sq).sqrt();

        Some((z_core, z_shell, p_horizon))
    }

    /// Lossless natural-spectrum orthogonal decomposition for one image:
    ///   `u_core = sqrt(M) * sum_m alpha_m * Q_m * (x_m - mu_m)`
    ///   `s_m    = (x_m - mu_m) - Q_m^T * (u_core / sqrt(M))`
    ///
    /// Preserves exact Euclidean energy (`||u_core||^2 + sum ||s_m||^2 == sum ||x_m - mu_m||^2`
    /// for 2 equally weighted spokes) with zero whitening noise amplification and zero
    /// truncation, while also returning the image's Perceiver Horizon `p(x)`.
    pub fn project_spectral_image(
        &self,
        vecs_by_index: &HashMap<&str, &[f32]>,
    ) -> Option<(Vec<f32>, Vec<Vec<f32>>, f64)> {
        let m_count = self.spokes.len();
        if m_count == 0 {
            return None;
        }
        let mut raw_spokes: Vec<&[f32]> = Vec::with_capacity(m_count);
        for sp in &self.spokes {
            let v = vecs_by_index
                .get(sp.index.as_str())
                .copied()
                .filter(|v| v.len() == sp.native_dim)?;
            raw_spokes.push(v);
        }

        let mut z_core = vec![0.0_f32; self.core_dim];
        for (sp, v) in self.spokes.iter().zip(&raw_spokes) {
            let c_m = sp.project_spectral_core(v);
            let fw = sp.family_weight;
            for d in 0..self.core_dim {
                z_core[d] += fw * c_m[d];
            }
        }

        let core_scale = (m_count as f32).sqrt();
        let u_core: Vec<f32> = z_core.iter().map(|&v| v * core_scale).collect();
        let mut residuals = Vec::with_capacity(m_count);
        for (sp, v) in self.spokes.iter().zip(&raw_spokes) {
            residuals.push(sp.project_spectral_residual(v, &z_core));
        }

        // Reuse the validated Perceiver Horizon p(x) definition from `project_image`.
        let p_horizon = self
            .project_image(vecs_by_index)
            .map(|(_, _, p)| p)
            .unwrap_or(0.5);

        Some((u_core, residuals, p_horizon))
    }

    /// Analytically fold lossless spectral probe weights `(u_core_w, w_resids)` back into
    /// native Pan index weights and a scalar bias offset:
    ///
    ///   `sum_m (w_m^pan dot x_m) + bias_offset == u_core_w dot u_core + sum_m (w_resids[m] dot s_m)`
    ///
    /// exact to floating-point precision for any `M >= 2` spokes.
    pub fn fold_spectral_weights(
        &self,
        u_core_w: &[f32],
        w_resids: &[&[f32]],
    ) -> (Vec<Vec<f32>>, f32) {
        let m_count = self.spokes.len();
        debug_assert_eq!(u_core_w.len(), self.core_dim);
        debug_assert_eq!(w_resids.len(), m_count);

        let core_scale = (m_count as f32).sqrt();
        let mut g_core: Vec<f32> = u_core_w.iter().map(|&w| w * core_scale).collect();
        for (sp, &w_sm) in self.spokes.iter().zip(w_resids) {
            let qw = sp.q_mul_vec(w_sm);
            for d in 0..self.core_dim {
                g_core[d] -= qw[d];
            }
        }

        let mut native_weights = Vec::with_capacity(m_count);
        let mut bias_offset = 0.0_f64;
        for (sp, &w_sm) in self.spokes.iter().zip(w_resids) {
            let mut w_pan = w_sm.to_vec();
            sp.qt_mul_add(&g_core, sp.family_weight, &mut w_pan);
            for j in 0..sp.native_dim {
                bias_offset -= (w_pan[j] as f64) * (sp.mean[j] as f64);
            }
            native_weights.push(w_pan);
        }
        (native_weights, bias_offset as f32)
    }

    /// Compute Spearman correlation between mean trial `perceiverHorizonP` and
    /// `decisionMilliseconds` across non-AFK trials.
    pub fn compute_latency_horizon_spearman(
        &self,
        vectors_by_index: &HashMap<String, HashMap<String, Vec<f32>>>,
        trials: &[crate::model::TrialRecord],
    ) -> (Option<f64>, usize) {
        let mut ps = Vec::new();
        let mut lats = Vec::new();
        for t in trials {
            if t.is_afk {
                continue;
            }
            let Some(ms) = t.decision_milliseconds.filter(|&m| m > 100 && m < 120_000) else {
                continue;
            };
            let mut sum_p = 0.0_f64;
            let mut cnt = 0_usize;
            for c in &t.candidates {
                let mut m = HashMap::with_capacity(self.spokes.len());
                for sp in &self.spokes {
                    if let Some(v) = vectors_by_index
                        .get(&sp.index)
                        .and_then(|im| im.get(&c.image_id))
                    {
                        m.insert(sp.index.as_str(), v.as_slice());
                    }
                }
                if let Some((_, _, p)) = self.project_image(&m) {
                    sum_p += p;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                ps.push(sum_p / (cnt as f64));
                lats.push(ms as f64);
            }
        }
        let n = ps.len();
        if n < 10 {
            return (None, n);
        }
        (Some(spearman_corr(&ps, &lats)), n)
    }

    pub fn spoke_index_set(&self) -> Vec<&str> {
        self.spokes.iter().map(|s| s.index.as_str()).collect()
    }
}

/// Smooth deliberation-latency weight for non-AFK trials.
/// Decisive fast picks (`0.4s..2.5s`) get up to `1.25x`; normal deliberation (`~4–6s`) is `~1.0x`;
/// long hesitant coin-flips (`>= 15s`) taper smoothly down to `0.65x`; accidental `< 250ms` clicks
/// are down-weighted to `0.50x`.
pub fn latency_margin_weight(decision_ms: Option<i64>) -> f64 {
    let Some(ms) = decision_ms else {
        return 1.0;
    };
    if ms <= 0 {
        return 1.0;
    }
    if ms < 250 {
        return 0.50;
    }
    let secs = (ms as f64) / 1000.0;
    // Reference median ~4.5s -> 1.0x; fast 1.5s -> ~1.22x; slow 20s -> ~0.70x.
    let log_ratio = (secs / 4.5).ln();
    (1.0 - 0.20 * log_ratio).clamp(0.65, 1.25)
}

/// Fit `O(k)` Generalized Procrustes rotations aligning unit-norm anchor matrices `Z_m (N x k)`.
fn fit_gpa_rotations(
    z_mats: &[DMatrix<f64>],
    family_weights: &[f64],
    k: usize,
    sweeps: usize,
) -> Vec<DMatrix<f64>> {
    let n = z_mats[0].nrows();
    let m_count = z_mats.len();
    let mut rots: Vec<DMatrix<f64>> = (0..m_count).map(|_| DMatrix::<f64>::identity(k, k)).collect();

    for _ in 0..sweeps {
        // Consensus centroid matrix C (N x k) = row_normalize(sum_m w_m * Z_m * R_m^T)
        let mut consensus = DMatrix::<f64>::zeros(n, k);
        for m in 0..m_count {
            let aligned = &z_mats[m] * rots[m].transpose();
            consensus += aligned * family_weights[m];
        }
        for i in 0..n {
            let mut ns = 0.0_f64;
            for c in 0..k {
                ns += consensus[(i, c)] * consensus[(i, c)];
            }
            let norm = ns.sqrt();
            if norm > 1e-9 {
                for c in 0..k {
                    consensus[(i, c)] /= norm;
                }
            }
        }
        // Orthogonal Procrustes per spoke: maximize tr(R_m * Z_m^T * consensus)
        // Cross-covariance M_m = consensus^T * Z_m (k x k); SVD = U S V^T; R_m = U V^T
        let c_t = consensus.transpose();
        for m in 0..m_count {
            let cross = &c_t * &z_mats[m];
            let svd = cross.svd(true, true);
            if let (Some(u), Some(v_t)) = (svd.u, svd.v_t) {
                rots[m] = u * v_t;
            }
        }
    }
    rots
}

fn mean_cross_spoke_cosine(z_mats: &[DMatrix<f64>], rots: &[DMatrix<f64>]) -> f64 {
    let n = z_mats[0].nrows();
    let m_count = z_mats.len();
    if m_count < 2 || n == 0 {
        return 0.0;
    }
    let aligned: Vec<DMatrix<f64>> = (0..m_count)
        .map(|m| &z_mats[m] * rots[m].transpose())
        .collect();
    let mut sum = 0.0_f64;
    let mut pairs = 0_usize;
    for a in 0..m_count {
        for b in (a + 1)..m_count {
            for i in 0..n {
                let mut dot = 0.0_f64;
                for c in 0..aligned[a].ncols() {
                    dot += aligned[a][(i, c)] * aligned[b][(i, c)];
                }
                sum += dot;
            }
            pairs += n;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        sum / (pairs as f64)
    }
}

fn cross_validated_gpa_cosine(
    z_mats: &[DMatrix<f64>],
    family_weights: &[f64],
    k: usize,
    folds: usize,
) -> f64 {
    let n = z_mats[0].nrows();
    let f = folds.min(n).max(2);
    let mut total_sum = 0.0_f64;
    let mut total_cnt = 0_usize;

    for fold in 0..f {
        let train_idx: Vec<usize> = (0..n).filter(|i| i % f != fold).collect();
        let test_idx: Vec<usize> = (0..n).filter(|i| i % f == fold).collect();
        if train_idx.len() < k || test_idx.is_empty() {
            continue;
        }
        let train_mats: Vec<DMatrix<f64>> = z_mats
            .iter()
            .map(|z| subset_rows(z, &train_idx))
            .collect();
        let test_mats: Vec<DMatrix<f64>> =
            z_mats.iter().map(|z| subset_rows(z, &test_idx)).collect();
        let rots = fit_gpa_rotations(&train_mats, family_weights, k, 6);
        let c = mean_cross_spoke_cosine(&test_mats, &rots);
        total_sum += c * (test_idx.len() as f64);
        total_cnt += test_idx.len();
    }
    if total_cnt == 0 {
        0.0
    } else {
        total_sum / (total_cnt as f64)
    }
}

/// Empirical p-value via `draws` paired-anchor permutations of aligned spokes.
/// Under the null hypothesis that spokes share no genuine sample-level alignment,
/// permuting anchor indices destroys correspondence while preserving exact marginal
/// geometry and norms.
fn compute_permutation_null_p(
    z_mats: &[DMatrix<f64>],
    rots: &[DMatrix<f64>],
    observed_cos: f64,
    draws: usize,
) -> f64 {
    if draws == 0 || z_mats.len() < 2 {
        return 1.0;
    }
    let n = z_mats[0].nrows();
    let k = z_mats[0].ncols();
    let a0 = &z_mats[0] * rots[0].transpose();
    let a1 = &z_mats[1] * rots[1].transpose();

    let mut rng = StdRng::seed_from_u64(0x4E55_4C4C_524F_5401 ^ (n as u64));
    let mut perm: Vec<usize> = (0..n).collect();
    let mut ge_count = 0_usize;

    for _ in 0..draws {
        perm.shuffle(&mut rng);
        let mut sum = 0.0_f64;
        for (i, &p_i) in perm.iter().enumerate() {
            let mut dot = 0.0_f64;
            for c in 0..k {
                dot += a0[(i, c)] * a1[(p_i, c)];
            }
            sum += dot;
        }
        let null_cos = sum / (n as f64);
        if null_cos >= observed_cos {
            ge_count += 1;
        }
    }
    ((ge_count + 1) as f64) / ((draws + 1) as f64)
}

fn subset_rows(mat: &DMatrix<f64>, rows: &[usize]) -> DMatrix<f64> {
    let mut out = DMatrix::<f64>::zeros(rows.len(), mat.ncols());
    for (r_out, &r_in) in rows.iter().enumerate() {
        for c in 0..mat.ncols() {
            out[(r_out, c)] = mat[(r_in, c)];
        }
    }
    out
}

/// Compute top-`k` singular values and right singular vectors `V_k (D x k)` of `X (N x D)`.
/// Uses exact SVD for small matrices and Halko-Martinsson-Tropp randomized SVD (with
/// 2 power iterations) when `min(N, D) > 256` for `< 80 ms` performance on 2500 x 2560 matrices.
fn top_k_right_singular(x: &DMatrix<f64>, k: usize, seed: u64) -> (Vec<f64>, DMatrix<f64>) {
    let (n, d) = (x.nrows(), x.ncols());
    let k_eff = k.min(n).min(d);
    if k_eff == 0 {
        return (Vec::new(), DMatrix::zeros(d, 0));
    }

    if n.min(d) <= 256 {
        let svd = x.clone().svd(false, true);
        let vt = svd.v_t.expect("v_t requested");
        let s_vals: Vec<f64> = svd.singular_values.iter().take(k_eff).copied().collect();
        let mut v_k = DMatrix::<f64>::zeros(d, k_eff);
        for c in 0..k_eff {
            for r in 0..d {
                v_k[(r, c)] = vt[(c, r)];
            }
        }
        return (s_vals, v_k);
    }

    // Randomized SVD (Halko-Martinsson-Tropp)
    let l = (k_eff + RSVD_OVERSAMPLE).min(n).min(d);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut omega = DMatrix::<f64>::zeros(d, l);
    for r in 0..d {
        for c in 0..l {
            // Standard normal via Box-Muller
            let u1: f64 = rng.gen::<f64>().max(1e-12);
            let u2: f64 = rng.gen::<f64>();
            omega[(r, c)] = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        }
    }

    let mut q = (x * omega).qr().q(); // N x l
    let x_t = x.transpose();
    for _ in 0..RSVD_POWER_ITERS {
        let z = (&x_t * &q).qr().q(); // D x l
        q = (x * z).qr().q();         // N x l
    }

    // Small projection B = Q^T * X (l x D); form B * B^T (l x l) or direct SVD of B (l x D).
    let b = q.transpose() * x; // l x D
    let svd_b = b.svd(false, true);
    let vt = svd_b.v_t.expect("v_t requested");
    let s_vals: Vec<f64> = svd_b.singular_values.iter().take(k_eff).copied().collect();
    let mut v_k = DMatrix::<f64>::zeros(d, k_eff);
    for c in 0..k_eff {
        for r in 0..d {
            v_k[(r, c)] = vt[(c, r)];
        }
    }
    (s_vals, v_k)
}

pub fn spearman_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let ra = ranks(&a[..n]);
    let rb = ranks(&b[..n]);
    let ma = ra.iter().sum::<f64>() / (n as f64);
    let mb = rb.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for i in 0..n {
        let xa = ra[i] - ma;
        let xb = rb[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom > 1e-12 {
        num / denom
    } else {
        0.0
    }
}

fn ranks(vals: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
    let mut out = vec![0.0_f64; vals.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && (vals[idx[j + 1]] - vals[idx[i]]).abs() < 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j) as f64);
        for k in i..=j {
            out[idx[k]] = avg_rank;
        }
        i = j + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(v: Vec<f32>) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        v.into_iter().map(|x| x / n).collect()
    }

    #[test]
    fn gpa_recovers_shared_subspace_folds_exactly_and_passes_null_gate() {
        // Synthetic 2-spoke world: 160 anchors with a shared 8-d latent manifold rotated
        // differently into 24-d spoke A ("scene") and 32-d spoke B ("vision"), plus an
        // orthogonal 4-d visual craft subspace present ONLY in spoke B.
        let mut rng = StdRng::seed_from_u64(20261221);
        let n = 160;
        let d_lat = 8;
        let d_a = 24;
        let d_b = 32;

        // Random orthonormal basis matrices for A (d_a x d_lat) and B (d_b x (d_lat + 4))
        let mut rand_mat = |rows: usize, cols: usize| -> DMatrix<f64> {
            let mut m = DMatrix::zeros(rows, cols);
            for r in 0..rows {
                for c in 0..cols {
                    m[(r, c)] = rng.gen_range(-1.0..1.0);
                }
            }
            m.qr().q()
        };
        let qa = rand_mat(d_a, d_lat);
        let qb_full = rand_mat(d_b, d_lat + 4);
        let qb_shared = qb_full.columns(0, d_lat).into_owned();
        let qb_craft = qb_full.columns(d_lat, 4).into_owned();

        let mut vecs_a = HashMap::new();
        let mut vecs_b = HashMap::new();
        for i in 0..n {
            let iri = format!("https://subtexture.org/acme/studio/pan/Image/img_{i:04}");
            let mut z = DMatrix::<f64>::zeros(d_lat, 1);
            for c in 0..d_lat {
                z[(c, 0)] = rng.gen_range(-1.0..1.0);
            }
            let mut craft = DMatrix::<f64>::zeros(4, 1);
            for c in 0..4 {
                craft[(c, 0)] = rng.gen_range(-0.5..0.5);
            }
            let va_mat = &qa * &z;
            let vb_mat = &qb_shared * &z + &qb_craft * &craft;
            let va: Vec<f32> = (0..d_a)
                .map(|r| (va_mat[(r, 0)] + rng.gen_range(-0.03..0.03)) as f32)
                .collect();
            let vb: Vec<f32> = (0..d_b)
                .map(|r| (vb_mat[(r, 0)] + rng.gen_range(-0.03..0.03)) as f32)
                .collect();
            vecs_a.insert(iri.clone(), unit_vec(va));
            vecs_b.insert(iri, unit_vec(vb));
        }

        let mut by_idx = HashMap::new();
        by_idx.insert("spoke-a".to_string(), vecs_a.clone());
        by_idx.insert("spoke-b".to_string(), vecs_b.clone());

        let cfg = ConsensusConfig {
            enabled: true,
            core_dim: d_lat,
            shell_dino_residual_dim: 4,
            min_anchors: 32,
            target_anchors: 200,
            rotation_null_draws: 200,
            latency_weighting: true,
            spokes: vec![
                ConsensusSpokeSpec {
                    name: "spoke-a".into(),
                    index: "spoke-a".into(),
                    family: "fam-a".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
                ConsensusSpokeSpec {
                    name: "spoke-b".into(),
                    index: "spoke-b".into(),
                    family: "fam-b".into(),
                    role: SpokeRole::CoreAndShell,
                    optional: false,
                },
            ],
            ..ConsensusConfig::default()
        };

        let ws = ConsensusWorkspace::fit(&by_idx, &cfg).expect("consensus fit");
        assert!(ws.diagnostics.active);
        assert_eq!(ws.core_dim, d_lat);
        assert_eq!(ws.shell_dim, 4);
        assert!(
            ws.diagnostics.mean_anchor_cosine > 0.85,
            "expected high anchor alignment, got {}",
            ws.diagnostics.mean_anchor_cosine
        );
        assert!(
            ws.diagnostics.holdout_cosine > 0.80,
            "expected strong 5-fold holdout alignment, got {}",
            ws.diagnostics.holdout_cosine
        );
        assert!(
            ws.diagnostics.rotation_null_p < 0.01,
            "expected p_rot < 0.01, got {}",
            ws.diagnostics.rotation_null_p
        );

        // Verify analytical folding exactness: dot(u_core, z_core) + dot(u_shell, z_shell)
        // MUST equal sum_m (dot(w_native_m, x_m) + bias_offset_m) to float precision.
        let u_core: Vec<f32> = (0..d_lat).map(|i| (i as f32 + 1.0) * 0.17 - 0.5).collect();
        let u_shell: Vec<f32> = vec![0.4, -0.3, 0.25, -0.15];
        let (wa_nat, ba_off) = ws.spokes[0].fold_into_native(&u_core, &[]);
        let (wb_nat, bb_off) = ws.spokes[1].fold_into_native(&u_core, &u_shell);

        let iri0 = "https://subtexture.org/acme/studio/pan/Image/img_0000";
        let xa = &vecs_a[iri0];
        let xb = &vecs_b[iri0];
        let mut map = HashMap::new();
        map.insert("spoke-a", xa.as_slice());
        map.insert("spoke-b", xb.as_slice());
        let (z_core, z_shell, p_hor) = ws.project_image(&map).expect("project");

        assert!(p_hor > 0.0 && p_hor < 1.0, "horizon p(x) in (0,1): {p_hor}");
        let direct: f32 = z_core.iter().zip(&u_core).map(|(a, b)| a * b).sum::<f32>()
            + z_shell.iter().zip(&u_shell).map(|(a, b)| a * b).sum::<f32>();
        let folded: f32 = wa_nat.iter().zip(xa).map(|(a, b)| a * b).sum::<f32>()
            + ba_off
            + wb_nat.iter().zip(xb).map(|(a, b)| a * b).sum::<f32>()
            + bb_off;
        assert!(
            (direct - folded).abs() < 1e-4,
            "folded scoring must match direct exactly: direct={direct} folded={folded}"
        );
    }

    #[test]
    fn perceiver_horizon_rises_when_spokes_disagree() {
        let mut rng = StdRng::seed_from_u64(42);
        let n = 80;
        let d = 16;
        let mut vecs_a = HashMap::new();
        let mut vecs_b = HashMap::new();
        for i in 0..n {
            let iri = format!("https://subtexture.org/acme/studio/pan/Image/h_{i:04}");
            let v: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let u = unit_vec(v);
            vecs_a.insert(iri.clone(), u.clone());
            vecs_b.insert(iri, u);
        }
        let mut by_idx = HashMap::new();
        by_idx.insert("a".to_string(), vecs_a.clone());
        by_idx.insert("b".to_string(), vecs_b.clone());
        let cfg = ConsensusConfig {
            core_dim: 8,
            shell_dino_residual_dim: 0,
            min_anchors: 20,
            rotation_null_draws: 50,
            spokes: vec![
                ConsensusSpokeSpec {
                    name: "a".into(),
                    index: "a".into(),
                    family: "fa".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
                ConsensusSpokeSpec {
                    name: "b".into(),
                    index: "b".into(),
                    family: "fb".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
            ],
            ..ConsensusConfig::default()
        };
        let ws = ConsensusWorkspace::fit(&by_idx, &cfg).expect("fit");

        let v_pos = vecs_a["https://subtexture.org/acme/studio/pan/Image/h_0000"].clone();
        let v_neg: Vec<f32> = v_pos.iter().map(|x| -x).collect();

        let mut agree = HashMap::new();
        agree.insert("a", v_pos.as_slice());
        agree.insert("b", v_pos.as_slice());
        let (_, _, p_agree) = ws.project_image(&agree).unwrap();

        let mut disagree = HashMap::new();
        disagree.insert("a", v_pos.as_slice());
        disagree.insert("b", v_neg.as_slice());
        let (_, _, p_disagree) = ws.project_image(&disagree).unwrap();

        assert!(
            p_disagree > p_agree + 0.3,
            "horizon p must rise sharply on cross-spoke disagreement: agree={p_agree} disagree={p_disagree}"
        );
    }

    #[test]
    fn latency_margin_weight_rewards_decisive_picks_and_dampens_hesitation() {
        let fast = latency_margin_weight(Some(1_500));
        let normal = latency_margin_weight(Some(4_500));
        let slow = latency_margin_weight(Some(20_000));
        let misclick = latency_margin_weight(Some(100));
        assert!(fast > normal && normal > slow);
        assert!((normal - 1.0).abs() < 1e-6);
        assert!((misclick - 0.50).abs() < 1e-6);
    }

    #[test]
    fn spectral_lossless_isometry_and_folding_are_exact() {
        let mut rng = StdRng::seed_from_u64(0x5350_4543_5452_0001);
        let (da, db, k) = (24, 18, 6);
        let mut vecs_a = HashMap::new();
        let mut vecs_b = HashMap::new();
        for i in 0..80 {
            let iri = format!("https://subtexture.org/acme/studio/pan/Image/sp_{i:04}");
            let z: Vec<f32> = (0..k).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut va = vec![0.0_f32; da];
            let mut vb = vec![0.0_f32; db];
            for d in 0..k {
                va[d] = z[d];
                vb[d] = z[d];
            }
            for x in &mut va[k..] {
                *x = rng.gen_range(-0.4..0.4);
            }
            for x in &mut vb[k..] {
                *x = rng.gen_range(-0.4..0.4);
            }
            let na = va.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = vb.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut va {
                *x /= na;
            }
            for x in &mut vb {
                *x /= nb;
            }
            vecs_a.insert(iri.clone(), va);
            vecs_b.insert(iri, vb);
        }
        let mut by_idx = HashMap::new();
        by_idx.insert("a".to_string(), vecs_a.clone());
        by_idx.insert("b".to_string(), vecs_b.clone());

        let cfg = ConsensusConfig {
            enabled: true,
            spectral_lossless: true,
            core_dim: k,
            shell_dino_residual_dim: 4,
            min_anchors: 16,
            target_anchors: 80,
            rotation_null_draws: 50,
            spokes: vec![
                ConsensusSpokeSpec {
                    name: "a".into(),
                    index: "a".into(),
                    family: "fa".into(),
                    role: SpokeRole::Core,
                    optional: false,
                },
                ConsensusSpokeSpec {
                    name: "b".into(),
                    index: "b".into(),
                    family: "fb".into(),
                    role: SpokeRole::CoreAndShell,
                    optional: false,
                },
            ],
            ..ConsensusConfig::default()
        };

        let ws = ConsensusWorkspace::fit(&by_idx, &cfg).expect("workspace");
        let u_core_w: Vec<f32> = (0..k).map(|i| 0.15 * (i as f32 + 1.0)).collect();
        let w_sa: Vec<f32> = (0..da).map(|i| -0.07 + 0.01 * (i as f32)).collect();
        let w_sb: Vec<f32> = (0..db).map(|i| 0.05 - 0.008 * (i as f32)).collect();
        let (native_w, bias_off) = ws.fold_spectral_weights(&u_core_w, &[&w_sa, &w_sb]);

        for i in 0..10 {
            let iri = format!("https://subtexture.org/acme/studio/pan/Image/sp_{i:04}");
            let va = &vecs_a[&iri];
            let vb = &vecs_b[&iri];
            let mut m = HashMap::new();
            m.insert("a", va.as_slice());
            m.insert("b", vb.as_slice());
            let (u_core, resids, _) = ws.project_spectral_image(&m).expect("project_spectral");

            // 1. Exact Pythagorean isometry: ||u_core||^2 + ||s_a||^2 + ||s_b||^2 == ||x_a^c||^2 + ||x_b^c||^2.
            let centered_energy: f64 = va
                .iter()
                .zip(&ws.spokes[0].mean)
                .map(|(x, mu)| ((x - mu) as f64).powi(2))
                .sum::<f64>()
                + vb.iter()
                    .zip(&ws.spokes[1].mean)
                    .map(|(x, mu)| ((x - mu) as f64).powi(2))
                    .sum::<f64>();
            let spectral_energy: f64 = u_core.iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
                + resids[0].iter().map(|&x| (x as f64).powi(2)).sum::<f64>()
                + resids[1].iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
            assert!(
                (centered_energy - spectral_energy).abs() < 1e-4,
                "isometry mismatch: centered={centered_energy} spectral={spectral_energy}"
            );

            // 2. Exact analytical folding back to native coordinates.
            let virtual_logit: f64 = u_core_w
                .iter()
                .zip(&u_core)
                .map(|(&w, &z)| (w as f64) * (z as f64))
                .sum::<f64>()
                + w_sa
                    .iter()
                    .zip(&resids[0])
                    .map(|(&w, &z)| (w as f64) * (z as f64))
                    .sum::<f64>()
                + w_sb
                    .iter()
                    .zip(&resids[1])
                    .map(|(&w, &z)| (w as f64) * (z as f64))
                    .sum::<f64>();
            let folded_logit: f64 = native_w[0]
                .iter()
                .zip(va)
                .map(|(&w, &x)| (w as f64) * (x as f64))
                .sum::<f64>()
                + native_w[1]
                    .iter()
                    .zip(vb)
                    .map(|(&w, &x)| (w as f64) * (x as f64))
                    .sum::<f64>()
                + (bias_off as f64);
            assert!(
                (virtual_logit - folded_logit).abs() < 1e-4,
                "folding mismatch: virtual={virtual_logit} folded={folded_logit}"
            );
        }
    }
}
