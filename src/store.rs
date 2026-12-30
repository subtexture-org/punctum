//! Per-soul Punctum store (`<soul>/.punctum/_ignore/`):
//!   1. Append-only N-Quads trial log (`trials/YYYY-MM-DD.nq`) + Oxigraph (`oxigraph/`)
//!      with `<punctum/NamedGraph/trials>` and `<punctum/NamedGraph/landscape>`
//!      described in the unnamed graph (`punctum:NamedGraph`, `owner`, `visibility`).
//!   2. In-memory live score table backed by binary/JSON sidecars (`models/scores.json`),
//!      joined dynamically into SPARQL via `SERVICE <https://subtexture.org/ontology/punctum/score>`
//!      (`ScoreServiceHandler`) so rapid swipe retraining never rewrites 250k+ graph triples.

use crate::model::{
    binary_entropy_normalized, ImageScore, TrialFormat, TrialOutcome, TrialRecord,
};
use chrono::{DateTime, FixedOffset, Local};
use oxigraph::io::{RdfFormat, RdfParser, RdfSerializer};
use oxigraph::model::{
    GraphName, Literal, NamedNode, NamedOrBlankNode, Quad, Term, Triple,
};
use oxigraph::sparql::{QuerySolution, QuerySolutionIter, ServiceHandler, SparqlEvaluator, Variable};
use oxigraph::store::Store;
use oxiri::Iri;
use rand::Rng;
use spargebra::algebra::GraphPattern;
use spargebra::term::{NamedNodePattern, TermPattern, TriplePattern};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

pub const PUNCTUM_NS: &str = "https://subtexture.org/ontology/punctum/";
pub const SCORE_SERVICE_IRI: &str = "https://subtexture.org/ontology/punctum/score";

pub fn now() -> DateTime<FixedOffset> {
    Local::now().fixed_offset()
}

pub fn new_id() -> String {
    let ts = Local::now().format("%Y%m%d-%H%M%S");
    let mut rng = rand::thread_rng();
    let alphabet = b"23456789abcdefghjkmnpqrstuvwxyz";
    let suffix: String = (0..8)
        .map(|_| alphabet[rng.gen_range(0..alphabet.len())] as char)
        .collect();
    format!("{ts}-{suffix}")
}

pub const DEFAULT_AXES: &[(&str, &str, &str)] = &[
    ("punctum", "Punctum", "Which do I prefer overall?"),
    ("aesthetic", "Aesthetic", "Which is more beautiful / aesthetically striking?"),
    ("technical", "Technical", "Which is more technically correct?"),
    ("narrative", "Narrative Quality", "Which has stronger narrative quality?"),
    ("emotional-intensity", "Emotional Intensity", "Which has stronger emotional intensity?"),
    ("arousal", "Arousal", "Which has stronger arousal?"),
    ("weirdness", "Weirdness", "Which celebrates AI weirdness more?"),
];

pub fn canonical_axis_slug(axis_id: &str) -> String {
    let trimmed = axis_id
        .trim()
        .trim_start_matches('<')
        .trim_end_matches('>');
    let last = trimmed.rsplit('/').next().unwrap_or(trimmed).trim();
    if last.is_empty() {
        "punctum".to_string()
    } else {
        last.to_ascii_lowercase()
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AxisRescoreRecord {
    pub last_full_rescore_at: String,
    pub trials_at_last_rescore: usize,
    pub scored_images: usize,
    pub pan_stores_scored: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_scaling: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cv_accuracy: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cv_pairs: Option<usize>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AblationVariantResult {
    pub variant: String,
    pub scaling_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_accuracy: Option<f64>,
    pub cv_pairs: usize,
    pub core_dim: usize,
    pub shell_dim: usize,
    pub anchors_used: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_anchor_cosine: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub holdout_cosine: Option<f64>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AblationReport {
    pub axis: String,
    pub trials: usize,
    pub indexes: Vec<String>,
    pub variants: Vec<AblationVariantResult>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct Krea2TapCalibrationEntry {
    pub tap_index: usize,
    pub layer_index: usize,
    pub report: crate::consensus::ExternalSpokeCalibrationReport,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct Krea2LiveCalibrationReport {
    pub axis: String,
    pub text_source: String,
    pub pool: String,
    pub anchors_considered: usize,
    pub anchors_with_text: usize,
    pub batches_encoded: usize,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_tap_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_layer_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_holdout_cosine: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_prompt_duel_accuracy: Option<f64>,
    pub multi_tap_steer_map_json: String,
    pub taps: Vec<Krea2TapCalibrationEntry>,
}

pub fn next_rescore_at_trial(count: usize) -> usize {
    if count < 3 {
        3
    } else if count < 25 {
        count + 1
    } else {
        ((count / 10) + 1) * 10
    }
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AxisSummary {
    pub id: String,
    pub slug: String,
    pub title: String,
    pub prompt: String,
    pub trials: usize,
    pub scored_images: usize,
    pub has_model: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_full_rescore_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_scaling: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_pairs: Option<usize>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AxisStatus {
    pub slug: String,
    pub title: String,
    pub trials: usize,
    pub scored_images: usize,
    pub has_model: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_full_rescore_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trials_at_last_rescore: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pan_stores_scored: Option<usize>,
    pub next_rescore_at_trial: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_scaling: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_pairs: Option<usize>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct TextNeighborScore {
    pub image_id: String,
    pub similarity: f64,
    pub global_score: f64,
    pub store_percentile: f64,
    pub uncertainty: f64,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct TextScoreEstimate {
    pub axis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_scaling: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_accuracy: Option<f64>,
    pub requested_k: usize,
    pub matched_neighbors: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_store_percentile: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_global_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neighborhood_percentile_std: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_similarity: Option<f64>,
    pub novelty: f64,
    pub neighbors: Vec<TextNeighborScore>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct DefeatedCandidate {
    pub image_id: String,
    pub slot_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub global_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store_percentile: Option<f64>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct WinRow {
    pub trial_id: String,
    pub created_date: String,
    pub trial_format: TrialFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_strategy: Option<crate::model::SamplingStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_milliseconds: Option<i64>,
    pub winner_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner_global_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner_store_percentile: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner_uncertainty: Option<f64>,
    pub defeated: Vec<DefeatedCandidate>,
}

#[derive(Clone, Debug, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct WinsResponse {
    pub axis: String,
    pub total_matching_trials: usize,
    pub unique_winners: usize,
    pub wins: Vec<WinRow>,
}

#[derive(Clone, Debug, Default)]
struct RepoAccessMeta {
    genesis: Option<String>,
    visibility: Option<tessera::Visibility>,
    readable_by: Vec<String>,
}

fn collect_yaml_strings(val: Option<&serde_yaml::Value>, out: &mut Vec<String>) {
    let Some(v) = val else { return };
    match v {
        serde_yaml::Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
                out.push(trimmed.to_string());
            }
        }
        serde_yaml::Value::Sequence(seq) => {
            for item in seq {
                if let Some(s) = item.as_str() {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
                        out.push(trimmed.to_string());
                    }
                }
            }
        }
        _ => {}
    }
}

fn read_repo_access_meta(root: &Path) -> RepoAccessMeta {
    let path = root.join(".lex/repo.yml");
    let Ok(raw) = fs::read_to_string(&path) else {
        return RepoAccessMeta::default();
    };
    let Ok(yml) = serde_yaml::from_str::<serde_yaml::Value>(&raw) else {
        return RepoAccessMeta {
            genesis: None,
            visibility: Some(tessera::Visibility::Private),
            readable_by: Vec::new(),
        };
    };
    let genesis = yml
        .get("genesis_sha")
        .or_else(|| yml.get("genesis"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let mut readable_by = Vec::new();
    collect_yaml_strings(yml.get("readable_by"), &mut readable_by);
    collect_yaml_strings(yml.get("readableBy"), &mut readable_by);

    let raw_vis = if let Some(v) = yml.get("visibility") {
        v.as_str().map(str::trim)
    } else if let Some(acc) = yml.get("access") {
        if let Some(s) = acc.as_str() {
            Some(s.trim())
        } else {
            collect_yaml_strings(acc.get("readable_by"), &mut readable_by);
            collect_yaml_strings(acc.get("readableBy"), &mut readable_by);
            acc.get("visibility").and_then(|v| v.as_str()).map(str::trim)
        }
    } else {
        None
    };

    let visibility = raw_vis.map(|s| {
        tessera::Visibility::parse(Some(s)).unwrap_or(tessera::Visibility::Private)
    });

    RepoAccessMeta {
        genesis,
        visibility,
        readable_by,
    }
}

pub fn is_safe_slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && !s.contains("..")
        && s.bytes().next().is_some_and(|b| b.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Persistent registry entry for standalone judge stores created via `POST /punctum/stores`
/// (`<judges_dir>/stores.json`), allowing custom study roots outside `<judges_dir>/<org>/<store>`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegisteredJudgeStore {
    pub org: String,
    pub store: String,
    pub root: PathBuf,
}

const REGISTERED_JUDGES_FILE: &str = "stores.json";

pub fn load_registered_judges(judges_dir: &Path) -> Vec<RegisteredJudgeStore> {
    let path = judges_dir.join(REGISTERED_JUDGES_FILE);
    let Ok(text) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<RegisteredJudgeStore>>(&text).unwrap_or_default()
}

pub fn upsert_registered_judge(
    judges_dir: &Path,
    entry: RegisteredJudgeStore,
) -> anyhow::Result<()> {
    fs::create_dir_all(judges_dir)?;
    let mut list = load_registered_judges(judges_dir);
    if let Some(existing) = list
        .iter_mut()
        .find(|e| e.org == entry.org && e.store == entry.store)
    {
        existing.root = entry.root;
    } else {
        list.push(entry);
    }
    let path = judges_dir.join(REGISTERED_JUDGES_FILE);
    let tmp = judges_dir.join(".stores.json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(&list)?)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn remove_registered_judge(
    judges_dir: &Path,
    org: &str,
    store: &str,
) -> anyhow::Result<bool> {
    let list = load_registered_judges(judges_dir);
    let before = list.len();
    let kept: Vec<RegisteredJudgeStore> = list
        .into_iter()
        .filter(|e| !(e.org == org && e.store == store))
        .collect();
    if kept.len() == before {
        return Ok(false);
    }
    fs::create_dir_all(judges_dir)?;
    let path = judges_dir.join(REGISTERED_JUDGES_FILE);
    let tmp = judges_dir.join(".stores.json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(&kept)?)?;
    fs::rename(&tmp, &path)?;
    Ok(true)
}

/// Split a substrate-qualified judge store name (`<owner>-on-<substrate>`, e.g.
/// `alice-on-gemini` or `base-on-claude`) into `(owner, substrate)` when both
/// segments are valid ASCII slugs.
pub fn parse_substrate_store_name(name: &str) -> Option<(&str, &str)> {
    let (owner, substrate) = name.split_once("-on-")?;
    if is_safe_slug(owner) && is_safe_slug(substrate) {
        Some((owner, substrate))
    } else {
        None
    }
}

pub struct PunctumStore {
    pub org: String,
    pub name: String,
    /// Owning store/soul name for `tessera` auth checks (equals `name` for primary stores,
    /// or `<squaddie>` for `<squaddie>-on-<substrate>` judge profiles).
    pub auth_owner: String,
    pub base: String,
    pub root: PathBuf,
    pub genesis: Option<String>,
    pub data_dir: PathBuf,
    pub store: Store,
    pub trials_graph: NamedNode,
    pub landscape_graph: NamedNode,
    /// Default (`punctum`) axis live score table for `SERVICE punctum:score` and `/punctum/health`.
    pub scores: Arc<RwLock<HashMap<String, ImageScore>>>,
    /// Per-axis live score tables keyed by canonical axis slug (`punctum`, `beauty`, `technical`, `emotional`, ...).
    pub scores_by_axis: Arc<RwLock<HashMap<String, HashMap<String, ImageScore>>>>,
    pub trials_log: Arc<RwLock<Vec<TrialRecord>>>,
    /// Trained multi-index probes keyed by `(axis_slug, ordered_active_index_names)`.
    pub probes: Arc<RwLock<HashMap<(String, Vec<String>), crate::probe::TrainedProbe>>>,
    /// Persisted full-database rescore metadata per axis (`models/rescore-status.json`).
    pub rescore_status: Arc<RwLock<HashMap<String, AxisRescoreRecord>>>,
}

impl PunctumStore {
    /// Open or initialize `<root>/.punctum/_ignore/` for `(org, name)`.
    pub fn open(org: impl Into<String>, name: impl Into<String>, root: &Path) -> anyhow::Result<Self> {
        let name = name.into();
        let data_dir = root.join(".punctum/_ignore");
        Self::open_with_dirs(org, name.clone(), name, root, data_dir)
    }

    /// Open or initialize a substrate-qualified judge store (`<owner>-on-<substrate>` or
    /// `base-on-<substrate>`) at an explicit `data_dir` while checking ownership against `auth_owner`.
    pub fn open_substrate(
        org: impl Into<String>,
        name: impl Into<String>,
        auth_owner: impl Into<String>,
        owner_root: &Path,
        data_dir: PathBuf,
    ) -> anyhow::Result<Self> {
        Self::open_with_dirs(org, name, auth_owner, owner_root, data_dir)
    }

    fn open_with_dirs(
        org: impl Into<String>,
        name: impl Into<String>,
        auth_owner: impl Into<String>,
        root: &Path,
        data_dir: PathBuf,
    ) -> anyhow::Result<Self> {
        let org = org.into();
        let name = name.into();
        let auth_owner = auth_owner.into();
        let base = format!("https://subtexture.org/{org}/{name}/");
        let oxi_dir = data_dir.join("oxigraph");
        let trials_dir = data_dir.join("trials");
        let models_dir = data_dir.join("models");
        fs::create_dir_all(&oxi_dir)?;
        fs::create_dir_all(&trials_dir)?;
        fs::create_dir_all(&models_dir)?;

        let store = Store::open(&oxi_dir)?;
        let trials_graph = NamedNode::new(format!("{base}punctum/NamedGraph/trials"))?;
        let landscape_graph = NamedNode::new(format!("{base}punctum/NamedGraph/landscape"))?;
        let soul_iri = NamedNode::new(format!("https://subtexture.org/{org}/{auth_owner}/soul/Soul/{auth_owner}"))?;

        let rdf_type = NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")?;
        let ng_class = NamedNode::new(format!("{PUNCTUM_NS}NamedGraph"))?;
        let p_owner = NamedNode::new(format!("{PUNCTUM_NS}owner"))?;
        let p_vis = NamedNode::new(format!("{PUNCTUM_NS}visibility"))?;
        let p_readable_by = NamedNode::new(format!("{PUNCTUM_NS}readableBy"))?;

        let repo_meta = read_repo_access_meta(root);
        let trials_default_vis = repo_meta
            .visibility
            .unwrap_or(tessera::Visibility::Private)
            .as_str();

        // Describe both named graphs in the store's unnamed graph (Subtexture Standard §6):
        // - `trials` defaults to `.lex/repo.yml` `visibility`/`access` when present, else `private`.
        // - `landscape` defaults to `shared` with `readableBy <https://subtexture.org/{org}>`
        //   so peers in the same org can read advisory regions/axes under tessera::check_read.
        for (g, default_vis) in [(&trials_graph, trials_default_vis), (&landscape_graph, "shared")] {
            let subj = NamedOrBlankNode::NamedNode(g.clone());
            store.insert(&Quad::new(
                subj.clone(),
                rdf_type.clone(),
                Term::NamedNode(ng_class.clone()),
                GraphName::DefaultGraph,
            ))?;
            store.insert(&Quad::new(
                subj.clone(),
                p_owner.clone(),
                Term::NamedNode(soul_iri.clone()),
                GraphName::DefaultGraph,
            ))?;
            if store
                .quads_for_pattern(Some((&subj).into()), Some((&p_vis).into()), None, Some(GraphName::DefaultGraph.as_ref()))
                .next()
                .is_none()
            {
                store.insert(&Quad::new(
                    subj.clone(),
                    p_vis.clone(),
                    Term::Literal(Literal::new_simple_literal(default_vis)),
                    GraphName::DefaultGraph,
                ))?;
            }
            if default_vis == "shared" && org != "default" {
                if store
                    .quads_for_pattern(
                        Some((&subj).into()),
                        Some((&p_readable_by).into()),
                        None,
                        Some(GraphName::DefaultGraph.as_ref()),
                    )
                    .next()
                    .is_none()
                {
                    if let Ok(squad_iri) = NamedNode::new(format!("https://subtexture.org/{org}")) {
                        store.insert(&Quad::new(
                            subj,
                            p_readable_by.clone(),
                            Term::NamedNode(squad_iri),
                            GraphName::DefaultGraph,
                        ))?;
                    }
                }
            }
        }

        // Ensure starter axes exist in `<NamedGraph/landscape>`.
        let axis_class = NamedNode::new(format!("{PUNCTUM_NS}Axis"))?;
        let p_id = NamedNode::new(format!("{PUNCTUM_NS}id"))?;
        let p_title = NamedNode::new(format!("{PUNCTUM_NS}title"))?;
        let p_desc = NamedNode::new(format!("{PUNCTUM_NS}description"))?;
        let lg = GraphName::NamedNode(landscape_graph.clone());
        for &(slug, title, prompt) in DEFAULT_AXES {
            let axis_iri = NamedNode::new(format!("{base}punctum/Axis/{slug}"))?;
            store.insert(&Quad::new(
                axis_iri.clone(),
                rdf_type.clone(),
                Term::NamedNode(axis_class.clone()),
                lg.clone(),
            ))?;
            store.insert(&Quad::new(
                axis_iri.clone(),
                p_id.clone(),
                Term::NamedNode(axis_iri.clone()),
                lg.clone(),
            ))?;
            store.insert(&Quad::new(
                axis_iri.clone(),
                p_title.clone(),
                Term::Literal(Literal::new_simple_literal(title)),
                lg.clone(),
            ))?;
            store.insert(&Quad::new(
                axis_iri,
                p_desc.clone(),
                Term::Literal(Literal::new_simple_literal(prompt)),
                lg.clone(),
            ))?;
        }

        let scores_path = models_dir.join("scores.json");
        let loaded_scores: HashMap<String, ImageScore> = if scores_path.exists() {
            serde_json::from_str(&fs::read_to_string(&scores_path)?).unwrap_or_default()
        } else {
            HashMap::new()
        };
        let mut loaded_by_axis: HashMap<String, HashMap<String, ImageScore>> = HashMap::new();
        if !loaded_scores.is_empty() {
            loaded_by_axis.insert("punctum".to_string(), loaded_scores.clone());
        }
        if let Ok(entries) = fs::read_dir(&models_dir) {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let Some(s) = fname.to_str() else { continue };
                if let Some(rest) = s.strip_prefix("scores-").and_then(|r| r.strip_suffix(".json")) {
                    if !rest.is_empty() {
                        if let Ok(raw) = fs::read_to_string(entry.path()) {
                            if let Ok(map) = serde_json::from_str::<HashMap<String, ImageScore>>(&raw) {
                                loaded_by_axis.insert(rest.to_string(), map);
                            }
                        }
                    }
                }
            }
        }

        let trials_jsonl = trials_dir.join("trials.jsonl");
        let is_substrate_judge = parse_substrate_store_name(&name).is_some();
        let mut loaded_trials = Vec::new();
        if trials_jsonl.exists() {
            if let Ok(raw) = fs::read_to_string(&trials_jsonl) {
                for line in raw.lines() {
                    if let Ok(mut rec) = serde_json::from_str::<TrialRecord>(line) {
                        if is_substrate_judge {
                            rec.is_afk = rec.decision_milliseconds.is_some_and(|ms| ms > 600_000);
                        }
                        loaded_trials.push(rec);
                    }
                }
            }
        }

        // Rebuild Oxigraph `<NamedGraph/trials>` from durable `.nq` ledgers whenever
        // `.punctum/_ignore/oxigraph/` was wiped or freshly initialized over existing `.nq` files.
        let tg_ref = GraphName::NamedNode(trials_graph.clone());
        let has_trial_quads = store
            .quads_for_pattern(None, None, None, Some(tg_ref.as_ref()))
            .next()
            .is_some();
        if !has_trial_quads {
            if let Ok(entries) = fs::read_dir(&trials_dir) {
                let mut nq_paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("nq"))
                    .collect();
                nq_paths.sort();
                for nq_path in nq_paths {
                    if let Ok(bytes) = fs::read(&nq_path) {
                        for quad in RdfParser::from_format(RdfFormat::NQuads).for_slice(&bytes).flatten() {
                            let _ = store.insert(&quad);
                        }
                    }
                }
            }
        }

        let rescore_status_path = models_dir.join("rescore-status.json");
        let mut loaded_rescore_status: HashMap<String, AxisRescoreRecord> =
            if rescore_status_path.exists() {
                fs::read_to_string(&rescore_status_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default()
            } else {
                HashMap::new()
            };
        // Seed timestamp from cached score file mtime if rescore-status.json doesn't have an axis yet.
        for (axis_slug, scores_map) in &loaded_by_axis {
            if !scores_map.is_empty() && !loaded_rescore_status.contains_key(axis_slug) {
                let path = if axis_slug == "punctum" {
                    models_dir.join("scores.json")
                } else {
                    models_dir.join(format!("scores-{axis_slug}.json"))
                };
                if let Ok(mtime) = fs::metadata(&path).and_then(|m| m.modified()) {
                    let dt: chrono::DateTime<chrono::Utc> = mtime.into();
                    let trials_cnt = loaded_trials
                        .iter()
                        .filter(|t| canonical_axis_slug(&t.axis_id) == *axis_slug)
                        .count();
                    loaded_rescore_status.insert(
                        axis_slug.clone(),
                        AxisRescoreRecord {
                            last_full_rescore_at: dt.to_rfc3339(),
                            trials_at_last_rescore: trials_cnt,
                            scored_images: scores_map.len(),
                            pan_stores_scored: 0,
                            probe_scaling: None,
                            cv_accuracy: None,
                            cv_pairs: None,
                        },
                    );
                }
            }
        }

        Ok(Self {
            org,
            name,
            auth_owner,
            base,
            root: root.to_path_buf(),
            genesis: repo_meta.genesis,
            data_dir,
            store,
            trials_graph,
            landscape_graph,
            scores: Arc::new(RwLock::new(loaded_scores)),
            scores_by_axis: Arc::new(RwLock::new(loaded_by_axis)),
            trials_log: Arc::new(RwLock::new(loaded_trials)),
            probes: Arc::new(RwLock::new(HashMap::new())),
            rescore_status: Arc::new(RwLock::new(loaded_rescore_status)),
        })
    }

    pub fn store_slug(&self) -> String {
        format!("{}/{}", self.org, self.name)
    }

    /// Canonical [`tessera::StoreIdentity`] for ownership and write gates.
    pub fn store_identity(&self) -> tessera::StoreIdentity<'_> {
        tessera::StoreIdentity::new(&self.org, &self.auth_owner)
            .with_genesis(self.genesis.as_deref())
    }

    /// Owning Soul IRI (`https://subtexture.org/{org}/{auth_owner}/soul/Soul/{auth_owner}`), or
    /// `None` for an ownerless standalone `default/default` store.
    pub fn owner_soul_iri(&self) -> Option<String> {
        if self.org == "default"
            && self.genesis.is_none()
            && !self.root.join(".lex/repo.yml").exists()
        {
            return None;
        }
        Some(format!(
            "https://subtexture.org/{}/{}/soul/Soul/{}",
            self.org, self.auth_owner, self.auth_owner
        ))
    }

    /// Non-data ACL descriptors (`graphs[]`) for `GET /punctum/stores` and
    /// `tessera::check_store_read`, reading `<repo>/.lex/repo.yml` `visibility` /
    /// `access` when present and defaulting to [`tessera::Visibility::Private`].
    pub fn graphs(&self) -> Vec<tessera::GraphDescriptor> {
        let meta = read_repo_access_meta(&self.root);
        let visibility = meta.visibility.unwrap_or(tessera::Visibility::Private);
        let mut readable_by = meta.readable_by;

        if visibility == tessera::Visibility::Shared {
            if let Ok(p_rb) = NamedNode::new(format!("{PUNCTUM_NS}readableBy")) {
                let subj = NamedOrBlankNode::NamedNode(self.trials_graph.clone());
                for quad in self
                    .store
                    .quads_for_pattern(
                        Some((&subj).into()),
                        Some((&p_rb).into()),
                        None,
                        Some(GraphName::DefaultGraph.as_ref()),
                    )
                    .flatten()
                {
                    let candidate = match quad.object {
                        Term::NamedNode(nn) => Some(nn.into_string()),
                        Term::Literal(lit) => Some(lit.value().trim().to_string()),
                        _ => None,
                    };
                    if let Some(iri) = candidate.filter(|s| !s.is_empty()) {
                        if !readable_by.iter().any(|x| x == &iri) {
                            readable_by.push(iri);
                        }
                    }
                }
            }
        }

        let owner = self.owner_soul_iri();
        let mut landscape_rb = Vec::new();
        if self.org != "default" {
            landscape_rb.push(format!("https://subtexture.org/{}", self.org));
        }

        vec![
            tessera::GraphDescriptor {
                graph: self.trials_graph.as_str().to_string(),
                kind: Some("trials".to_string()),
                owner: owner.clone(),
                visibility,
                readable_by,
            },
            tessera::GraphDescriptor {
                graph: self.landscape_graph.as_str().to_string(),
                kind: Some("landscape".to_string()),
                owner,
                visibility: tessera::Visibility::Shared,
                readable_by: landscape_rb,
            },
        ]
    }

    pub fn resolve_iri(&self, raw: &str, default_class: &str) -> anyhow::Result<NamedNode> {
        let trimmed = raw.trim().trim_start_matches('<').trim_end_matches('>');
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            Ok(NamedNode::new(trimmed)?)
        } else if trimmed.contains('/') {
            Ok(NamedNode::new(format!("{}{}", self.base, trimmed.trim_start_matches('/')))?)
        } else {
            Ok(NamedNode::new(format!("{}punctum/{default_class}/{trimmed}", self.base))?)
        }
    }

    /// Record an immutable Trial: appends N-Quads to `trials/YYYY-MM-DD.nq`, inserts
    /// into Oxigraph `<NamedGraph/trials>` (including RDF 1.2 triple-term candidate
    /// annotations), and updates online running scores in memory.
    pub fn record_trial(&self, trial: &TrialRecord) -> anyhow::Result<NamedNode> {
        let expected = trial.trial_format.expected_candidates();
        if trial.candidates.len() != expected {
            anyhow::bail!(
                "trialFormat {} requires {} candidates, got {}",
                trial.trial_format.as_str(),
                expected,
                trial.candidates.len()
            );
        }

        let trial_node = self.resolve_iri(&trial.id, "Trial")?;
        let axis_node = self.resolve_iri(&trial.axis_id, "Axis")?;
        let g = GraphName::NamedNode(self.trials_graph.clone());

        let nn = |local: &str| NamedNode::new(format!("{PUNCTUM_NS}{local}"));
        let rdf_type = NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")?;
        let xsd_dt = NamedNode::new("http://www.w3.org/2001/XMLSchema#dateTime")?;
        let xsd_int = NamedNode::new("http://www.w3.org/2001/XMLSchema#integer")?;
        let xsd_double = NamedNode::new("http://www.w3.org/2001/XMLSchema#double")?;

        let mut quads = Vec::new();
        let subj = NamedOrBlankNode::NamedNode(trial_node.clone());

        quads.push(Quad::new(subj.clone(), rdf_type, Term::NamedNode(nn("Trial")?), g.clone()));
        quads.push(Quad::new(subj.clone(), nn("id")?, Term::NamedNode(trial_node.clone()), g.clone()));
        quads.push(Quad::new(subj.clone(), nn("relatedToId")?, Term::NamedNode(axis_node), g.clone()));
        if let Some(run_id) = &trial.run_id {
            let run_node = self.resolve_iri(run_id, "Run")?;
            quads.push(Quad::new(subj.clone(), nn("relatedToId")?, Term::NamedNode(run_node), g.clone()));
        }
        if let Some(stim_id) = &trial.stimulus_id {
            let stim_node = self.resolve_iri(stim_id, "Stimulus")?;
            quads.push(Quad::new(subj.clone(), nn("relatedToId")?, Term::NamedNode(stim_node), g.clone()));
        }
        quads.push(Quad::new(
            subj.clone(),
            nn("author")?,
            Term::Literal(Literal::new_simple_literal(&trial.author)),
            g.clone(),
        ));
        quads.push(Quad::new(
            subj.clone(),
            nn("trialFormat")?,
            Term::Literal(Literal::new_simple_literal(trial.trial_format.as_str())),
            g.clone(),
        ));
        quads.push(Quad::new(
            subj.clone(),
            nn("trialOutcome")?,
            Term::Literal(Literal::new_simple_literal(trial.trial_outcome.as_str())),
            g.clone(),
        ));
        quads.push(Quad::new(
            subj.clone(),
            nn("createdDate")?,
            Term::Literal(Literal::new_typed_literal(trial.created_date.to_rfc3339(), xsd_dt)),
            g.clone(),
        ));
        quads.push(Quad::new(
            subj.clone(),
            nn("isAfk")?,
            Term::Literal(Literal::from(trial.is_afk)),
            g.clone(),
        ));

        if let Some(strat) = trial.sampling_strategy {
            quads.push(Quad::new(
                subj.clone(),
                nn("samplingStrategy")?,
                Term::Literal(Literal::new_simple_literal(strat.as_str())),
                g.clone(),
            ));
        }
        if let Some(ms) = trial.decision_milliseconds {
            quads.push(Quad::new(
                subj.clone(),
                nn("decisionMilliseconds")?,
                Term::Literal(Literal::new_typed_literal(ms.to_string(), xsd_int.clone())),
                g.clone(),
            ));
        }

        let rdf_reifies = NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#reifies")?;
        let p_cand = nn("candidateId")?;
        let p_slot = nn("slotIndex")?;
        let p_prior = nn("priorScore")?;
        let mut candidate_iris = Vec::with_capacity(trial.candidates.len());

        for cand in &trial.candidates {
            let img_node = self.resolve_iri(&cand.image_id, "Image")?;
            candidate_iris.push(img_node.as_str().to_string());
            let base_triple = Triple::new(
                subj.clone(),
                p_cand.clone(),
                Term::NamedNode(img_node),
            );
            quads.push(Quad::new(
                base_triple.subject.clone(),
                base_triple.predicate.clone(),
                base_triple.object.clone(),
                g.clone(),
            ));
            // W3C RDF 1.2 reification (`<trial/slot/k> rdf:reifies <<( ?trial punctum:candidateId ?img )>>`)
            // carrying display slotIndex and priorScore with a deterministic reifier IRI.
            let slot_reifier = NamedOrBlankNode::NamedNode(NamedNode::new(format!(
                "{}/slot/{}",
                trial_node.as_str(),
                cand.slot_index
            ))?);
            quads.push(Quad::new(
                slot_reifier.clone(),
                rdf_reifies.clone(),
                Term::Triple(Box::new(base_triple)),
                g.clone(),
            ));
            quads.push(Quad::new(
                slot_reifier.clone(),
                p_slot.clone(),
                Term::Literal(Literal::new_typed_literal(cand.slot_index.to_string(), xsd_int.clone())),
                g.clone(),
            ));
            if let Some(prior) = cand.prior_score {
                quads.push(Quad::new(
                    slot_reifier,
                    p_prior.clone(),
                    Term::Literal(Literal::new_typed_literal(format!("{prior:.6}"), xsd_double.clone())),
                    g.clone(),
                ));
            }
        }

        let resolved_winner = if let Some(w) = &trial.winner_id {
            let win_node = self.resolve_iri(w, "Image")?;
            let win_str = win_node.as_str().to_string();
            quads.push(Quad::new(subj, nn("winnerId")?, Term::NamedNode(win_node), g));
            Some(win_str)
        } else {
            None
        };

        // 1. Append to daily `.nq` ledger first (durable ground truth).
        let day_file = self
            .data_dir
            .join("trials")
            .join(format!("{}.nq", trial.created_date.format("%Y-%m-%d")));
        let mut serialized = Vec::new();
        {
            let mut ser = RdfSerializer::from_format(RdfFormat::NQuads).for_writer(&mut serialized);
            for q in &quads {
                ser.serialize_quad(q)?;
            }
            ser.finish()?;
        }
        let mut f = OpenOptions::new().create(true).append(true).open(day_file)?;
        f.write_all(&serialized)?;

        // 1b. Append canonical JSONL line for fast probe retraining across restarts.
        let mut normalized = trial.clone();
        for (c, iri) in normalized.candidates.iter_mut().zip(candidate_iris.iter()) {
            c.image_id = iri.clone();
        }
        normalized.winner_id = resolved_winner.clone();
        let jsonl_path = self.data_dir.join("trials/trials.jsonl");
        let mut jf = OpenOptions::new().create(true).append(true).open(jsonl_path)?;
        writeln!(jf, "{}", serde_json::to_string(&normalized)?)?;
        if let Ok(mut log) = self.trials_log.write() {
            log.push(normalized);
        }

        // 2. Insert into Oxigraph.
        for q in &quads {
            self.store.insert(q)?;
        }

        // 3. Update online Plackett-Luce / Bernoulli score sidecar for immediate feedback on default axis.
        if canonical_axis_slug(&trial.axis_id) == "punctum" {
            self.apply_online_score_step(
                trial.trial_format,
                trial.trial_outcome,
                &candidate_iris,
                resolved_winner.as_deref(),
            )?;
        }

        Ok(trial_node)
    }

    pub fn judged_iris(&self) -> HashSet<String> {
        self.judged_iris_for_axis("punctum")
    }

    pub fn judged_iris_for_axis(&self, axis: &str) -> HashSet<String> {
        let target = canonical_axis_slug(axis);
        let mut out = HashSet::new();
        if let Ok(log) = self.trials_log.read() {
            for t in log.iter() {
                if canonical_axis_slug(&t.axis_id) == target {
                    for c in &t.candidates {
                        out.insert(c.image_id.clone());
                    }
                }
            }
        }
        out
    }

    /// Unique candidate IRIs skipped by this judge across *all* axes, ordered most-recent-first.
    /// Prevents skipped images and their embedding-space neighborhoods from resurfacing across axes.
    pub fn skipped_iris_all_axes(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        if let Ok(log) = self.trials_log.read() {
            for t in log.iter().rev() {
                if t.trial_outcome == TrialOutcome::Skipped {
                    for c in &t.candidates {
                        if seen.insert(c.image_id.clone()) {
                            out.push(c.image_id.clone());
                        }
                    }
                }
            }
        }
        out
    }

    pub fn trial_count_for_axis(&self, axis: &str) -> usize {
        let target = canonical_axis_slug(axis);
        self.trials_log
            .read()
            .map(|l| {
                l.iter()
                    .filter(|t| canonical_axis_slug(&t.axis_id) == target)
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn is_known_axis(&self, axis: &str) -> bool {
        let slug = canonical_axis_slug(axis);
        if DEFAULT_AXES.iter().any(|(s, _, _)| *s == slug) {
            return true;
        }
        self.trials_log
            .read()
            .map(|l| l.iter().any(|t| canonical_axis_slug(&t.axis_id) == slug))
            .unwrap_or(false)
    }

    pub fn known_axis_slugs(&self) -> Vec<String> {
        self.list_axes().into_iter().map(|a| a.slug).collect()
    }

    pub fn status_snapshot(&self) -> (Option<String>, Vec<AxisStatus>) {
        let summaries = self.list_axes();
        let status_map = self
            .rescore_status
            .read()
            .map(|m| m.clone())
            .unwrap_or_default();
        let mut overall_last: Option<String> = None;
        let mut axes = Vec::with_capacity(summaries.len());
        for a in summaries {
            let rec = status_map.get(&a.slug);
            let last_at = rec.map(|r| r.last_full_rescore_at.clone());
            if let Some(ref ts) = last_at {
                if overall_last.as_ref().is_none_or(|cur| ts > cur) {
                    overall_last = Some(ts.clone());
                }
            }
            axes.push(AxisStatus {
                slug: a.slug,
                title: a.title,
                trials: a.trials,
                scored_images: a.scored_images,
                has_model: a.has_model,
                last_full_rescore_at: last_at,
                trials_at_last_rescore: rec.map(|r| r.trials_at_last_rescore),
                pan_stores_scored: rec.filter(|r| r.pan_stores_scored > 0).map(|r| r.pan_stores_scored),
                next_rescore_at_trial: next_rescore_at_trial(a.trials),
                probe_scaling: a.probe_scaling,
                cv_accuracy: a.cv_accuracy,
                cv_pairs: a.cv_pairs,
            });
        }
        (overall_last, axes)
    }

    pub fn list_axes(&self) -> Vec<AxisSummary> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        if let Ok(log) = self.trials_log.read() {
            for t in log.iter() {
                *counts.entry(canonical_axis_slug(&t.axis_id)).or_insert(0) += 1;
            }
        }
        let scores_snap = self
            .scores_by_axis
            .read()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.len())).collect::<HashMap<_, _>>())
            .unwrap_or_default();
        let mut probe_meta: HashMap<String, (String, Option<f64>, usize, usize)> = HashMap::new();
        if let Ok(p_guard) = self.probes.read() {
            for ((ax, idx_key), probe) in p_guard.iter() {
                let width = idx_key.len();
                let replace = probe_meta
                    .get(ax)
                    .is_none_or(|(_, _, _, best_w)| width > *best_w);
                if replace {
                    probe_meta.insert(
                        ax.clone(),
                        (
                            probe.scaling_version().to_string(),
                            probe.cv_accuracy(),
                            probe.cv_pairs(),
                            width,
                        ),
                    );
                }
            }
        }
        let rescore_snap = self
            .rescore_status
            .read()
            .map(|m| m.clone())
            .unwrap_or_default();

        let metrics_for = |slug: &str| -> (Option<String>, Option<String>, Option<f64>, Option<usize>) {
            let rec = rescore_snap.get(slug);
            let pm = probe_meta.get(slug);
            let last_at = rec.map(|r| r.last_full_rescore_at.clone());
            let scaling = rec
                .and_then(|r| r.probe_scaling.clone())
                .or_else(|| pm.map(|(s, _, _, _)| s.clone()));
            let cv_acc = rec
                .and_then(|r| r.cv_accuracy)
                .or_else(|| pm.and_then(|(_, acc, _, _)| *acc));
            let cv_n = rec
                .and_then(|r| r.cv_pairs)
                .or_else(|| pm.and_then(|(_, _, pairs, _)| (*pairs > 0).then_some(*pairs)));
            (last_at, scaling, cv_acc, cv_n)
        };

        let mut out = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for &(slug, title, prompt) in DEFAULT_AXES {
            seen.insert(slug.to_string());
            let trials = counts.get(slug).copied().unwrap_or(0);
            let scored_images = if slug == "punctum" {
                self.scores.read().map(|m| m.len()).unwrap_or(0)
            } else {
                scores_snap.get(slug).copied().unwrap_or(0)
            };
            let (last_full_rescore_at, probe_scaling, cv_accuracy, cv_pairs) = metrics_for(slug);
            out.push(AxisSummary {
                id: format!("{}punctum/Axis/{slug}", self.base),
                slug: slug.to_string(),
                title: title.to_string(),
                prompt: prompt.to_string(),
                trials,
                scored_images,
                has_model: probe_meta.contains_key(slug) && trials >= 5,
                last_full_rescore_at,
                probe_scaling,
                cv_accuracy,
                cv_pairs,
            });
        }
        // Include any custom user-created axes present in trials_log.
        let mut extras: Vec<String> = counts
            .keys()
            .filter(|k| !seen.contains(*k))
            .cloned()
            .collect();
        extras.sort();
        for slug in extras {
            let trials = counts.get(&slug).copied().unwrap_or(0);
            let scored_images = scores_snap.get(&slug).copied().unwrap_or(0);
            let (last_full_rescore_at, probe_scaling, cv_accuracy, cv_pairs) = metrics_for(&slug);
            out.push(AxisSummary {
                id: format!("{}punctum/Axis/{slug}", self.base),
                slug: slug.clone(),
                title: slug.clone(),
                prompt: format!("Which scores higher on {slug}?"),
                trials,
                scored_images,
                has_model: probe_meta.contains_key(&slug) && trials >= 5,
                last_full_rescore_at,
                probe_scaling,
                cv_accuracy,
                cv_pairs,
            });
        }
        out
    }

    pub fn snapshot_scores(&self) -> HashMap<String, ImageScore> {
        self.scores.read().map(|m| m.clone()).unwrap_or_default()
    }

    /// Retrain every axis that has at least 3 trials in `trials_log`.
    pub fn retrain_via_pan(&self, pan: &crate::vectors::PanClient) -> anyhow::Result<bool> {
        let mut axes: Vec<String> = Vec::new();
        if let Ok(log) = self.trials_log.read() {
            for t in log.iter() {
                let slug = canonical_axis_slug(&t.axis_id);
                if !axes.contains(&slug) {
                    axes.push(slug);
                }
            }
        }
        let mut any = false;
        for axis in axes {
            if self.retrain_axis_via_pan(pan, &axis)? {
                any = true;
            }
        }
        Ok(any)
    }

    /// Fit generalizing 5-head multi-index ensemble probes for one `axis` over
    /// `trials_log` by fetching ONLY the vectors of images appearing in that
    /// axis's trials from `pand` (`POST /vectors`), then score every populated
    /// Pan store in-place via `POST /score` with `include_all_scores: true`.
    pub fn retrain_axis_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
    ) -> anyhow::Result<bool> {
        let axis_slug = canonical_axis_slug(axis);
        let trials: Vec<TrialRecord> = self
            .trials_log
            .read()
            .map(|l| {
                l.iter()
                    .filter(|t| canonical_axis_slug(&t.axis_id) == axis_slug)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if trials.len() < 3 {
            return Ok(false);
        }

        let pan_stores = pan.refresh_stores(15);
        if pan_stores.is_empty() {
            return Ok(false);
        }

        // Discover distinct active index sets across stores + primary fallback.
        let mut needed_index_names: Vec<String> = Vec::new();
        let mut distinct_sets: Vec<Vec<(String, usize)>> = Vec::new();
        let mut primary_spec: Option<(String, usize)> = None;

        for st in &pan_stores {
            let active = pan.active_indexes_for_store(st);
            for (name, dim) in &active {
                if !needed_index_names.contains(name) {
                    needed_index_names.push(name.clone());
                }
                if name == pan.primary_index() && primary_spec.is_none() {
                    primary_spec = Some((name.clone(), *dim));
                }
            }
            if !active.is_empty() && !distinct_sets.contains(&active) {
                distinct_sets.push(active);
            }
        }
        if let Some(ps) = primary_spec {
            let single = vec![ps];
            if !distinct_sets.contains(&single) {
                distinct_sets.push(single);
            }
        }

        let mut trial_iris: Vec<String> = Vec::new();
        for t in &trials {
            for c in &t.candidates {
                trial_iris.push(c.image_id.clone());
            }
        }
        let vectors_by_index = pan.fetch_multi_index_vectors(&needed_index_names, &trial_iris);

        let mut fitted: HashMap<Vec<String>, crate::probe::TrainedProbe> = HashMap::new();
        let ts = now();
        for idx_set in &distinct_sets {
            let specs: Vec<crate::probe::ProbeIndexSpec> = idx_set
                .iter()
                .filter_map(|(name, dim)| {
                    let resolved_dim = if *dim > 0 {
                        *dim
                    } else {
                        vectors_by_index
                            .get(name)
                            .and_then(|m| m.values().next().map(|v| v.len()))
                            .unwrap_or(0)
                    };
                    (resolved_dim > 0).then(|| crate::probe::ProbeIndexSpec {
                        index: name.clone(),
                        dim: resolved_dim,
                        l2_lambda: pan.l2_lambda_for(name),
                        optional: pan.is_optional(name),
                        raw: pan.is_raw(name),
                    })
                })
                .collect();
            if specs.len() != idx_set.len() {
                continue;
            }
            if let Some(probe) = crate::probe::TrainedProbe::fit_multi_index_with_consensus(
                &specs,
                &vectors_by_index,
                &trials,
                ts,
                Some(pan.consensus()),
            ) {
                let key: Vec<String> = idx_set.iter().map(|(n, _)| n.clone()).collect();
                fitted.insert(key, probe);
            }
        }
        if fitted.is_empty() {
            return Ok(false);
        }
        if let Ok(mut guard) = self.probes.write() {
            guard.retain(|(a, _), _| a != &axis_slug);
            for (k, v) in &fitted {
                guard.insert((axis_slug.clone(), k.clone()), v.clone());
            }
        }

        let primary_key = vec![pan.primary_index().to_string()];
        let mut new_scores: HashMap<String, ImageScore> = HashMap::new();
        let mut pan_stores_scored: usize = 0;

        for st in &pan_stores {
            let active = pan.active_indexes_for_store(st);
            let active_key: Vec<String> = active.iter().map(|(n, _)| n.clone()).collect();
            let Some(probe) = fitted.get(&active_key).or_else(|| fitted.get(&primary_key)) else {
                continue;
            };
            let (indexes, bias) = probe.pan_index_heads_and_bias();
            let req = crate::vectors::PanScoreRequest {
                indexes,
                bias,
                exclude_rejected: true,
                exclude_ids: Vec::new(),
                where_clause: None,
                slices: Some(crate::vectors::PanScoreSlices {
                    top: 0,
                    gray_zone: 0,
                    random: 0,
                }),
                include_all_scores: true,
            };
            let Ok(resp) = pan.score_store(&st.org, &st.store, &req) else {
                continue;
            };
            pan.record_store_stats(&st.slug, resp.scored, resp.excluded);
            if let Some(all_rows) = resp.all {
                if !all_rows.is_empty() {
                    pan_stores_scored += 1;
                }
                for row in all_rows {
                    let iri = crate::vectors::canonical_image_iri(&st.org, &st.store, &row.id);
                    new_scores.insert(
                        iri,
                        ImageScore {
                            global_score: row.mean,
                            store_percentile: row.percentile,
                            uncertainty: crate::probe::uncertainty_from_mean_std(row.mean, row.std),
                        },
                    );
                }
            }
        }

        if new_scores.is_empty() {
            return Ok(false);
        }
        if let Ok(mut by_axis) = self.scores_by_axis.write() {
            by_axis.insert(axis_slug.clone(), new_scores.clone());
        }
        if axis_slug == "punctum" {
            let mut guard = self
                .scores
                .write()
                .map_err(|_| anyhow::anyhow!("score lock poisoned"))?;
            *guard = new_scores.clone();
            let snapshot_json = serde_json::to_vec(&new_scores)?;
            fs::write(self.data_dir.join("models/scores.json"), snapshot_json)?;
        } else {
            let snapshot_json = serde_json::to_vec(&new_scores)?;
            fs::write(
                self.data_dir.join(format!("models/scores-{axis_slug}.json")),
                snapshot_json,
            )?;
        }
        let widest_probe = fitted.iter().max_by_key(|(k, _)| k.len()).map(|(_, p)| p);
        let probe_scaling = widest_probe.map(|p| p.scaling_version().to_string());
        let cv_accuracy = widest_probe.and_then(|p| p.cv_accuracy());
        let cv_pairs = widest_probe.and_then(|p| (p.cv_pairs() > 0).then_some(p.cv_pairs()));
        let finished_at = now().to_rfc3339();
        if let Ok(mut status) = self.rescore_status.write() {
            status.insert(
                axis_slug.clone(),
                AxisRescoreRecord {
                    last_full_rescore_at: finished_at,
                    trials_at_last_rescore: trials.len(),
                    scored_images: new_scores.len(),
                    pan_stores_scored,
                    probe_scaling,
                    cv_accuracy,
                    cv_pairs,
                },
            );
            if let Ok(bytes) = serde_json::to_vec_pretty(&*status) {
                let _ = fs::write(self.data_dir.join("models/rescore-status.json"), bytes);
            }
        }
        Ok(true)
    }

    fn refresh_single_store_scores(
        &self,
        pan: &crate::vectors::PanClient,
        st: &crate::vectors::PanStoreMeta,
        indexes: Vec<crate::vectors::PanIndexHeads>,
        bias: Vec<f32>,
    ) {
        let req = crate::vectors::PanScoreRequest {
            indexes,
            bias,
            exclude_rejected: true,
            exclude_ids: Vec::new(),
            where_clause: None,
            slices: Some(crate::vectors::PanScoreSlices {
                top: 0,
                gray_zone: 0,
                random: 0,
            }),
            include_all_scores: true,
        };
        let Ok(resp) = pan.score_store(&st.org, &st.store, &req) else {
            return;
        };
        let Some(all_rows) = resp.all else {
            return;
        };
        let prefix = format!("https://subtexture.org/{}/{}/pan/Image/", st.org, st.store);
        if let Ok(mut guard) = self.scores.write() {
            guard.retain(|k, _| !k.starts_with(&prefix));
            for row in all_rows {
                let iri = crate::vectors::canonical_image_iri(&st.org, &st.store, &row.id);
                guard.insert(
                    iri,
                    ImageScore {
                        global_score: row.mean,
                        store_percentile: row.percentile,
                        uncertainty: crate::probe::uncertainty_from_mean_std(row.mean, row.std),
                    },
                );
            }
        }
    }

    /// Build a live, fresh active-learning queue directly from `pand` `POST /score`
    /// + `POST /vectors` over only the ~256-item shortlist.
    /// Automatically uses every configured index that meets `min_coverage` on each store.
    #[allow(clippy::too_many_arguments)]
    pub fn build_queue_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        format: TrialFormat,
        limit: usize,
        pan_store_filter: Option<&str>,
        set_id: Option<&str>,
        extra_exclude_ids: &[String],
        exclude_steered: bool,
    ) -> Vec<crate::probe::QueueSlate> {
        let axis_slug = canonical_axis_slug(axis);
        let all_stores = pan.refresh_stores(15);
        if all_stores.is_empty() {
            return Vec::new();
        }

        let inferred_store: Option<String> = pan_store_filter.map(String::from).or_else(|| {
            let sid = set_id?;
            let rest = sid.strip_prefix("https://subtexture.org/")?;
            let mut parts = rest.split('/');
            let org = parts.next()?;
            let st = parts.next()?;
            Some(format!("{org}/{st}"))
        });

        let target_stores: Vec<crate::vectors::PanStoreMeta> = match inferred_store.as_deref() {
            Some(slug) => all_stores.into_iter().filter(|s| s.slug == slug).collect(),
            None => all_stores,
        };
        if target_stores.is_empty() {
            return Vec::new();
        }

        let mut judged = self.judged_iris_for_axis(&axis_slug);
        let skipped_all = self.skipped_iris_all_axes();
        judged.extend(skipped_all.iter().cloned());
        judged.extend(pan.fetch_rejected_iris(&target_stores, 30));
        if exclude_steered {
            let steered = pan.fetch_steered_iris(&target_stores, 30);
            judged.extend(steered);
        }
        let mut extra_bare_all_stores: Vec<String> = Vec::new();
        for raw in extra_exclude_ids {
            let trimmed = raw.trim().trim_start_matches('<').trim_end_matches('>');
            if trimmed.is_empty() {
                continue;
            }
            if crate::vectors::parse_pan_image_iri(trimmed).is_some() {
                judged.insert(trimmed.to_string());
            } else {
                extra_bare_all_stores.push(trimmed.to_string());
            }
        }

        // Fast path (<50 ms, zero full-corpus Pan rescore): when `set_id` is None and
        // we already hold in-memory `scores_by_axis` for `axis_slug` (loaded from disk on
        // boot and refreshed asynchronously by background rescores), slice `top`,
        // `gray_zone`, and `random` directly from cached `ImageScore`s!
        if set_id.is_none() {
            if let Some(cached_shortlist) = self.build_shortlist_from_cached_scores(
                &axis_slug,
                pan_store_filter,
                &judged,
                &extra_bare_all_stores,
            ) {
                let mut shortlist = cached_shortlist.0;
                let mut fetch_iris = cached_shortlist.1;
                let recent_skipped: Vec<String> = skipped_all.iter().take(64).cloned().collect();
                fetch_iris.extend(recent_skipped.iter().cloned());
                let mut fetched = pan.fetch_vectors_for_index_with_timeout(
                    pan.primary_index(),
                    &fetch_iris,
                    std::time::Duration::from_millis(1500),
                );
                for iri in &recent_skipped {
                    if let Some(v) = fetched.remove(iri) {
                        shortlist.skipped_vectors.push(v);
                    }
                }
                shortlist.vectors = fetched;
                return crate::probe::sample_queue_from_shortlist(
                    &shortlist,
                    &judged,
                    format,
                    limit,
                    true,
                );
            }
        }

        let probes_snap = self.ensure_probes_for_axis(pan, &axis_slug).unwrap_or_default();
        let has_model = !probes_snap.is_empty() && judged.len() >= 5;
        let primary_key = vec![pan.primary_index().to_string()];

        let mut judged_by_store: HashMap<String, Vec<String>> = HashMap::new();
        for iri in &judged {
            if let Some((org, st, bare_id)) = crate::vectors::parse_pan_image_iri(iri) {
                judged_by_store
                    .entry(format!("{org}/{st}"))
                    .or_default()
                    .push(bare_id);
            }
        }

        let multi = target_stores.len() > 1;
        let slices = if has_model {
            if multi {
                crate::vectors::PanScoreSlices {
                    top: 24,
                    gray_zone: 48,
                    random: 24,
                }
            } else {
                crate::vectors::PanScoreSlices {
                    top: 64,
                    gray_zone: 128,
                    random: 64,
                }
            }
        } else if multi {
            crate::vectors::PanScoreSlices {
                top: 0,
                gray_zone: 0,
                random: 48,
            }
        } else {
            crate::vectors::PanScoreSlices {
                top: 0,
                gray_zone: 0,
                random: 256,
            }
        };

        let mut shortlist = crate::probe::Shortlist::default();
        let mut shortlist_iris: Vec<String> = Vec::new();

        for st in &target_stores {
            let active = pan.active_indexes_for_store(st);
            if active.is_empty() {
                continue;
            }
            let active_key: Vec<String> = active.iter().map(|(n, _)| n.clone()).collect();
            let (indexes, bias) = if let Some(probe) =
                probes_snap.get(&active_key).or_else(|| probes_snap.get(&primary_key))
            {
                probe.pan_index_heads_and_bias()
            } else {
                // Cold start: zero-weight head on the primary active index.
                let (ref name, dim) = active[0];
                (
                    vec![crate::vectors::PanIndexHeads {
                        index: name.clone(),
                        heads: vec![vec![0.0_f32; dim]],
                        optional: false,
                        present_bias: None,
                    }],
                    vec![0.0_f32],
                )
            };

            let mut exclude_ids = judged_by_store.remove(&st.slug).unwrap_or_default();
            if !extra_bare_all_stores.is_empty() {
                exclude_ids.extend(extra_bare_all_stores.iter().cloned());
            }
            let req = crate::vectors::PanScoreRequest {
                indexes: indexes.clone(),
                bias: bias.clone(),
                exclude_rejected: true,
                exclude_ids,
                where_clause: set_id.map(|sid| crate::vectors::PanScoreWhere {
                    set_id: Some(sid.to_string()),
                }),
                slices: Some(crate::vectors::PanScoreSlices {
                    top: slices.top,
                    gray_zone: slices.gray_zone,
                    random: slices.random,
                }),
                include_all_scores: false,
            };
            let Ok(resp) = pan.score_store(&st.org, &st.store, &req) else {
                continue;
            };
            if axis_slug == "punctum" && set_id.is_none() && extra_exclude_ids.is_empty() {
                let curr = (resp.scored, resp.excluded);
                if pan.last_store_stats(&st.slug) != Some(curr) {
                    pan.record_store_stats(&st.slug, resp.scored, resp.excluded);
                    self.refresh_single_store_scores(pan, st, indexes, bias);
                }
            }
            let map_row = |row: crate::vectors::PanScoreRow, iris_out: &mut Vec<String>| {
                let iri = crate::vectors::canonical_image_iri(&st.org, &st.store, &row.id);
                iris_out.push(iri.clone());
                crate::probe::ShortlistCandidate {
                    image_iri: iri,
                    mean: row.mean,
                    std: row.std,
                    percentile: row.percentile,
                    uncertainty: crate::probe::uncertainty_from_mean_std(row.mean, row.std),
                }
            };
            for row in resp.top {
                shortlist.top.push(map_row(row, &mut shortlist_iris));
            }
            for row in resp.gray_zone {
                shortlist.gray_zone.push(map_row(row, &mut shortlist_iris));
            }
            for row in resp.random {
                shortlist.random.push(map_row(row, &mut shortlist_iris));
            }
        }

        if shortlist_iris.is_empty() {
            return Vec::new();
        }
        let recent_skipped: Vec<String> = skipped_all.iter().take(64).cloned().collect();
        shortlist_iris.extend(recent_skipped.iter().cloned());
        let mut fetched = pan.fetch_vectors_for_index_with_timeout(
            pan.primary_index(),
            &shortlist_iris,
            std::time::Duration::from_millis(1500),
        );
        for iri in &recent_skipped {
            if let Some(v) = fetched.remove(iri) {
                shortlist.skipped_vectors.push(v);
            }
        }
        shortlist.vectors = fetched;
        crate::probe::sample_queue_from_shortlist(&shortlist, &judged, format, limit, has_model)
    }

    fn build_shortlist_from_cached_scores(
        &self,
        axis_slug: &str,
        pan_store_filter: Option<&str>,
        judged: &HashSet<String>,
        extra_bare_all_stores: &[String],
    ) -> Option<(crate::probe::Shortlist, Vec<String>)> {
        use rand::seq::SliceRandom;
        let by_axis = self.scores_by_axis.read().ok()?;
        let map = by_axis.get(axis_slug)?;
        if map.is_empty() {
            return None;
        }
        let extra_bare: HashSet<&str> = extra_bare_all_stores.iter().map(String::as_str).collect();
        let store_prefix = pan_store_filter.map(|slug| format!("https://subtexture.org/{slug}/pan/Image/"));

        let mut eligible: Vec<crate::probe::ShortlistCandidate> = Vec::new();
        for (iri, sc) in map {
            if let Some(ref pfx) = store_prefix {
                if !iri.starts_with(pfx) {
                    continue;
                }
            }
            if judged.contains(iri) {
                continue;
            }
            if !extra_bare.is_empty() {
                if let Some(bare) = iri.rsplit('/').next() {
                    if extra_bare.contains(bare) {
                        continue;
                    }
                }
            }
            eligible.push(crate::probe::ShortlistCandidate {
                image_iri: iri.clone(),
                mean: sc.global_score,
                std: 0.0,
                percentile: sc.store_percentile,
                uncertainty: sc.uncertainty,
            });
        }
        if eligible.is_empty() {
            return None;
        }

        // Slice top (64), gray-zone (128 highest uncertainty / closest to 0.5), and random (64).
        let mut by_score = eligible;
        by_score.sort_by(|a, b| b.mean.partial_cmp(&a.mean).unwrap_or(std::cmp::Ordering::Equal));

        let mut picked_set: HashSet<String> = HashSet::new();
        let mut shortlist = crate::probe::Shortlist::default();
        let mut shortlist_iris: Vec<String> = Vec::new();

        for cand in by_score.iter().take(64) {
            if picked_set.insert(cand.image_iri.clone()) {
                shortlist_iris.push(cand.image_iri.clone());
                shortlist.top.push(cand.clone());
            }
        }

        let mut by_unc = by_score;
        by_unc.sort_by(|a, b| {
            b.uncertainty
                .partial_cmp(&a.uncertainty)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for cand in by_unc.iter() {
            if shortlist.gray_zone.len() >= 128 {
                break;
            }
            if picked_set.insert(cand.image_iri.clone()) {
                shortlist_iris.push(cand.image_iri.clone());
                shortlist.gray_zone.push(cand.clone());
            }
        }

        let mut rng = rand::thread_rng();
        by_unc.shuffle(&mut rng);
        for cand in by_unc.into_iter() {
            if shortlist.random.len() >= 64 {
                break;
            }
            if picked_set.insert(cand.image_iri.clone()) {
                shortlist_iris.push(cand.image_iri.clone());
                shortlist.random.push(cand);
            }
        }

        Some((shortlist, shortlist_iris))
    }

    fn apply_online_score_step(
        &self,
        format: TrialFormat,
        outcome: TrialOutcome,
        candidates: &[String],
        winner: Option<&str>,
    ) -> anyhow::Result<()> {
        let mut map = self.scores.write().map_err(|_| anyhow::anyhow!("score lock poisoned"))?;
        let lr = 0.35_f64;
        match (format, outcome) {
            (TrialFormat::Solo, TrialOutcome::Liked | TrialOutcome::Disliked) => {
                if let Some(img) = candidates.first() {
                    let entry = map.entry(img.clone()).or_default();
                    let u = (entry.global_score.clamp(1e-4, 1.0 - 1e-4)
                        / (1.0 - entry.global_score.clamp(1e-4, 1.0 - 1e-4)))
                    .ln();
                    let y = if outcome == TrialOutcome::Liked { 1.0 } else { 0.0 };
                    let u_next = u + lr * (y - crate::model::sigmoid(u));
                    let p_next = crate::model::sigmoid(u_next);
                    entry.global_score = p_next;
                    entry.uncertainty = binary_entropy_normalized(p_next);
                }
            }
            (TrialFormat::Duel | TrialFormat::Trio | TrialFormat::Quad, TrialOutcome::Selected) => {
                if let Some(win_iri) = winner {
                    if let Some(win_idx) = candidates.iter().position(|c| c == win_iri) {
                        let utils: Vec<f64> = candidates
                            .iter()
                            .map(|c| {
                                let p = map.get(c).copied().unwrap_or_default().global_score.clamp(1e-4, 1.0 - 1e-4);
                                (p / (1.0 - p)).ln()
                            })
                            .collect();
                        let grads = crate::model::plackett_luce_grad_wrt_utilities(&utils, win_idx);
                        for (c, (u, g)) in candidates.iter().zip(utils.into_iter().zip(grads)) {
                            let p_next = crate::model::sigmoid(u + lr * g);
                            let entry = map.entry(c.clone()).or_default();
                            entry.global_score = p_next;
                            entry.uncertainty = binary_entropy_normalized(p_next);
                        }
                    }
                }
            }
            _ => {}
        }

        // Only perform synchronous full-map percentile sort + JSON disk dump on small
        // warm-start stores (`<= 2_000` scored images). On large archives (`100k..2.5M`),
        // candidate scores update in O(1) memory and the periodic `retrain_axis_via_pan`
        // pass persists full-archive percentiles without freezing swipe responses.
        if map.len() <= 2_000 {
            let mut by_store: HashMap<String, Vec<(String, f64)>> = HashMap::new();
            for (iri, sc) in map.iter() {
                let bucket = extract_pan_store_key(iri).unwrap_or_else(|| "_global".into());
                by_store.entry(bucket).or_default().push((iri.clone(), sc.global_score));
            }
            for (_bucket, mut items) in by_store {
                items.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let n = items.len();
                for (rank, (iri, _)) in items.into_iter().enumerate() {
                    if let Some(entry) = map.get_mut(&iri) {
                        entry.store_percentile = if n <= 1 {
                            entry.global_score
                        } else {
                            rank as f64 / (n - 1) as f64
                        };
                    }
                }
            }
            let snapshot_json = serde_json::to_vec(&*map)?;
            fs::write(self.data_dir.join("models/scores.json"), snapshot_json)?;
        }
        Ok(())
    }

    /// O(1) in-memory trial count so `/punctum/health` never touches RocksDB.
    pub fn trial_count(&self) -> usize {
        self.trials_log.read().map(|l| l.len()).unwrap_or(0)
    }

    /// Ensure in-memory `TrainedProbe`s exist for `axis` without running a full-pool
    /// rescore. Fits from trial vectors (~150 ms) on first call after daemon startup
    /// and returns cached probes on subsequent calls.
    pub fn ensure_probes_for_axis(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
    ) -> anyhow::Result<HashMap<Vec<String>, crate::probe::TrainedProbe>> {
        let axis_slug = canonical_axis_slug(axis);
        if let Ok(guard) = self.probes.read() {
            let snap: HashMap<Vec<String>, crate::probe::TrainedProbe> = guard
                .iter()
                .filter(|((a, _), _)| a == &axis_slug)
                .map(|((_, k), v)| (k.clone(), v.clone()))
                .collect();
            if !snap.is_empty() {
                return Ok(snap);
            }
        }

        let trials: Vec<TrialRecord> = self
            .trials_log
            .read()
            .map(|l| {
                l.iter()
                    .filter(|t| canonical_axis_slug(&t.axis_id) == axis_slug)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if trials.len() < 3 {
            return Ok(HashMap::new());
        }

        let pan_stores = pan.refresh_stores(15);
        if pan_stores.is_empty() {
            return Ok(HashMap::new());
        }

        let mut needed_index_names: Vec<String> = Vec::new();
        let mut distinct_sets: Vec<Vec<(String, usize)>> = Vec::new();
        let mut primary_spec: Option<(String, usize)> = None;

        for st in &pan_stores {
            let active = pan.active_indexes_for_store(st);
            for (name, dim) in &active {
                if !needed_index_names.contains(name) {
                    needed_index_names.push(name.clone());
                }
                if name == pan.primary_index() && primary_spec.is_none() {
                    primary_spec = Some((name.clone(), *dim));
                }
            }
            if !active.is_empty() && !distinct_sets.contains(&active) {
                distinct_sets.push(active);
            }
        }
        if let Some(ps) = primary_spec {
            let single = vec![ps];
            if !distinct_sets.contains(&single) {
                distinct_sets.push(single);
            }
        }

        let mut trial_iris: Vec<String> = Vec::new();
        for t in &trials {
            for c in &t.candidates {
                trial_iris.push(c.image_id.clone());
            }
        }
        let vectors_by_index = pan.fetch_multi_index_vectors(&needed_index_names, &trial_iris);

        let mut fitted: HashMap<Vec<String>, crate::probe::TrainedProbe> = HashMap::new();
        let ts = now();
        for idx_set in &distinct_sets {
            let specs: Vec<crate::probe::ProbeIndexSpec> = idx_set
                .iter()
                .filter_map(|(name, dim)| {
                    let resolved_dim = if *dim > 0 {
                        *dim
                    } else {
                        vectors_by_index
                            .get(name)
                            .and_then(|m| m.values().next().map(|v| v.len()))
                            .unwrap_or(0)
                    };
                    (resolved_dim > 0).then(|| crate::probe::ProbeIndexSpec {
                        index: name.clone(),
                        dim: resolved_dim,
                        l2_lambda: pan.l2_lambda_for(name),
                        optional: pan.is_optional(name),
                        raw: pan.is_raw(name),
                    })
                })
                .collect();
            if specs.len() != idx_set.len() {
                continue;
            }
            if let Some(probe) = crate::probe::TrainedProbe::fit_multi_index_with_consensus(
                &specs,
                &vectors_by_index,
                &trials,
                ts,
                Some(pan.consensus()),
            ) {
                let key: Vec<String> = idx_set.iter().map(|(n, _)| n.clone()).collect();
                fitted.insert(key, probe);
            }
        }
        if !fitted.is_empty() {
            if let Ok(mut guard) = self.probes.write() {
                guard.retain(|(a, _), _| a != &axis_slug);
                for (k, v) in &fitted {
                    guard.insert((axis_slug.clone(), k.clone()), v.clone());
                }
            }
        }
        Ok(fitted)
    }

    /// Return fitted `M_core ⊕ S_vis` consensus diagnostics for an axis, fitting
    /// probes on demand if not yet cached in memory.
    pub fn consensus_diagnostics_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
    ) -> anyhow::Result<crate::consensus::ConsensusDiagnostics> {
        let probes = self.ensure_probes_for_axis(pan, axis)?;
        if let Some(diag) = probes
            .values()
            .filter_map(|p| p.consensus_diagnostics())
            .max_by_key(|d| d.anchors_used)
        {
            return Ok(diag.clone());
        }
        Ok(crate::consensus::ConsensusDiagnostics {
            active: false,
            core_dim: 0,
            shell_dim: 0,
            anchors_used: 0,
            spokes: Vec::new(),
            families: Vec::new(),
            mean_anchor_cosine: 0.0,
            holdout_cosine: 0.0,
            rotation_null_p: 1.0,
            rotation_null_draws: 0,
            latency_horizon_spearman: None,
            latency_horizon_trials: 0,
        })
    }

    /// Run a read-only head-to-head 5-fold CV ablation on one axis across
    /// baseline (`unit-block-v2`) and `M_core ⊕ S_vis` consensus variants using
    /// the exact same trial set and fetched Pan embeddings. Does not mutate
    /// cached probes or on-disk scores.
    pub fn ablation_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
    ) -> anyhow::Result<AblationReport> {
        let axis_slug = canonical_axis_slug(axis);
        let trials: Vec<TrialRecord> = self
            .trials_log
            .read()
            .map(|l| {
                l.iter()
                    .filter(|t| canonical_axis_slug(&t.axis_id) == axis_slug)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if trials.len() < 3 {
            return Ok(AblationReport {
                axis: axis_slug,
                trials: trials.len(),
                indexes: Vec::new(),
                variants: Vec::new(),
            });
        }

        let pan_stores = pan.refresh_stores(15);
        let Some(best_set) = pan_stores
            .iter()
            .map(|st| pan.active_indexes_for_store(st))
            .max_by_key(|v| v.len())
            .filter(|v| !v.is_empty())
        else {
            return Ok(AblationReport {
                axis: axis_slug,
                trials: trials.len(),
                indexes: Vec::new(),
                variants: Vec::new(),
            });
        };

        let needed_index_names: Vec<String> = best_set.iter().map(|(n, _)| n.clone()).collect();
        let mut trial_iris: Vec<String> = Vec::new();
        for t in &trials {
            for c in &t.candidates {
                trial_iris.push(c.image_id.clone());
            }
        }
        let vectors_by_index = pan.fetch_multi_index_vectors(&needed_index_names, &trial_iris);

        let specs: Vec<crate::probe::ProbeIndexSpec> = best_set
            .iter()
            .filter_map(|(name, dim)| {
                let resolved_dim = if *dim > 0 {
                    *dim
                } else {
                    vectors_by_index
                        .get(name)
                        .and_then(|m| m.values().next().map(|v| v.len()))
                        .unwrap_or(0)
                };
                (resolved_dim > 0).then(|| crate::probe::ProbeIndexSpec {
                    index: name.clone(),
                    dim: resolved_dim,
                    l2_lambda: pan.l2_lambda_for(name),
                    optional: pan.is_optional(name),
                    raw: pan.is_raw(name),
                })
            })
            .collect();

        let base_cfg = pan.consensus().clone();
        let make_cfg = |enabled: bool,
                        spectral_lossless: bool,
                        core_dim: usize,
                        shell_dim: usize,
                        core_l2: f32,
                        resid_l2: f32,
                        latency: bool|
         -> crate::consensus::ConsensusConfig {
            let mut c = base_cfg.clone();
            c.enabled = enabled;
            c.spectral_lossless = spectral_lossless;
            c.core_dim = core_dim;
            c.shell_dino_residual_dim = shell_dim;
            c.core_l2_lambda = core_l2;
            c.residual_l2_lambda = resid_l2;
            c.latency_weighting = latency;
            // Use 50 permutation draws inside ablation sweeps to keep latency low
            // while preserving the p < 0.05 alignment gate (min p = 1/51 ≈ 0.0196).
            c.rotation_null_draws = 50;
            c
        };

        let suite: Vec<(&str, crate::consensus::ConsensusConfig)> = vec![
            (
                "unit-block-v2",
                make_cfg(false, false, 128, 128, 0.08, 0.08, false),
            ),
            (
                "unit-block-v2+latency",
                make_cfg(false, false, 128, 128, 0.08, 0.08, true),
            ),
            (
                "consensus-v1-128-128",
                make_cfg(true, false, 128, 128, 0.08, 0.12, false),
            ),
            (
                "spectral-v2-iso",
                make_cfg(true, true, 128, 0, 0.08, 0.08, false),
            ),
            (
                "spectral-v2-prior",
                make_cfg(true, true, 128, 0, 0.05, 0.14, false),
            ),
            (
                "spectral-v2-prior+latency",
                make_cfg(true, true, 128, 0, 0.05, 0.14, true),
            ),
            (
                "spectral-v2-strong",
                make_cfg(true, true, 128, 0, 0.04, 0.25, false),
            ),
            (
                "spectral-v2-64-prior",
                make_cfg(true, true, 64, 0, 0.05, 0.14, false),
            ),
            (
                "spectral-v2-64-prior+latency",
                make_cfg(true, true, 64, 0, 0.05, 0.14, true),
            ),
        ];

        let ts = now();
        let mut variants = Vec::with_capacity(suite.len());
        for (name, cfg) in suite {
            if let Some(probe) = crate::probe::TrainedProbe::fit_multi_index_with_consensus(
                &specs,
                &vectors_by_index,
                &trials,
                ts,
                Some(&cfg),
            ) {
                let diag = probe.consensus_diagnostics();
                variants.push(AblationVariantResult {
                    variant: name.to_string(),
                    scaling_version: probe.scaling_version().to_string(),
                    cv_accuracy: probe.cv_accuracy(),
                    cv_pairs: probe.cv_pairs(),
                    core_dim: diag.map(|d| d.core_dim).unwrap_or(0),
                    shell_dim: diag.map(|d| d.shell_dim).unwrap_or(0),
                    anchors_used: diag.map(|d| d.anchors_used).unwrap_or(0),
                    mean_anchor_cosine: diag.map(|d| d.mean_anchor_cosine),
                    holdout_cosine: diag.map(|d| d.holdout_cosine),
                });
            }
        }

        Ok(AblationReport {
            axis: axis_slug,
            trials: trials.len(),
            indexes: needed_index_names,
            variants,
        })
    }

    /// Return unique non-AFK judged image IRIs for an axis (ordered deterministically),
    /// useful for extracting external spoke embeddings on the exact anchor pool.
    pub fn anchor_ids_for_axis(&self, axis: &str, limit: usize) -> Vec<String> {
        let axis_slug = canonical_axis_slug(axis);
        let mut seen: HashSet<String> = HashSet::new();
        let mut out: Vec<String> = Vec::new();
        if let Ok(log) = self.trials_log.read() {
            for t in log.iter().rev() {
                if t.is_afk || canonical_axis_slug(&t.axis_id) != axis_slug {
                    continue;
                }
                for c in &t.candidates {
                    if seen.insert(c.image_id.clone()) {
                        out.push(c.image_id.clone());
                        if out.len() >= limit {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    /// Extract the `512`-byte Core Intuition Capsule and rank-`r` `UNLOCK` Master Key
    /// for an axis from its live fitted `M_core` consensus probe.
    pub fn master_key_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        rank: usize,
    ) -> anyhow::Result<crate::consensus::MasterKeyCapsule> {
        let axis_slug = canonical_axis_slug(axis);
        let probes = self.ensure_probes_for_axis(pan, &axis_slug)?;
        let best_probe = probes
            .iter()
            .filter(|(_, p)| p.consensus_workspace().is_some())
            .max_by_key(|(k, p)| {
                (
                    p.consensus_diagnostics()
                        .map(|d| d.anchors_used)
                        .unwrap_or(0),
                    k.len(),
                    (*k).clone(),
                )
            })
            .map(|(_, p)| p)
            .ok_or_else(|| anyhow::anyhow!("no active consensus probe fitted for axis '{axis_slug}'"))?;
        let ws = best_probe
            .consensus_workspace()
            .ok_or_else(|| anyhow::anyhow!("consensus workspace unavailable"))?;
        let u_core = best_probe
            .mean_core_direction()
            .ok_or_else(|| anyhow::anyhow!("mean core direction unavailable"))?;

        let trials: Vec<TrialRecord> = self
            .trials_log
            .read()
            .map(|l| {
                l.iter()
                    .filter(|t| canonical_axis_slug(&t.axis_id) == axis_slug)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let spoke_names: Vec<String> = ws.spokes.iter().map(|s| s.index.clone()).collect();
        let mut trial_iris: Vec<String> = Vec::new();
        for t in &trials {
            for c in &t.candidates {
                trial_iris.push(c.image_id.clone());
            }
        }
        let vectors_by_index = pan.fetch_multi_index_vectors(&spoke_names, &trial_iris);

        ws.extract_master_key(&axis_slug, &u_core, &vectors_by_index, &trials, rank)
            .ok_or_else(|| anyhow::anyhow!("failed to extract master key for axis '{axis_slug}'"))
    }

    /// Calibrate an external conditioning spoke (such as Krea2 `Qwen3-VL-4B`) onto this
    /// axis's fitted `M_core`, run 5-fold holdout + 1,000-draw permutation null + zero-render
    /// prompt duel transfer check, and return the pulled-back `UNLOCK` steering vector.
    pub fn calibrate_external_spoke_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        spoke_name: &str,
        rank: usize,
        ext_anchors: &[(String, Vec<f32>)],
    ) -> anyhow::Result<crate::consensus::ExternalSpokeCalibrationReport> {
        let axis_slug = canonical_axis_slug(axis);
        let probes = self.ensure_probes_for_axis(pan, &axis_slug)?;
        let best_probe = probes
            .iter()
            .filter(|(_, p)| p.consensus_workspace().is_some())
            .max_by_key(|(k, p)| {
                (
                    p.consensus_diagnostics()
                        .map(|d| d.anchors_used)
                        .unwrap_or(0),
                    k.len(),
                    (*k).clone(),
                )
            })
            .map(|(_, p)| p)
            .ok_or_else(|| anyhow::anyhow!("no active consensus probe fitted for axis '{axis_slug}'"))?;
        let ws = best_probe
            .consensus_workspace()
            .ok_or_else(|| anyhow::anyhow!("consensus workspace unavailable"))?;
        let u_core = best_probe
            .mean_core_direction()
            .ok_or_else(|| anyhow::anyhow!("mean core direction unavailable"))?;

        let trials: Vec<TrialRecord> = self
            .trials_log
            .read()
            .map(|l| {
                l.iter()
                    .filter(|t| canonical_axis_slug(&t.axis_id) == axis_slug)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        let spoke_names: Vec<String> = ws.spokes.iter().map(|s| s.index.clone()).collect();
        let mut needed_iris: HashSet<String> = HashSet::new();
        for (iri, _) in ext_anchors {
            needed_iris.insert(iri.clone());
        }
        for t in &trials {
            for c in &t.candidates {
                needed_iris.insert(c.image_id.clone());
            }
        }
        let iris_vec: Vec<String> = needed_iris.into_iter().collect();
        let vectors_by_index = pan.fetch_multi_index_vectors(&spoke_names, &iris_vec);

        let master = ws
            .extract_master_key(&axis_slug, &u_core, &vectors_by_index, &trials, rank)
            .ok_or_else(|| anyhow::anyhow!("failed to extract master key for axis '{axis_slug}'"))?;

        // Decode composite direction from the extracted master key.
        let comp_bytes = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            &master.composite_core_direction_f32_base64,
        )
        .map_err(|e| anyhow::anyhow!("master key decode error: {e}"))?;
        let comp_dir: Vec<f32> = comp_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        ws.calibrate_external_spoke(
            &axis_slug,
            spoke_name,
            &u_core,
            &comp_dir,
            &vectors_by_index,
            &trials,
            ext_anchors,
            pan.consensus().rotation_null_draws.max(1000),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// End-to-end Krea2 `Qwen3-VL-4B` spoke calibration: fetches anchor texts internally
    /// from `pand` using `punctumd`'s service token, encodes them in batches via a Krea2
    /// `POST /sdapi/v1/punctum-encode` endpoint, calibrates every requested tap layer
    /// against `M_core`, and returns multi-tap validation metrics + steering vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_krea2_live_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        encode_url: &str,
        caller_authorization: Option<&str>,
        taps: &[usize],
        pool: &str,
        text_source: &str,
        max_anchors: usize,
        batch_size: usize,
        rank: usize,
    ) -> anyhow::Result<Krea2LiveCalibrationReport> {
        let t0 = std::time::Instant::now();
        let axis_slug = canonical_axis_slug(axis);
        let candidate_iris = self.anchor_ids_for_axis(&axis_slug, max_anchors);
        if candidate_iris.len() < 32 {
            anyhow::bail!(
                "only {} judged anchors on axis '{axis_slug}' (need at least 32)",
                candidate_iris.len()
            );
        }

        let texts_map = pan.fetch_image_texts(&candidate_iris, text_source);
        let pairs: Vec<(String, String)> = candidate_iris
            .iter()
            .filter_map(|iri| texts_map.get(iri).map(|txt| (iri.clone(), txt.clone())))
            .collect();
        if pairs.len() < 32 {
            anyhow::bail!(
                "only {} anchors had text for source '{text_source}' (need at least 32)",
                pairs.len()
            );
        }

        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(180))
            .build()?;

        let eff_batch = batch_size.clamp(1, 64);
        let mut by_tap: HashMap<usize, Vec<(String, Vec<f32>)>> = HashMap::new();
        let mut tap_layers: HashMap<usize, usize> = HashMap::new();
        let mut batches_encoded = 0_usize;

        for chunk in pairs.chunks(eff_batch) {
            let prompts: Vec<&str> = chunk.iter().map(|(_, p)| p.as_str()).collect();
            let body = serde_json::json!({
                "prompts": prompts,
                "taps": taps,
                "pool": pool,
            });
            let mut req = client.post(encode_url).json(&body);
            if let Some(auth) = caller_authorization {
                req = req.header("Authorization", auth);
            }
            let resp = req
                .send()
                .map_err(|e| anyhow::anyhow!("encode request failed at batch {batches_encoded}: {e}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().unwrap_or_default();
                anyhow::bail!("encode endpoint returned {status}: {txt}");
            }
            let payload: serde_json::Value = resp.json()?;
            if let Some(tl) = payload.get("tapLayers").and_then(|v| v.as_object()) {
                for (k, v) in tl {
                    if let (Ok(ti), Some(li)) = (k.parse::<usize>(), v.as_u64()) {
                        tap_layers.insert(ti, li as usize);
                    }
                }
            }
            let Some(vbt) = payload.get("vectorsByTap").and_then(|v| v.as_object()) else {
                anyhow::bail!("encode response missing vectorsByTap");
            };
            for &ti in taps {
                let key = ti.to_string();
                let Some(arr) = vbt.get(&key).and_then(|v| v.as_array()) else {
                    anyhow::bail!("encode response missing tap {ti}");
                };
                if arr.len() != chunk.len() {
                    anyhow::bail!(
                        "encode tap {ti} returned {} vectors for {} prompts",
                        arr.len(),
                        chunk.len()
                    );
                }
                let entry = by_tap.entry(ti).or_default();
                for ((iri, _), b64_val) in chunk.iter().zip(arr.iter()) {
                    let b64 = b64_val
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("non-string vector in tap {ti}"))?;
                    let vec_f32 = crate::consensus::decode_f16le_b64(b64)
                        .map_err(|e| anyhow::anyhow!("tap {ti} decode error: {e}"))?;
                    entry.push((iri.clone(), vec_f32));
                }
            }
            batches_encoded += 1;
        }

        let mut tap_reports: Vec<Krea2TapCalibrationEntry> = Vec::with_capacity(taps.len());
        let mut steer_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        for &ti in taps {
            let layer_idx = tap_layers.get(&ti).copied().unwrap_or(ti);
            let spoke_name = format!("krea2-qwen3vl-4b-t{ti}-l{layer_idx}");
            let anchors = by_tap.remove(&ti).unwrap_or_default();
            let report = self.calibrate_external_spoke_via_pan(
                pan,
                &axis_slug,
                &spoke_name,
                rank,
                &anchors,
            )?;
            if report.passed_gate {
                steer_map.insert(
                    ti.to_string(),
                    serde_json::Value::String(report.steer_vector_f16_base64.clone()),
                );
            }
            tap_reports.push(Krea2TapCalibrationEntry {
                tap_index: ti,
                layer_index: layer_idx,
                report,
            });
        }

        let best = tap_reports
            .iter()
            .filter(|e| e.report.passed_gate)
            .max_by(|a, b| {
                a.report
                    .holdout_cosine
                    .partial_cmp(&b.report.holdout_cosine)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

        Ok(Krea2LiveCalibrationReport {
            axis: axis_slug,
            text_source: text_source.to_string(),
            pool: pool.to_string(),
            anchors_considered: candidate_iris.len(),
            anchors_with_text: pairs.len(),
            batches_encoded,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            best_tap_index: best.map(|b| b.tap_index),
            best_layer_index: best.map(|b| b.layer_index),
            best_holdout_cosine: best.map(|b| b.report.holdout_cosine),
            best_prompt_duel_accuracy: best.and_then(|b| b.report.prompt_duel_accuracy),
            multi_tap_steer_map_json: serde_json::Value::Object(steer_map).to_string(),
            taps: tap_reports,
        })
    }

    /// Fit the universal `M_core <-> Krea2` compass bridge using this store's
    /// consensus workspace and anchor pool, returning the persisted-ready bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_krea2_bridge_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        encode_url: &str,
        caller_authorization: Option<&str>,
        taps: &[usize],
        pool: &str,
        text_source: &str,
        max_anchors: usize,
        batch_size: usize,
        pan_store_override: Option<&str>,
    ) -> anyhow::Result<crate::compass::Krea2CompassBridge> {
        let axis_slug = canonical_axis_slug(axis);

        let (source_label, owned_ws, pairs, vectors_by_index) =
            if let Some(target_pan_store) = pan_store_override.map(str::trim).filter(|s| !s.is_empty()) {
                let pairs = pan.sample_store_anchor_texts(target_pan_store, text_source, max_anchors)?;
                if pairs.len() < 32 {
                    anyhow::bail!(
                        "Pan store '{target_pan_store}' returned only {} anchors with text for '{text_source}' (need at least 32)",
                        pairs.len()
                    );
                }
                let active_on_store: HashSet<String> = pan
                    .refresh_stores(15)
                    .iter()
                    .find(|st| st.slug == target_pan_store)
                    .map(|st| {
                        pan.active_indexes_for_store(st)
                            .into_iter()
                            .map(|(n, _)| n)
                            .collect()
                    })
                    .unwrap_or_default();
                let spoke_names: Vec<String> = pan
                    .consensus()
                    .spokes
                    .iter()
                    .filter(|sp| active_on_store.is_empty() || active_on_store.contains(&sp.index))
                    .map(|sp| sp.index.clone())
                    .collect();
                let iris_vec: Vec<String> = pairs.iter().map(|(iri, _)| iri.clone()).collect();
                let vecs = pan.fetch_multi_index_vectors(&spoke_names, &iris_vec);
                let ws = crate::consensus::ConsensusWorkspace::fit(&vecs, pan.consensus())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "failed to fit multi-spoke consensus workspace on Pan store '{target_pan_store}'"
                        )
                    })?;
                (target_pan_store.to_string(), ws, pairs, vecs)
            } else {
                let probes = self.ensure_probes_for_axis(pan, &axis_slug)?;
                let best_probe = probes
                    .iter()
                    .filter(|(_, p)| p.consensus_workspace().is_some())
                    .max_by_key(|(k, p)| {
                        (
                            p.consensus_diagnostics()
                                .map(|d| d.anchors_used)
                                .unwrap_or(0),
                            k.len(),
                            (*k).clone(),
                        )
                    })
                    .map(|(_, p)| p)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "no active consensus probe fitted for axis '{axis_slug}' (pass panStore to calibrate directly from a Pan corpus)"
                        )
                    })?;
                let ws = best_probe
                    .consensus_workspace()
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("consensus workspace unavailable"))?;

                let candidate_iris = self.anchor_ids_for_axis(&axis_slug, max_anchors);
                if candidate_iris.len() < 32 {
                    anyhow::bail!(
                        "only {} judged anchors on axis '{axis_slug}' (need at least 32, or pass panStore)",
                        candidate_iris.len()
                    );
                }
                let texts_map = pan.fetch_image_texts(&candidate_iris, text_source);
                let pairs: Vec<(String, String)> = candidate_iris
                    .iter()
                    .filter_map(|iri| texts_map.get(iri).map(|txt| (iri.clone(), txt.clone())))
                    .collect();
                if pairs.len() < 32 {
                    anyhow::bail!(
                        "only {} anchors had text for source '{text_source}' (need at least 32)",
                        pairs.len()
                    );
                }
                let spoke_names: Vec<String> = ws.spokes.iter().map(|s| s.index.clone()).collect();
                let iris_vec: Vec<String> = pairs.iter().map(|(iri, _)| iri.clone()).collect();
                let vecs = pan.fetch_multi_index_vectors(&spoke_names, &iris_vec);
                (self.store_slug(), ws, pairs, vecs)
            };

        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(180))
            .build()?;

        let eff_batch = batch_size.clamp(1, 64);
        let mut by_tap: HashMap<usize, Vec<(String, Vec<f32>)>> = HashMap::new();
        let mut tap_layers: HashMap<usize, usize> = HashMap::new();

        for (batch_idx, chunk) in pairs.chunks(eff_batch).enumerate() {
            let prompts: Vec<&str> = chunk.iter().map(|(_, p)| p.as_str()).collect();
            let body = serde_json::json!({
                "prompts": prompts,
                "taps": taps,
                "pool": pool,
            });
            let mut req = client.post(encode_url).json(&body);
            if let Some(auth) = caller_authorization {
                req = req.header("Authorization", auth);
            }
            let resp = req
                .send()
                .map_err(|e| anyhow::anyhow!("encode request failed at batch {batch_idx}: {e}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().unwrap_or_default();
                anyhow::bail!("encode endpoint returned {status}: {txt}");
            }
            let payload: serde_json::Value = resp.json()?;
            if let Some(tl) = payload.get("tapLayers").and_then(|v| v.as_object()) {
                for (k, v) in tl {
                    if let (Ok(ti), Some(li)) = (k.parse::<usize>(), v.as_u64()) {
                        tap_layers.insert(ti, li as usize);
                    }
                }
            }
            let Some(vbt) = payload.get("vectorsByTap").and_then(|v| v.as_object()) else {
                anyhow::bail!("encode response missing vectorsByTap");
            };
            for &ti in taps {
                let key = ti.to_string();
                let Some(arr) = vbt.get(&key).and_then(|v| v.as_array()) else {
                    anyhow::bail!("encode response missing tap {ti}");
                };
                if arr.len() != chunk.len() {
                    anyhow::bail!(
                        "encode tap {ti} returned {} vectors for {} prompts",
                        arr.len(),
                        chunk.len()
                    );
                }
                let entry = by_tap.entry(ti).or_default();
                for ((iri, _), b64_val) in chunk.iter().zip(arr.iter()) {
                    let b64 = b64_val
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("non-string vector in tap {ti}"))?;
                    let vec_f32 = crate::consensus::decode_f16le_b64(b64)
                        .map_err(|e| anyhow::anyhow!("tap {ti} decode error: {e}"))?;
                    entry.push((iri.clone(), vec_f32));
                }
            }
        }

        let mut taps_data: Vec<(usize, usize, Vec<(String, Vec<f32>)>)> =
            Vec::with_capacity(taps.len());
        for &ti in taps {
            let layer_idx = tap_layers.get(&ti).copied().unwrap_or(ti);
            let anchors = by_tap.remove(&ti).unwrap_or_default();
            taps_data.push((ti, layer_idx, anchors));
        }

        crate::compass::Krea2CompassBridge::fit_from_workspace_and_taps(
            &source_label,
            &axis_slug,
            encode_url,
            &owned_ws,
            &vectors_by_index,
            &taps_data,
            pan.consensus().rotation_null_draws.max(1000),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Calibrate the universal Stage 2 visual-craft shell (`S_vis` -> `SingleStreamDiT`)
    /// Procrustes bridge from pre-captured DiT mid-block descriptors (`(block_idx, step_idx, [(iri, vec)])`).
    pub fn calibrate_krea2_dit_shell_bridge_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        blocks_data: &[(usize, usize, Vec<(String, Vec<f32>)>)],
    ) -> anyhow::Result<crate::compass::Krea2CompassBridge> {
        let axis_slug = canonical_axis_slug(axis);
        let probes = self.ensure_probes_for_axis(pan, &axis_slug)?;
        let best_probe = probes
            .iter()
            .filter(|(_, p)| p.consensus_workspace().is_some())
            .max_by_key(|(k, p)| {
                (
                    p.consensus_diagnostics()
                        .map(|d| d.anchors_used)
                        .unwrap_or(0),
                    k.len(),
                    (*k).clone(),
                )
            })
            .map(|(_, p)| p)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no consensus workspace available on '{}' axis '{axis_slug}'",
                    self.store_slug()
                )
            })?;
        let ws = best_probe
            .consensus_workspace()
            .ok_or_else(|| anyhow::anyhow!("consensus workspace missing"))?;

        let shell_spokes: Vec<String> = ws
            .spokes
            .iter()
            .filter(|s| s.shell_dim > 0)
            .map(|s| s.index.clone())
            .collect();
        if shell_spokes.is_empty() {
            anyhow::bail!("consensus workspace has no CoreAndShell visual residual spoke");
        }
        let mut all_iris: Vec<String> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (_, _, anchors) in blocks_data {
            for (iri, _) in anchors {
                if seen.insert(iri.clone()) {
                    all_iris.push(iri.clone());
                }
            }
        }
        let vectors_by_index = pan.fetch_multi_index_vectors(&shell_spokes, &all_iris);

        crate::compass::Krea2CompassBridge::fit_shell_from_workspace_and_taps(
            &self.store_slug(),
            &axis_slug,
            "SingleStreamDiT.blocks",
            ws,
            &vectors_by_index,
            blocks_data,
            pan.consensus().rotation_null_draws.max(1000),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Generate a ready-to-render Krea2 steering payload for one or more weighted
    /// axes of this judge store via the universal cached `Krea2CompassBridge`
    /// (plus optional Stage 2 `S_vis` DiT shell steering when `dit_bridge` is supplied).
    #[allow(clippy::too_many_arguments)]
    pub fn steer_krea2_with_bridge(
        &self,
        pan: &crate::vectors::PanClient,
        bridge: &crate::compass::Krea2CompassBridge,
        axes_spec: &str,
        eta_override: Option<f32>,
        taps_filter: Option<&[usize]>,
    ) -> anyhow::Result<crate::compass::Krea2SteerPayload> {
        self.steer_krea2_two_stage(pan, bridge, None, axes_spec, eta_override, taps_filter, None, None)
    }

    /// Two-Stage Krea2 steering: Stage 1 (`M_core` -> Qwen3 text taps) + optional
    /// Stage 2 (`S_vis` orthogonal `DINOv3` residual -> `SingleStreamDiT` spatial blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn steer_krea2_two_stage(
        &self,
        pan: &crate::vectors::PanClient,
        bridge: &crate::compass::Krea2CompassBridge,
        dit_bridge: Option<&crate::compass::Krea2CompassBridge>,
        axes_spec: &str,
        eta_override: Option<f32>,
        taps_filter: Option<&[usize]>,
        dit_eta_override: Option<f32>,
        dit_blocks_filter: Option<&[usize]>,
    ) -> anyhow::Result<crate::compass::Krea2SteerPayload> {
        let parsed = crate::compass::parse_axes_spec(
            axes_spec,
            eta_override.unwrap_or(crate::compass::DEFAULT_STEER_ETA),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut weighted_dirs: Vec<(Vec<f32>, f32)> = Vec::with_capacity(parsed.len());
        let mut weighted_shell_dirs: Vec<(Vec<f32>, f32)> = Vec::new();
        let mut contributions: Vec<crate::compass::SteerAxisContribution> =
            Vec::with_capacity(parsed.len());
        let shell_spoke_idx = dit_bridge
            .and_then(|db| db.spokes.first())
            .map(|s| s.index.as_str());

        for (axis_slug, weight) in &parsed {
            let probes = self.ensure_probes_for_axis(pan, axis_slug)?;
            let best_probe = probes
                .iter()
                .filter(|(_, p)| p.consensus_workspace().is_some())
                .max_by_key(|(k, p)| {
                    (
                        p.consensus_diagnostics()
                            .map(|d| d.anchors_used)
                            .unwrap_or(0),
                        k.len(),
                        (*k).clone(),
                    )
                })
                .map(|(_, p)| p)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "judge '{}' has no fitted consensus probe for axis '{axis_slug}' (needs >= 32 anchors)",
                        self.store_slug()
                    )
                })?;
            let ws = best_probe
                .consensus_workspace()
                .ok_or_else(|| anyhow::anyhow!("consensus workspace unavailable for '{axis_slug}'"))?;
            let u_core = best_probe
                .mean_core_direction()
                .ok_or_else(|| anyhow::anyhow!("mean core direction unavailable for '{axis_slug}'"))?;
            let canonical_dir = bridge
                .transfer_core_direction(ws, &u_core)
                .map_err(|e| anyhow::anyhow!("axis '{axis_slug}': {e}"))?;

            if let (Some(db), Some(sp_idx)) = (dit_bridge, shell_spoke_idx) {
                if let Some(native_shell) = best_probe.mean_visual_shell_native_direction(sp_idx) {
                    if let Ok(canon_shell) = db.project_native_spoke_direction(sp_idx, &native_shell)
                    {
                        weighted_shell_dirs.push((canon_shell, *weight));
                    }
                }
            }

            let trials = self
                .trials_log
                .read()
                .map(|l| {
                    l.iter()
                        .filter(|t| canonical_axis_slug(&t.axis_id) == *axis_slug)
                        .count()
                })
                .unwrap_or(0);

            weighted_dirs.push((canonical_dir, *weight));
            contributions.push(crate::compass::SteerAxisContribution {
                axis: axis_slug.clone(),
                weight: *weight,
                trials,
            });
        }

        let (blended_unit, natural_eta) = crate::compass::blend_core_directions(&weighted_dirs)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let final_eta = eta_override.unwrap_or(natural_eta);
        let canonical_spec = crate::compass::format_axes_spec(&parsed);

        let mut payload = bridge
            .build_steer_payload(
                &self.store_slug(),
                contributions,
                &canonical_spec,
                &blended_unit,
                final_eta,
                taps_filter,
                None,
                None,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        if let Some(db) = dit_bridge {
            let effective_dit_eta = dit_eta_override.unwrap_or(0.0);
            if effective_dit_eta.abs() >= 1e-6 && !weighted_shell_dirs.is_empty() {
                if let Ok((blended_shell_unit, _)) =
                    crate::compass::blend_core_directions(&weighted_shell_dirs)
                {
                    // Attach Stage 2 DiT taps if at least one block passes gate (or explicit blocks requested).
                    let _ = db.attach_dit_shell(
                        &mut payload,
                        &blended_shell_unit,
                        effective_dit_eta,
                        dit_blocks_filter,
                        None,
                    );
                }
            }
        }

        Ok(payload)
    }

    /// Resolve a full Pan IRI, `{org}/{store}/{id}` shorthand, or bare `<id>` into
    /// a canonical `https://subtexture.org/{org}/{store}/pan/Image/{id}` IRI.
    pub fn resolve_image_iri(&self, raw: &str, pan_store_hint: Option<&str>) -> Option<String> {
        let trimmed = raw.trim().trim_start_matches('<').trim_end_matches('>');
        if trimmed.is_empty() {
            return None;
        }
        if let Some((org, st, id)) = crate::vectors::parse_pan_image_iri(trimmed) {
            return Some(crate::vectors::canonical_image_iri(&org, &st, &id));
        }
        let slash_parts: Vec<&str> = trimmed.split('/').filter(|p| !p.is_empty()).collect();
        if slash_parts.len() == 3 {
            return Some(crate::vectors::canonical_image_iri(
                slash_parts[0],
                slash_parts[1],
                slash_parts[2],
            ));
        }
        if let Some(hint) = pan_store_hint {
            let hp: Vec<&str> = hint.split('/').filter(|p| !p.is_empty()).collect();
            if hp.len() == 2 {
                return Some(crate::vectors::canonical_image_iri(hp[0], hp[1], trimmed));
            }
        }
        let suffix = format!("/pan/Image/{trimmed}");
        if let Ok(scores) = self.scores.read() {
            if let Some(found) = scores.keys().find(|k| k.ends_with(&suffix)) {
                return Some(found.clone());
            }
        }
        if let Ok(log) = self.trials_log.read() {
            for t in log.iter() {
                for c in &t.candidates {
                    if c.image_id.ends_with(&suffix) {
                        return Some(c.image_id.clone());
                    }
                }
            }
        }
        None
    }

    /// Attribute one or more `(image, optional compare_image)` pairs across all
    /// configured multi-index probe channels via a single batched Pan vector fetch.
    pub fn attribute_items_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        pan_store_hint: Option<&str>,
        items: &[(String, Option<String>)],
    ) -> anyhow::Result<Vec<crate::probe::ImageAttribution>> {
        let axis_slug = canonical_axis_slug(axis);
        let probes = self.ensure_probes_for_axis(pan, &axis_slug)?;
        if probes.is_empty() {
            anyhow::bail!("axis '{axis_slug}' does not have enough trials (< 3) to fit a probe yet");
        }
        let pan_stores = pan.refresh_stores(15);
        let store_map: HashMap<String, crate::vectors::PanStoreMeta> =
            pan_stores.into_iter().map(|s| (s.slug.clone(), s)).collect();
        let primary_key = vec![pan.primary_index().to_string()];

        let mut resolved_pairs: Vec<(String, Option<String>)> = Vec::with_capacity(items.len());
        let mut all_iris: Vec<String> = Vec::with_capacity(items.len() * 2);
        let mut needed_indexes: Vec<String> = Vec::new();

        for (_, probe) in &probes {
            for name in probe.index_names() {
                if !needed_indexes.contains(&name) {
                    needed_indexes.push(name);
                }
            }
        }

        for (raw_img, raw_cmp) in items {
            let img_iri = self
                .resolve_image_iri(raw_img, pan_store_hint)
                .ok_or_else(|| anyhow::anyhow!("could not resolve image IRI for '{raw_img}' (pass full Pan IRI or panStore=org/store)"))?;
            let cmp_iri = match raw_cmp {
                Some(rc) if !rc.trim().is_empty() => Some(
                    self.resolve_image_iri(rc, pan_store_hint)
                        .ok_or_else(|| anyhow::anyhow!("could not resolve compare image IRI for '{rc}'"))?,
                ),
                _ => None,
            };
            all_iris.push(img_iri.clone());
            if let Some(ref c) = cmp_iri {
                all_iris.push(c.clone());
            }
            resolved_pairs.push((img_iri, cmp_iri));
        }

        let vectors_by_index = pan.fetch_multi_index_vectors(&needed_indexes, &all_iris);
        let mut out = Vec::with_capacity(resolved_pairs.len());

        for (img_iri, cmp_iri) in &resolved_pairs {
            let store_key = extract_pan_store_key(img_iri);
            let preferred_probe = store_key
                .as_deref()
                .and_then(|sk| store_map.get(sk))
                .and_then(|st| {
                    let active_key: Vec<String> = pan
                        .active_indexes_for_store(st)
                        .into_iter()
                        .map(|(n, _)| n)
                        .collect();
                    probes.get(&active_key)
                })
                .or_else(|| {
                    probes
                        .iter()
                        .max_by_key(|(k, _)| k.len())
                        .map(|(_, p)| p)
                })
                .or_else(|| probes.get(&primary_key));

            let Some(probe) = preferred_probe else {
                anyhow::bail!("no compatible probe found for '{img_iri}' on axis '{axis_slug}'");
            };

            // If `preferred_probe` requires an index missing on `cmp_iri` (e.g. cross-store duel),
            // gracefully fall back to the widest probe whose required indexes cover both images.
            let attr = probe
                .attribute_pair(&axis_slug, img_iri, cmp_iri.as_deref(), &vectors_by_index)
                .or_else(|| {
                    let mut candidates: Vec<&crate::probe::TrainedProbe> = probes.values().collect();
                    candidates.sort_by_key(|p| std::cmp::Reverse(p.index_specs().len()));
                    candidates.into_iter().find_map(|p| {
                        p.attribute_pair(&axis_slug, img_iri, cmp_iri.as_deref(), &vectors_by_index)
                    })
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing required Pan vectors for '{img_iri}'{}",
                        cmp_iri
                            .as_ref()
                            .map(|c| format!(" or '{c}'"))
                            .unwrap_or_default()
                    )
                })?;
            out.push(attr);
        }

        Ok(out)
    }

    /// Return non-AFK winning trials on `axis` together with the defeated candidate
    /// images from each trial screen, decision latency, and live axis scores.
    pub fn winning_trials(
        &self,
        axis: &str,
        pan_store_filter: Option<&str>,
        format_filter: Option<TrialFormat>,
        max_ms: Option<i64>,
        sort: Option<&str>,
        limit: usize,
    ) -> WinsResponse {
        let axis_slug = canonical_axis_slug(axis);
        let store_prefix = pan_store_filter
            .map(|s| s.trim().trim_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .map(|s| format!("https://subtexture.org/{s}/pan/Image/"));

        let score_map: HashMap<String, ImageScore> = self
            .scores_by_axis
            .read()
            .ok()
            .and_then(|m| m.get(&axis_slug).cloned())
            .or_else(|| {
                (axis_slug == "punctum")
                    .then(|| self.scores.read().ok().map(|g| g.clone()))
                    .flatten()
            })
            .unwrap_or_default();

        let trials = self
            .trials_log
            .read()
            .map(|l| l.clone())
            .unwrap_or_default();

        let mut rows: Vec<WinRow> = Vec::new();
        let mut unique_winners: HashSet<String> = HashSet::new();

        for t in trials {
            if t.is_afk || canonical_axis_slug(&t.axis_id) != axis_slug {
                continue;
            }
            if let Some(fmt) = format_filter {
                if t.trial_format != fmt {
                    continue;
                }
            }
            if let Some(ceiling) = max_ms {
                if t.decision_milliseconds.is_none_or(|ms| ms > ceiling) {
                    continue;
                }
            }
            let win_iri = match (t.trial_format, t.trial_outcome) {
                (TrialFormat::Solo, TrialOutcome::Liked) => {
                    t.winner_id.clone().or_else(|| t.candidates.first().map(|c| c.image_id.clone()))
                }
                (_, TrialOutcome::Selected) => t.winner_id.clone(),
                _ => None,
            };
            let Some(winner_id) = win_iri else { continue };
            if let Some(ref pref) = store_prefix {
                if !winner_id.starts_with(pref) {
                    continue;
                }
            }

            unique_winners.insert(winner_id.clone());
            let w_sc = score_map.get(&winner_id).copied();
            let defeated: Vec<DefeatedCandidate> = t
                .candidates
                .iter()
                .filter(|c| c.image_id != winner_id)
                .map(|c| {
                    let d_sc = score_map.get(&c.image_id).copied();
                    DefeatedCandidate {
                        image_id: c.image_id.clone(),
                        slot_index: c.slot_index,
                        global_score: d_sc.map(|s| (s.global_score * 10000.0).round() / 10000.0),
                        store_percentile: d_sc.map(|s| (s.store_percentile * 10000.0).round() / 10000.0),
                    }
                })
                .collect();

            rows.push(WinRow {
                trial_id: t.id,
                created_date: t.created_date.to_rfc3339(),
                trial_format: t.trial_format,
                sampling_strategy: t.sampling_strategy,
                decision_milliseconds: t.decision_milliseconds,
                winner_id,
                winner_global_score: w_sc.map(|s| (s.global_score * 10000.0).round() / 10000.0),
                winner_store_percentile: w_sc.map(|s| (s.store_percentile * 10000.0).round() / 10000.0),
                winner_uncertainty: w_sc.map(|s| (s.uncertainty * 10000.0).round() / 10000.0),
                defeated,
            });
        }

        let total_matching_trials = rows.len();
        match sort.unwrap_or("recent") {
            "fastest" => rows.sort_by_key(|r| r.decision_milliseconds.unwrap_or(i64::MAX)),
            "score" => rows.sort_by(|a, b| {
                b.winner_global_score
                    .unwrap_or(-1.0)
                    .partial_cmp(&a.winner_global_score.unwrap_or(-1.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            }),
            _ => rows.reverse(), // newest first
        }
        rows.truncate(limit.clamp(1, 5000));

        WinsResponse {
            axis: axis_slug,
            total_matching_trials,
            unique_winners: unique_winners.len(),
            wins: rows,
        }
    }

    /// Score a pre-render text draft (prompt + optional caption) or primary vector on
    /// `axis` in the archive's `storePercentile` and `globalScore` scale by querying
    /// `pand` `/pan/search` for the `k` nearest rendered visual neighbors (bridging the
    /// text-to-image modality gap into full 6-channel archive percentiles).
    pub fn score_text_via_pan(
        &self,
        pan: &crate::vectors::PanClient,
        axis: &str,
        pan_store: Option<&str>,
        text: Option<&str>,
        vector: Option<&[f32]>,
        k: usize,
    ) -> anyhow::Result<TextScoreEstimate> {
        let axis_slug = canonical_axis_slug(axis);
        let requested_k = k.clamp(1, 64);
        // Oversample 2x from `pand` in case some neighbors are rejected/unscored.
        let hits = pan.search_neighbors(pan_store, text, vector, (requested_k * 2).min(100))?;
        Ok(self.estimate_text_score_from_hits(&axis_slug, pan_store, requested_k, &hits))
    }

    pub fn estimate_text_score_from_hits(
        &self,
        axis: &str,
        pan_store_hint: Option<&str>,
        requested_k: usize,
        hits: &[(String, f64)],
    ) -> TextScoreEstimate {
        let axis_slug = canonical_axis_slug(axis);
        let summary = self.list_axes().into_iter().find(|a| a.slug == axis_slug);
        let probe_scaling = summary.as_ref().and_then(|s| s.probe_scaling.clone());
        let cv_accuracy = summary.as_ref().and_then(|s| s.cv_accuracy);

        let score_map: HashMap<String, ImageScore> = self
            .scores_by_axis
            .read()
            .ok()
            .and_then(|m| m.get(&axis_slug).cloned())
            .or_else(|| {
                (axis_slug == "punctum")
                    .then(|| self.scores.read().ok().map(|g| g.clone()))
                    .flatten()
            })
            .unwrap_or_default();

        let mut neighbors = Vec::new();
        for (raw_id, sim) in hits {
            if neighbors.len() >= requested_k {
                break;
            }
            let resolved = self
                .resolve_image_iri(raw_id, pan_store_hint)
                .unwrap_or_else(|| raw_id.clone());
            if let Some(sc) = score_map.get(&resolved).copied() {
                neighbors.push(TextNeighborScore {
                    image_id: resolved,
                    similarity: (sim * 10000.0).round() / 10000.0,
                    global_score: (sc.global_score * 10000.0).round() / 10000.0,
                    store_percentile: (sc.store_percentile * 10000.0).round() / 10000.0,
                    uncertainty: (sc.uncertainty * 10000.0).round() / 10000.0,
                });
            }
        }

        let max_sim = hits
            .iter()
            .map(|(_, s)| *s)
            .fold(f64::NEG_INFINITY, f64::max);
        let max_similarity = max_sim.is_finite().then(|| (max_sim * 10000.0).round() / 10000.0);
        let novelty = if max_sim.is_finite() {
            ((1.0 - max_sim).clamp(0.0, 1.0) * 10000.0).round() / 10000.0
        } else {
            1.0
        };

        if neighbors.is_empty() {
            return TextScoreEstimate {
                axis: axis_slug,
                probe_scaling,
                cv_accuracy,
                requested_k,
                matched_neighbors: 0,
                predicted_store_percentile: None,
                predicted_global_score: None,
                neighborhood_percentile_std: None,
                max_similarity,
                novelty,
                neighbors,
            };
        }

        let top_sim = neighbors
            .iter()
            .map(|n| n.similarity)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut w_sum = 0.0_f64;
        let mut pct_sum = 0.0_f64;
        let mut gl_sum = 0.0_f64;
        let mut weights = Vec::with_capacity(neighbors.len());
        for n in &neighbors {
            let w = (12.0 * (n.similarity - top_sim)).exp();
            weights.push(w);
            w_sum += w;
            pct_sum += w * n.store_percentile;
            gl_sum += w * n.global_score;
        }
        let mean_pct = pct_sum / w_sum.max(1e-12);
        let mean_gl = gl_sum / w_sum.max(1e-12);
        let var_pct: f64 = neighbors
            .iter()
            .zip(weights.iter())
            .map(|(n, &w)| w * (n.store_percentile - mean_pct).powi(2))
            .sum::<f64>()
            / w_sum.max(1e-12);

        TextScoreEstimate {
            axis: axis_slug,
            probe_scaling,
            cv_accuracy,
            requested_k,
            matched_neighbors: neighbors.len(),
            predicted_store_percentile: Some((mean_pct * 10000.0).round() / 10000.0),
            predicted_global_score: Some((mean_gl * 10000.0).round() / 10000.0),
            neighborhood_percentile_std: Some((var_pct.sqrt() * 10000.0).round() / 10000.0),
            max_similarity,
            novelty,
            neighbors,
        }
    }

    /// Build a `SparqlEvaluator` pre-wired with `SERVICE punctum:score` so SPARQL
    /// queries can join live `globalScore`, `storePercentile`, and `uncertainty`
    /// onto any `pan:Image` IRI without materializing float triples in RocksDB.
    pub fn sparql_evaluator(&self) -> anyhow::Result<SparqlEvaluator> {
        let service_node = NamedNode::new(SCORE_SERVICE_IRI)?;
        let handler = ScoreServiceHandler {
            scores: Arc::clone(&self.scores),
            scores_by_axis: Arc::clone(&self.scores_by_axis),
        };
        Ok(SparqlEvaluator::new().with_service_handler(service_node, handler))
    }
}

fn extract_pan_store_key(iri: &str) -> Option<String> {
    let rest = iri.strip_prefix("https://subtexture.org/")?;
    let mut parts = rest.split('/');
    let org = parts.next()?;
    let store = parts.next()?;
    Some(format!("{org}/{store}"))
}

/// Custom Oxigraph `ServiceHandler` answering `SERVICE punctum:score { ... }`.
struct ScoreServiceHandler {
    scores: Arc<RwLock<HashMap<String, ImageScore>>>,
    scores_by_axis: Arc<RwLock<HashMap<String, HashMap<String, ImageScore>>>>,
}

impl ServiceHandler for ScoreServiceHandler {
    type Error = Infallible;

    fn handle(
        &self,
        pattern: &GraphPattern,
        _base_iri: Option<&Iri<String>>,
    ) -> Result<QuerySolutionIter<'static>, Self::Error> {
        let mut triples = Vec::new();
        let mut slice_bounds: Option<(usize, Option<usize>)> = None;
        collect_bgp_and_slice(pattern, &mut triples, &mut slice_bounds);

        let mut subj_var: Option<Variable> = None;
        let mut fixed_subj: Option<String> = None;
        let mut fixed_axis: Option<String> = None;
        let mut global_var: Option<Variable> = None;
        let mut pct_var: Option<Variable> = None;
        let mut unc_var: Option<Variable> = None;

        let p_global = format!("{PUNCTUM_NS}globalScore");
        let p_pct = format!("{PUNCTUM_NS}storePercentile");
        let p_unc = format!("{PUNCTUM_NS}uncertainty");
        let p_axis = format!("{PUNCTUM_NS}axis");
        let p_axis_id = format!("{PUNCTUM_NS}axisId");

        for tp in triples {
            match &tp.subject {
                TermPattern::Variable(v) => {
                    if subj_var.is_none() {
                        subj_var = Some(v.clone());
                    }
                }
                TermPattern::NamedNode(nn) => {
                    fixed_subj = Some(nn.as_str().to_string());
                }
                _ => {}
            }
            if let NamedNodePattern::NamedNode(pred) = &tp.predicate {
                let ps = pred.as_str();
                match &tp.object {
                    TermPattern::Variable(obj_v) => {
                        if ps == p_global {
                            global_var = Some(obj_v.clone());
                        } else if ps == p_pct {
                            pct_var = Some(obj_v.clone());
                        } else if ps == p_unc {
                            unc_var = Some(obj_v.clone());
                        }
                    }
                    TermPattern::Literal(lit) if ps == p_axis || ps == p_axis_id => {
                        fixed_axis = Some(canonical_axis_slug(lit.value()));
                    }
                    TermPattern::NamedNode(nn) if ps == p_axis || ps == p_axis_id => {
                        fixed_axis = Some(canonical_axis_slug(nn.as_str()));
                    }
                    _ => {}
                }
            }
        }

        let mut vars = Vec::new();
        if let Some(v) = &subj_var {
            vars.push(v.clone());
        }
        for v in [&global_var, &pct_var, &unc_var].into_iter().flatten() {
            if !vars.contains(v) {
                vars.push(v.clone());
            }
        }
        let variables: Arc<[Variable]> = vars.into();

        let axis_slug = fixed_axis.unwrap_or_else(|| "punctum".to_string());
        let mut entries: Vec<(String, ImageScore)> = Vec::new();
        if axis_slug == "punctum" {
            if let Ok(map) = self.scores.read() {
                if let Some(ref iri) = fixed_subj {
                    if let Some(&sc) = map.get(iri) {
                        entries.push((iri.clone(), sc));
                    }
                } else {
                    entries.extend(map.iter().map(|(k, &v)| (k.clone(), v)));
                }
            }
        } else if let Ok(by_axis) = self.scores_by_axis.read() {
            if let Some(map) = by_axis.get(&axis_slug) {
                if let Some(ref iri) = fixed_subj {
                    if let Some(&sc) = map.get(iri) {
                        entries.push((iri.clone(), sc));
                    }
                } else {
                    entries.extend(map.iter().map(|(k, &v)| (k.clone(), v)));
                }
            }
        }

        if let Some((start, length)) = slice_bounds {
            // Sort descending by `store_percentile` before applying inner `LIMIT`
            // so `SERVICE punctum:score { ... LIMIT N }` is deterministic rather than random HashMap order.
            entries.sort_by(|a, b| {
                b.1.store_percentile
                    .partial_cmp(&a.1.store_percentile)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if start < entries.len() {
                entries.drain(0..start);
                if let Some(len) = length {
                    entries.truncate(len);
                }
            } else {
                entries.clear();
            }
        }

        let mut rows: Vec<Result<QuerySolution, oxigraph::sparql::QueryEvaluationError>> =
            Vec::with_capacity(entries.len());
        for (iri, sc) in entries {
            let Ok(node) = NamedNode::new(iri) else { continue };
            let mut vals: Vec<Option<Term>> = Vec::with_capacity(variables.len());
            for v in variables.iter() {
                if subj_var.as_ref() == Some(v) {
                    vals.push(Some(Term::NamedNode(node.clone())));
                } else if global_var.as_ref() == Some(v) {
                    vals.push(Some(Term::Literal(Literal::from(sc.global_score))));
                } else if pct_var.as_ref() == Some(v) {
                    vals.push(Some(Term::Literal(Literal::from(sc.store_percentile))));
                } else if unc_var.as_ref() == Some(v) {
                    vals.push(Some(Term::Literal(Literal::from(sc.uncertainty))));
                } else {
                    vals.push(None);
                }
            }
            rows.push(Ok(QuerySolution::from((Arc::clone(&variables), vals))));
        }

        Ok(QuerySolutionIter::new(variables, rows.into_iter()))
    }
}

fn collect_bgp_and_slice<'a>(
    pattern: &'a GraphPattern,
    out: &mut Vec<&'a TriplePattern>,
    slice_bounds: &mut Option<(usize, Option<usize>)>,
) {
    match pattern {
        GraphPattern::Bgp { patterns } => out.extend(patterns.iter()),
        GraphPattern::Slice {
            inner,
            start,
            length,
        } => {
            *slice_bounds = Some((*start, *length));
            collect_bgp_and_slice(inner, out, slice_bounds);
        }
        GraphPattern::Filter { inner, .. }
        | GraphPattern::Project { inner, .. }
        | GraphPattern::Distinct { inner }
        | GraphPattern::Reduced { inner }
        | GraphPattern::OrderBy { inner, .. } => collect_bgp_and_slice(inner, out, slice_bounds),
        GraphPattern::Join { left, right } | GraphPattern::LeftJoin { left, right, .. } => {
            collect_bgp_and_slice(left, out, slice_bounds);
            collect_bgp_and_slice(right, out, slice_bounds);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CandidateSlot, SamplingStrategy};
    use oxigraph::sparql::QueryResults;

    #[test]
    fn trial_roundtrip_nq_rebuild_readable_by_and_text_score_estimate() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let ps = PunctumStore::open("acme", "judge", tmp.path()).expect("open store");

        let img_a = "https://subtexture.org/acme/maker/pan/Image/frame-aaaa1111";
        let img_b = "https://subtexture.org/acme/maker/pan/Image/frame-bbbb2222";
        let img_c = "https://subtexture.org/acme/studio/pan/Image/frame-cccc3333";
        let img_d = "https://subtexture.org/acme/gallery/pan/Image/frame-dddd4444";

        let trial = TrialRecord {
            id: "trial-testquad-01".into(),
            axis_id: "punctum".into(),
            run_id: Some("run-01".into()),
            stimulus_id: None,
            author: "judge".into(),
            trial_format: TrialFormat::Quad,
            trial_outcome: TrialOutcome::Selected,
            candidates: vec![
                CandidateSlot { image_id: img_a.into(), slot_index: 0, prior_score: Some(0.5) },
                CandidateSlot { image_id: img_b.into(), slot_index: 1, prior_score: Some(0.5) },
                CandidateSlot { image_id: img_c.into(), slot_index: 2, prior_score: Some(0.5) },
                CandidateSlot { image_id: img_d.into(), slot_index: 3, prior_score: Some(0.5) },
            ],
            winner_id: Some(img_a.into()),
            sampling_strategy: Some(SamplingStrategy::CrossStore),
            decision_milliseconds: Some(1840),
            is_afk: false,
            created_date: now(),
        };

        ps.record_trial(&trial).expect("record quad trial");
        assert_eq!(ps.trial_count(), 1);

        // Verify `<NamedGraph/landscape>` declares `readableBy <https://subtexture.org/acme>`!
        let p_rb = NamedNode::new(format!("{PUNCTUM_NS}readableBy")).unwrap();
        let lg_subj = NamedOrBlankNode::NamedNode(ps.landscape_graph.clone());
        let rb_quads: Vec<_> = ps
            .store
            .quads_for_pattern(
                Some((&lg_subj).into()),
                Some((&p_rb).into()),
                None,
                Some(GraphName::DefaultGraph.as_ref()),
            )
            .flatten()
            .collect();
        assert_eq!(rb_quads.len(), 1);
        assert_eq!(rb_quads[0].object.to_string(), "<https://subtexture.org/acme>");

        // Query both the stored RDF 1.2 trial AND the live `SERVICE punctum:score` join!
        let sparql = format!(
            "PREFIX punctum: <{PUNCTUM_NS}>
             SELECT ?winner ?global ?pct ?unc WHERE {{
               ?t a punctum:Trial ;
                  punctum:winnerId ?winner .
               SERVICE punctum:score {{
                 ?winner punctum:globalScore ?global ;
                         punctum:storePercentile ?pct ;
                         punctum:uncertainty ?unc .
               }}
             }}"
        );
        let query = spargebra::SparqlParser::new()
            .with_base_iri(&ps.base)
            .unwrap()
            .parse_query(&sparql)
            .unwrap();
        let mut prepared = ps.sparql_evaluator().unwrap().for_query(query);
        prepared.dataset_mut().set_default_graph(vec![
            GraphName::DefaultGraph,
            GraphName::NamedNode(ps.trials_graph.clone()),
            GraphName::NamedNode(ps.landscape_graph.clone()),
        ]);
        let QueryResults::Solutions(mut sols) = prepared.on_store(&ps.store).execute().unwrap() else {
            panic!("expected solutions");
        };
        let row = sols.next().expect("one row").expect("valid solution");
        assert_eq!(row.get("winner").unwrap().to_string(), format!("<{img_a}>"));
        let Term::Literal(gl_lit) = row.get("global").unwrap() else { panic!("literal") };
        let gl: f64 = gl_lit.value().parse().unwrap();
        assert!(gl > 0.5, "winner globalScore must rise above 0.5, got {gl}");
        let Term::Literal(pct_lit) = row.get("pct").unwrap() else { panic!("literal") };
        let pct: f64 = pct_lit.value().parse().unwrap();
        assert!((pct - 1.0).abs() < 1e-9, "winner of 2 maker images must be 1.0 percentile in maker store, got {pct}");

        let wins = ps.winning_trials("punctum", Some("acme/maker"), Some(TrialFormat::Quad), Some(5000), Some("fastest"), 50);
        assert_eq!(wins.total_matching_trials, 1);
        assert_eq!(wins.unique_winners, 1);
        assert_eq!(wins.wins[0].winner_id, img_a);
        assert_eq!(wins.wins[0].defeated.len(), 3);
        assert_eq!(
            ps.resolve_image_iri("frame-aaaa1111", None).as_deref(),
            Some(img_a)
        );

        // Verify pre-render text neighborhood percentile estimation.
        let est = ps.estimate_text_score_from_hits(
            "punctum",
            Some("acme/maker"),
            4,
            &[(img_a.to_string(), 0.82), (img_b.to_string(), 0.65)],
        );
        assert_eq!(est.matched_neighbors, 2);
        assert!(est.predicted_store_percentile.unwrap() > 0.80);
        assert!((est.novelty - 0.18).abs() < 1e-3);

        // Copy `.punctum/_ignore/trials/` into a clean directory with NO `oxigraph/` folder:
        // opening `PunctumStore` must rebuild all Trial quads directly from durable `.nq` files!
        let tmp2 = tempfile::tempdir().expect("tempdir2");
        let dst_trials = tmp2.path().join(".punctum/_ignore/trials");
        fs::create_dir_all(&dst_trials).unwrap();
        for entry in fs::read_dir(tmp.path().join(".punctum/_ignore/trials")).unwrap().flatten() {
            if entry.path().extension().and_then(|s| s.to_str()) == Some("nq") {
                fs::copy(entry.path(), dst_trials.join(entry.file_name())).unwrap();
            }
        }
        let rebuilt = PunctumStore::open("acme", "judge", tmp2.path()).expect("open from .nq only");
        let rdf_type = NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap();
        let trial_cls = NamedNode::new(format!("{PUNCTUM_NS}Trial")).unwrap();
        let tg = GraphName::NamedNode(rebuilt.trials_graph.clone());
        let rebuilt_trials = rebuilt
            .store
            .quads_for_pattern(
                None,
                Some((&rdf_type).into()),
                Some(Term::NamedNode(trial_cls).as_ref()),
                Some(tg.as_ref()),
            )
            .count();
        assert_eq!(rebuilt_trials, 1, "Oxigraph must recover Trial quads from durable .nq ledger");
    }

    #[test]
    fn registered_judge_stores_roundtrip() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root_a = tmp.path().join("study/subject-1");
        let root_b = tmp.path().join("study/subject-2");

        upsert_registered_judge(
            tmp.path(),
            RegisteredJudgeStore {
                org: "study".into(),
                store: "h1".into(),
                root: root_a.clone(),
            },
        )
        .unwrap();
        upsert_registered_judge(
            tmp.path(),
            RegisteredJudgeStore {
                org: "study".into(),
                store: "h2".into(),
                root: root_b.clone(),
            },
        )
        .unwrap();

        let loaded = load_registered_judges(tmp.path());
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].store, "h1");
        assert_eq!(loaded[0].root, root_a);

        assert!(remove_registered_judge(tmp.path(), "study", "h1").unwrap());
        assert!(!remove_registered_judge(tmp.path(), "study", "h1").unwrap());
        let after = load_registered_judges(tmp.path());
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].store, "h2");
    }
}
