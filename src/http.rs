//! `punctumd` HTTP routes in Subtexture Standard shape (`/{app}/{org}/{store}/...`):
//!
//!   GET  /punctum/health
//!   GET  /punctum/whoami
//!   GET  /punctum/stores
//!   POST /punctum/{org}/{store}/trials        record a 1-up / 2-up / 4-up trial
//!   POST /punctum/{org}/{store}/advise        non-blocking pre-render prompt advisor
//!   GET|POST /punctum/{org}/{store}/sparql    read-only SPARQL + `SERVICE punctum:score`
//!   GET  /punctum/swagger-ui, /punctum/api-docs/openapi.json

use crate::model::{
    CandidateSlot, SamplingStrategy, TrialFormat, TrialOutcome, TrialRecord,
};
use crate::probe::{QueueResponse, QueueSlate};
use crate::store::{new_id, now, PunctumStore, PUNCTUM_NS};
use crate::vectors::PanClient;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::{DateTime, FixedOffset};
use oxigraph::model::{GraphName, NamedNode, NamedOrBlankNode};
use oxigraph::sparql::results::{QueryResultsFormat, QueryResultsSerializer};
use oxigraph::sparql::QueryResults;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const READ_SCOPE: &str = "punctum:read";
pub const WRITE_SCOPE: &str = "punctum:write";
pub const AUTH_MODE_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

/// Bounded-TTL cache for [`tessera::AuthMode`] read from [`tessera::SubtexturePaths`].
/// Re-checks every ~2 seconds and fails closed to [`tessera::AuthMode::Enforced`]
/// whenever `config.toml` cannot be parsed or contains an unknown `auth_mode` value.
pub struct AuthModeCache {
    paths: Option<tessera::SubtexturePaths>,
    ttl: Duration,
    cached: Mutex<Option<(Instant, tessera::AuthMode)>>,
}

impl Default for AuthModeCache {
    fn default() -> Self {
        Self::from_env()
    }
}

impl AuthModeCache {
    pub fn from_env() -> Self {
        Self {
            paths: None,
            ttl: AUTH_MODE_REFRESH_INTERVAL,
            cached: Mutex::new(None),
        }
    }

    pub fn for_paths(paths: tessera::SubtexturePaths) -> Self {
        Self::for_paths_with_ttl(paths, AUTH_MODE_REFRESH_INTERVAL)
    }

    pub fn for_paths_with_ttl(paths: tessera::SubtexturePaths, ttl: Duration) -> Self {
        Self {
            paths: Some(paths),
            ttl,
            cached: Mutex::new(None),
        }
    }

    pub fn invalidate(&self) {
        if let Ok(mut guard) = self.cached.lock() {
            *guard = None;
        }
    }

    pub fn current(&self) -> tessera::AuthMode {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, mode)) = *guard {
            if at.elapsed() < self.ttl {
                return mode;
            }
        }
        let resolved = match &self.paths {
            Some(p) => p.auth_mode_from_file(),
            None => tessera::SubtexturePaths::from_env().and_then(|p| p.auth_mode()),
        };
        let mode = match resolved {
            Ok(m) => m,
            Err(e) => {
                eprintln!(
                    "punctumd: auth_mode could not be read ({e}); failing closed to enforced"
                );
                tessera::AuthMode::Enforced
            }
        };
        *guard = Some((Instant::now(), mode));
        mode
    }
}

pub struct App {
    pub stores: std::sync::RwLock<Vec<Arc<PunctumStore>>>,
    /// Map of `(org, base_store)` -> repo root for auto-provisioning `<squaddie>-on-<substrate>` stores.
    pub store_roots: HashMap<(String, String), std::path::PathBuf>,
    /// Root folder for standalone control judges such as `base-on-<substrate>`.
    pub judges_dir: std::path::PathBuf,
    pub pan: Arc<PanClient>,
    pub index: calamus::Index,
    pub keyring: tessera::Keyring,
    pub auth_mode: AuthModeCache,
    pub started: DateTime<FixedOffset>,
    pub pan_url: String,
    pub port: u16,
    pub telemetry: Telemetry2h,
    /// Cached universal `M_core <-> Krea2` compass bridge loaded from disk or calibrated live.
    pub krea2_bridge: std::sync::RwLock<Option<Arc<crate::compass::Krea2CompassBridge>>>,
    pub krea2_bridge_path: std::path::PathBuf,
    /// Cached universal Stage 2 `S_vis <-> SingleStreamDiT` visual-craft shell bridge.
    pub dit_bridge: std::sync::RwLock<Option<Arc<crate::compass::Krea2CompassBridge>>>,
    pub dit_bridge_path: std::path::PathBuf,
    /// Cached universal `M_core <-> Causal Text LLM` compass bridge loaded from disk or calibrated live.
    pub text_bridge: std::sync::RwLock<Option<Arc<crate::compass::Krea2CompassBridge>>>,
    pub text_bridge_path: std::path::PathBuf,
    /// Cached universal `M_core <-> Cross-Encoder Reranker` compass bridge loaded from disk or calibrated live.
    pub rerank_bridge: std::sync::RwLock<Option<Arc<crate::compass::Krea2CompassBridge>>>,
    pub rerank_bridge_path: std::path::PathBuf,
}

impl App {
    pub fn current_auth_mode(&self) -> tessera::AuthMode {
        self.auth_mode.current()
    }

    pub fn machine_owner(&self) -> Option<tessera::Owner> {
        self.keyring.owner().ok().flatten()
    }

    pub fn stores_snapshot(&self) -> Vec<Arc<PunctumStore>> {
        self.stores
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn get_mounted_store(&self, org: &str, name: &str) -> Option<Arc<PunctumStore>> {
        self.stores
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|s| s.org == org && s.name == name)
            .cloned()
    }

    /// Look up an existing store, or lazily provision `<squaddie>-on-<substrate>`
    /// (inside `<squaddie-root>/.punctum/_ignore/substrates/<substrate>/`) or
    /// `base-on-<substrate>` (inside `<judges_dir>/<org>/base-on-<substrate>/`).
    /// Must only be called AFTER `enforce_store_access` has authorized the caller.
    pub fn find_or_open_store(
        &self,
        org: &str,
        name: &str,
    ) -> Result<Option<Arc<PunctumStore>>, String> {
        if let Some(existing) = self.get_mounted_store(org, name) {
            return Ok(Some(existing));
        }
        let Some((base_name, substrate)) = crate::store::parse_substrate_store_name(name) else {
            return Ok(None);
        };
        let mut guard = self.stores.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.iter().find(|s| s.org == org && s.name == name) {
            return Ok(Some(Arc::clone(existing)));
        }
        let opened = if base_name == "base" {
            let data_dir = self.judges_dir.join(org).join(name);
            PunctumStore::open_substrate(org, name, name, &data_dir, data_dir.clone())
                .map_err(|e| format!("failed to open base judge store {org}/{name}: {e:#}"))?
        } else if let Some(root) = self.store_roots.get(&(org.to_string(), base_name.to_string())) {
            let data_dir = root.join(".punctum/_ignore/substrates").join(substrate);
            PunctumStore::open_substrate(org, name, base_name, root, data_dir)
                .map_err(|e| format!("failed to open substrate store {org}/{name}: {e:#}"))?
        } else {
            return Ok(None);
        };
        let arc = Arc::new(opened);
        guard.push(Arc::clone(&arc));
        Ok(Some(arc))
    }
}

const BUCKETS_2H: usize = 24;
const BUCKET_SECS: u64 = 300;
const MAX_SAMPLES_PER_BUCKET: usize = 128;

#[derive(Clone, Default)]
struct TelemetryBucket {
    epoch_bucket: u64,
    processed: u64,
    failed: u64,
    latencies_ms: Vec<f64>,
}

/// Lock-light rolling 2-hour (`24 × 5-minute` bucket) operational counter window
/// exposed purely from memory on `GET /punctum/health`.
pub struct Telemetry2h {
    inner: std::sync::Mutex<[TelemetryBucket; BUCKETS_2H]>,
}

impl Default for Telemetry2h {
    fn default() -> Self {
        Self::new()
    }
}

impl Telemetry2h {
    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(std::array::from_fn(|_| TelemetryBucket::default())),
        }
    }

    pub fn record(&self, ok: bool, elapsed_ms: f64) {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let b_id = now_secs / BUCKET_SECS;
        let slot = (b_id as usize) % BUCKETS_2H;
        if let Ok(mut arr) = self.inner.lock() {
            let b = &mut arr[slot];
            if b.epoch_bucket != b_id {
                b.epoch_bucket = b_id;
                b.processed = 0;
                b.failed = 0;
                b.latencies_ms.clear();
            }
            if ok {
                b.processed += 1;
            } else {
                b.failed += 1;
            }
            if b.latencies_ms.len() < MAX_SAMPLES_PER_BUCKET {
                b.latencies_ms.push(elapsed_ms);
            }
        }
    }

    pub fn snapshot_json(&self) -> serde_json::Value {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let cur_b = now_secs / BUCKET_SECS;
        let first_b = cur_b.saturating_sub((BUCKETS_2H as u64) - 1);
        let mut processed = vec![0_u64; BUCKETS_2H];
        let mut failed = vec![0_u64; BUCKETS_2H];
        let mut samples: Vec<f64> = Vec::new();

        if let Ok(arr) = self.inner.lock() {
            for (idx, b_id) in (first_b..=cur_b).enumerate() {
                let slot = (b_id as usize) % BUCKETS_2H;
                let b = &arr[slot];
                if b.epoch_bucket == b_id {
                    processed[idx] = b.processed;
                    failed[idx] = b.failed;
                    samples.extend_from_slice(&b.latencies_ms);
                }
            }
        }

        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let (mean_ms, p95_ms, max_ms) = if samples.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            let mean = samples.iter().sum::<f64>() / (samples.len() as f64);
            let p95_idx = (((samples.len() - 1) as f64) * 0.95).round() as usize;
            let p95 = samples[p95_idx.min(samples.len() - 1)];
            let max = *samples.last().unwrap_or(&0.0);
            (
                (mean * 100.0).round() / 100.0,
                (p95 * 100.0).round() / 100.0,
                (max * 100.0).round() / 100.0,
            )
        };
        let tot_proc: u64 = processed.iter().sum();
        let tot_fail: u64 = failed.iter().sum();

        serde_json::json!({
            "bucketStartEpoch": first_b * BUCKET_SECS,
            "bucketSeconds": BUCKET_SECS,
            "processed": tot_proc,
            "failed": tot_fail,
            "meanMs": mean_ms,
            "p95Ms": p95_ms,
            "maxMs": max_ms,
            "processedBuckets": processed,
            "failedBuckets": failed,
        })
    }
}

pub type Shared = Arc<App>;

#[derive(Clone)]
pub struct Seen(pub Option<tessera::Caller>);

#[derive(Serialize, utoipa::ToSchema)]
pub struct ErrorBody {
    pub error: String,
}

fn error(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(ErrorBody { error: msg.to_string() })).into_response()
}

fn denial_response(denial: tessera::Denial) -> Response {
    let status = StatusCode::from_u16(denial.http_status()).unwrap_or(StatusCode::FORBIDDEN);
    let body = Json(ErrorBody {
        error: denial.reason().to_string(),
    });
    match denial.www_authenticate() {
        Some(www) => (status, [(header::WWW_AUTHENTICATE, www)], body).into_response(),
        None => (status, body).into_response(),
    }
}

fn find_store(app: &App, (org, name): &(String, String)) -> Result<Arc<PunctumStore>, Response> {
    match app.find_or_open_store(org, name) {
        Ok(Some(ps)) => Ok(ps),
        Ok(None) => {
            if app.current_auth_mode().is_enforced() {
                Err(error(StatusCode::NOT_FOUND, format!("no store {org}/{name}")))
            } else {
                let known: Vec<String> = app
                    .stores_snapshot()
                    .iter()
                    .map(|s| s.store_slug())
                    .collect();
                Err(error(
                    StatusCode::NOT_FOUND,
                    format!("no store {org}/{name}; stores here: {}", known.join(", ")),
                ))
            }
        }
        Err(msg) => Err(error(StatusCode::INTERNAL_SERVER_ERROR, msg)),
    }
}

fn validate_axis(ps: &PunctumStore, raw: Option<&str>) -> Result<String, Response> {
    let slug = match raw {
        Some(s) if !s.trim().is_empty() => crate::store::canonical_axis_slug(s),
        _ => "punctum".to_string(),
    };
    if !ps.is_known_axis(&slug) {
        let valid = ps.known_axis_slugs().join(", ");
        return Err(error(
            StatusCode::BAD_REQUEST,
            format!("unknown axis '{slug}'; valid axes: {valid}"),
        ));
    }
    Ok(slug)
}

#[derive(utoipa::OpenApi)]
#[openapi(
    info(
        title = "punctumd",
        description = "Punctum — standalone non-verbal preference engine for Subtexture. Rapid 1-up/2-up/4-up choice trials, feature-space gray-zone discovery, cross-squaddie dual-baseline scoring (`globalScore` + `storePercentile`), and non-blocking forward prompt advice."
    ),
    paths(health, whoami, list_stores, create_store, remove_store, get_krea2_bridge, get_krea2_dit_bridge, get_text_bridge, get_rerank_bridge, post_krea2_steer_from_set, get_axes, get_status, get_consensus, get_ablation, get_master_key, get_anchors, post_krea2_calibrate, post_krea2_calibrate_live, post_krea2_bridge_calibrate, post_krea2_dit_bridge_calibrate, get_krea2_steer, post_text_bridge_calibrate, get_text_steer, post_rerank_bridge_calibrate, get_rerank_steer, post_rescore, get_queue, post_trial, post_reject, get_wins, get_attribution, post_attribution, post_score_text, advise, sparql_get, sparql_post),
    components(schemas(
        ErrorBody,
        CreateStoreRequest,
        CreateStoreResponse,
        RemoveStoreResponse,
        crate::compass::BridgeTapSummary,
        crate::compass::Krea2BridgeStatus,
        crate::compass::SteerAxisContribution,
        crate::compass::Krea2SteerPayload,
        Krea2SteerFromSetRequest,
        DitBlockAnchorsInput,
        Krea2DitBridgeCalibrateRequest,
        AxesResponse,
        crate::store::AxisSummary,
        StatusResponse,
        crate::store::AxisStatus,
        crate::consensus::ConsensusDiagnostics,
        crate::consensus::SpokeRole,
        crate::consensus::MasterKeyCapsule,
        crate::consensus::ExternalSpokeCalibrationReport,
        crate::store::AblationVariantResult,
        crate::store::AblationReport,
        crate::store::Krea2TapCalibrationEntry,
        crate::store::Krea2LiveCalibrationReport,
        AnchorsResponse,
        ExternalAnchorInput,
        Krea2CalibrateRequest,
        Krea2CalibrateLiveRequest,
        crate::store::WinsResponse,
        crate::store::WinRow,
        crate::store::DefeatedCandidate,
        crate::store::TextScoreEstimate,
        crate::store::TextNeighborScore,
        crate::probe::ImageAttribution,
        crate::probe::ChannelBreakdown,
        AttributionBatchRequest,
        AttributionPairInput,
        AttributionBatchResponse,
        ScoreTextRequest,
        RescoreRequest,
        RescoreResponse,
        QueueResponse,
        QueueSlate,
        NewTrial,
        TrialRecord,
        RejectRequest,
        RejectResponse,
        CandidateSlot,
        TrialFormat,
        TrialOutcome,
        SamplingStrategy,
        AdviseRequest,
        AdviseResponse,
        ContrastiveHints
    )),
    tags(
        (name = "meta", description = "Daemon health, caller identity, store roster, and rescore status"),
        (name = "queue", description = "Active 60/20/20 + MMR trial slate queue"),
        (name = "trials", description = "Record non-verbal preference trials, query winning pairs, and reject broken renders"),
        (name = "attribution", description = "Per-channel additive score breakdown across scene, composition, light-color, pose-framing, identity, and expression"),
        (name = "advise", description = "Non-blocking pre-render prompt advisory"),
        (name = "query", description = "SPARQL + SERVICE punctum:score over a store")
    )
)]
pub struct ApiDoc;

pub fn router(app: Shared) -> Router {
    use utoipa::OpenApi;
    let openapi_doc = ApiDoc::openapi();
    let openapi_for_root = openapi_doc.clone();
    let store_routes = Router::new()
        .route("/punctum/{org}/{store}/axes", get(get_axes))
        .route("/punctum/{org}/{store}/status", get(get_status))
        .route("/punctum/{org}/{store}/consensus", get(get_consensus))
        .route("/punctum/{org}/{store}/ablation", get(get_ablation))
        .route("/punctum/{org}/{store}/master-key", get(get_master_key))
        .route("/punctum/{org}/{store}/anchors", get(get_anchors))
        .route(
            "/punctum/{org}/{store}/krea2/calibrate",
            post(post_krea2_calibrate)
                .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route(
            "/punctum/{org}/{store}/krea2/calibrate-live",
            post(post_krea2_calibrate_live),
        )
        .route(
            "/punctum/{org}/{store}/krea2/bridge/calibrate",
            post(post_krea2_bridge_calibrate),
        )
        .route(
            "/punctum/{org}/{store}/krea2/dit-bridge/calibrate",
            post(post_krea2_dit_bridge_calibrate)
                .layer(axum::extract::DefaultBodyLimit::max(128 * 1024 * 1024)),
        )
        .route("/punctum/{org}/{store}/krea2/steer", get(get_krea2_steer))
        .route(
            "/punctum/{org}/{store}/text/bridge/calibrate",
            post(post_text_bridge_calibrate),
        )
        .route("/punctum/{org}/{store}/text/steer", get(get_text_steer))
        .route(
            "/punctum/{org}/{store}/rerank/bridge/calibrate",
            post(post_rerank_bridge_calibrate),
        )
        .route("/punctum/{org}/{store}/rerank/steer", get(get_rerank_steer))
        .route("/punctum/{org}/{store}/rescore", post(post_rescore))
        .route("/punctum/{org}/{store}/queue", get(get_queue))
        .route("/punctum/{org}/{store}/trials", post(post_trial))
        .route("/punctum/{org}/{store}/wins", get(get_wins))
        .route(
            "/punctum/{org}/{store}/attribution",
            get(get_attribution).post(post_attribution),
        )
        .route("/punctum/{org}/{store}/score-text", post(post_score_text))
        .route("/punctum/{org}/{store}/reject", post(post_reject))
        .route("/punctum/{org}/{store}/advise", post(advise))
        .route(
            "/punctum/{org}/{store}/sparql",
            get(sparql_get).post(sparql_post),
        )
        .route_layer(axum::middleware::from_fn_with_state(
            app.clone(),
            enforce_store_access,
        ));

    Router::new()
        .route("/punctum/health", get(health))
        .route("/punctum/whoami", get(whoami))
        .route("/punctum/stores", get(list_stores).post(create_store))
        .route("/punctum/stores/{org}/{store}", delete(remove_store))
        .route("/punctum/krea2/bridge", get(get_krea2_bridge))
        .route("/punctum/krea2/dit-bridge", get(get_krea2_dit_bridge))
        .route("/punctum/krea2/steer-from-set", post(post_krea2_steer_from_set))
        .route("/punctum/text/bridge", get(get_text_bridge))
        .route("/punctum/rerank/bridge", get(get_rerank_bridge))
        .route(
            "/openapi.json",
            get(move || {
                let doc = openapi_for_root.clone();
                async move { Json(doc) }
            }),
        )
        .merge(store_routes)
        .merge(
            utoipa_swagger_ui::SwaggerUi::new("/punctum/swagger-ui")
                .url("/punctum/api-docs/openapi.json", openapi_doc),
        )
        .layer(axum::middleware::from_fn_with_state(app.clone(), track_telemetry))
        .layer(axum::middleware::from_fn_with_state(app.clone(), identify))
        .with_state(app)
}

fn parse_store_route_path(path: &str) -> Option<(String, String, &str)> {
    let rest = path.strip_prefix("/punctum/")?;
    if rest.starts_with("stores/") {
        return None;
    }
    let (org, rest) = rest.split_once('/')?;
    let (store, tail) = rest.split_once('/')?;
    if org.is_empty() || store.is_empty() || tail.is_empty() {
        return None;
    }
    Some((org.to_string(), store.to_string(), tail.trim_end_matches('/')))
}

async fn enforce_store_access(
    State(app): State<Shared>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let Some((org, store, tail)) = parse_store_route_path(req.uri().path()) else {
        return next.run(req).await;
    };
    let is_write = matches!(
        *req.method(),
        axum::http::Method::PUT | axum::http::Method::PATCH | axum::http::Method::DELETE
    ) || (*req.method() == axum::http::Method::POST
        && matches!(
            tail,
            "trials" | "reject" | "rescore" | "score-text" | "krea2/bridge/calibrate"
        ));

    let mode = app.current_auth_mode();
    let owner = app.machine_owner();
    let caller = req.extensions().get::<Seen>().and_then(|s| s.0.as_ref());

    let mounted = app.get_mounted_store(&org, &store);
    let parent_for_substrate = if mounted.is_none() {
        crate::store::parse_substrate_store_name(&store)
            .filter(|(base, _)| *base != "base")
            .and_then(|(base, _)| app.get_mounted_store(&org, base))
    } else {
        None
    };

    if let Some(ps) = mounted.or(parent_for_substrate) {
        let all_graphs = ps.graphs();
        let trials_only: Vec<tessera::GraphDescriptor> = all_graphs
            .iter()
            .filter(|g| g.kind.as_deref() == Some("trials"))
            .cloned()
            .collect();
        let route_graphs: &[tessera::GraphDescriptor] = match tail {
            "wins" | "queue" => &trials_only,
            _ => &all_graphs,
        };
        let check = if is_write {
            tessera::check_store_write(
                mode,
                caller,
                &ps.store_identity(),
                WRITE_SCOPE,
                owner.as_ref(),
            )
        } else {
            tessera::check_store_read(
                mode,
                caller,
                &ps.store_identity(),
                route_graphs,
                READ_SCOPE,
                owner.as_ref(),
            )
        };
        if let Err(denial) = check {
            return denial_response(denial);
        }
    } else if mode.is_enforced() || (is_write && caller.is_some()) {
        let fallback_id = tessera::StoreIdentity::new(&org, &store);
        let check = if is_write {
            tessera::check_store_write(mode, caller, &fallback_id, WRITE_SCOPE, owner.as_ref())
        } else {
            tessera::check_store_read(mode, caller, &fallback_id, &[], READ_SCOPE, owner.as_ref())
        };
        if let Err(denial) = check {
            return denial_response(denial);
        }
    }

    next.run(req).await
}

async fn track_telemetry(
    State(app): State<Shared>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    let is_work = method == axum::http::Method::POST
        || path.ends_with("/queue")
        || path.ends_with("/attribution")
        || path.ends_with("/sparql");
    let t0 = std::time::Instant::now();
    let resp = next.run(req).await;
    if is_work {
        let ok = resp.status().is_success();
        app.telemetry
            .record(ok, t0.elapsed().as_secs_f64() * 1000.0);
    }
    resp
}

async fn identify(
    State(app): State<Shared>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let authorization = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    match app.keyring.identify(authorization, now_secs) {
        Ok(caller) => {
            req.extensions_mut().insert(Seen(caller));
            next.run(req).await
        }
        Err(why) => (
            StatusCode::UNAUTHORIZED,
            [(
                header::WWW_AUTHENTICATE,
                tessera::www_authenticate_invalid_token(&why.0),
            )],
            Json(ErrorBody {
                error: format!(
                    "the token in the Authorization header was not accepted: {}. Send a current token, or no Authorization header at all.",
                    why.0
                ),
            }),
        )
            .into_response(),
    }
}

#[utoipa::path(get, path = "/punctum/whoami", tag = "meta", responses((status = 200)))]
async fn whoami(State(app): State<Shared>, axum::Extension(seen): axum::Extension<Seen>) -> Response {
    Json(serde_json::json!({
        "identity": app.keyring.provider_name(),
        "caller": seen.0.as_ref().map(|c| c.subject.clone()),
        "actor": seen.0.as_ref().and_then(|c| c.actor.clone()),
    }))
    .into_response()
}

#[utoipa::path(get, path = "/punctum/health", tag = "meta", responses((status = 200)))]
async fn health(State(app): State<Shared>) -> Response {
    let stores: Vec<_> = app
        .stores_snapshot()
        .iter()
        .map(|s| {
            let scored = s.scores.read().map(|m| m.len()).unwrap_or(0);
            let trials = s.trial_count();
            let last_rescore = s
                .rescore_status
                .read()
                .ok()
                .and_then(|m| m.get("punctum").map(|r| r.last_full_rescore_at.clone()));
            serde_json::json!({
                "org": s.org,
                "store": s.name,
                "trials": trials,
                "scoredImages": scored,
                "as_of": {
                    "trials": trials,
                    "scoredImages": scored,
                    "lastFullRescoreAt": last_rescore,
                    "probeScaling": crate::probe::PROBE_SCALING_VERSION,
                },
            })
        })
        .collect();
    Json(serde_json::json!({
        "ok": true,
        "service": "punctumd",
        "version": env!("CARGO_PKG_VERSION"),
        "port": app.port,
        "started": app.started.to_rfc3339(),
        "startedAt": app.started.to_rfc3339(),
        "authMode": app.current_auth_mode().as_str(),
        "probeScaling": crate::probe::PROBE_SCALING_VERSION,
        "panUrl": app.pan_url,
        "last2h": app.telemetry.snapshot_json(),
        "vectorPool": {
            "mode": "pan-remote",
            "configuredEmbeddings": app.pan.embeddings(),
            "images": app.pan.total_images(),
            "dim": app.pan.dim(),
            "matrixReady": app.pan.is_ready(),
            "panStores": app.pan.pan_store_count(),
            "activeIndexesByStore": app.pan.cached_stores().into_iter().map(|st| {
                let active: Vec<String> = app
                    .pan
                    .active_indexes_for_store(&st)
                    .into_iter()
                    .map(|(n, _)| n)
                    .collect();
                (st.slug, serde_json::json!(active))
            }).collect::<serde_json::Map<String, serde_json::Value>>(),
            "storeStats": app.pan.all_store_stats().into_iter().map(|(slug, (scored, excluded))| {
                (slug, serde_json::json!({ "scored": scored, "excluded": excluded }))
            }).collect::<serde_json::Map<String, serde_json::Value>>(),
        },
        "stores": stores,
    }))
    .into_response()
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AxesResponse {
    pub axes: Vec<crate::store::AxisSummary>,
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/axes",
    tag = "meta",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
    ),
    responses((status = 200, body = AxesResponse), (status = 404, body = ErrorBody))
)]
async fn get_axes(State(app): State<Shared>, Path(id): Path<(String, String)>) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    Json(AxesResponse {
        axes: ps.list_axes(),
    })
    .into_response()
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct StatusResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_full_rescore_at: Option<String>,
    pub pan_stores: usize,
    pub axes: Vec<crate::store::AxisStatus>,
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/status",
    tag = "meta",
    description = "Report when the full Pan corpus was last rescored, overall and per axis, along with trial counts and the next automatic rescore threshold.",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
    ),
    responses((status = 200, body = StatusResponse), (status = 404, body = ErrorBody))
)]
async fn get_status(State(app): State<Shared>, Path(id): Path<(String, String)>) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let (last_full_rescore_at, axes) = ps.status_snapshot();
    Json(StatusResponse {
        last_full_rescore_at,
        pan_stores: app.pan.pan_store_count(),
        axes,
    })
    .into_response()
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RescoreRequest {
    /// Optional axis slug to retrain and rescore across all Pan stores. Omit to rescore every axis that has at least 3 trials.
    #[serde(default)]
    pub axis: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RescoreResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_full_rescore_at: Option<String>,
    pub axes_updated: Vec<String>,
    pub axes_skipped: Vec<String>,
    pub status: StatusResponse,
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/rescore",
    tag = "meta",
    description = "On-demand retrain and full-database rescore across all Pan stores for one axis (if `axis` is given) or all axes with at least 3 trials.",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
    ),
    request_body(content = Option<RescoreRequest>, content_type = "application/json"),
    responses((status = 200, body = RescoreResponse), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_rescore(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    body: Option<Json<RescoreRequest>>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let req = body.map(|Json(r)| r).unwrap_or_default();
    let targets: Vec<String> = if let Some(ref raw) = req.axis {
        match validate_axis(&ps, Some(raw)) {
            Ok(slug) => vec![slug],
            Err(r) => return r,
        }
    } else {
        ps.known_axis_slugs()
    };

    let pan = Arc::clone(&app.pan);
    let ps_bg = Arc::clone(&ps);
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<String>, Vec<String>)> {
        let mut updated = Vec::new();
        let mut skipped = Vec::new();
        for slug in targets {
            if ps_bg.retrain_axis_via_pan(&pan, &slug)? {
                updated.push(slug);
            } else {
                skipped.push(slug);
            }
        }
        Ok((updated, skipped))
    })
    .await;

    match res {
        Ok(Ok((axes_updated, axes_skipped))) => {
            let (last_full_rescore_at, axes) = ps.status_snapshot();
            let status = StatusResponse {
                last_full_rescore_at: last_full_rescore_at.clone(),
                pan_stores: app.pan.pan_store_count(),
                axes,
            };
            Json(RescoreResponse {
                last_full_rescore_at,
                axes_updated,
                axes_skipped,
                status,
            })
            .into_response()
        }
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::IntoParams)]
#[serde(rename_all = "camelCase")]
#[into_params(parameter_in = Query)]
pub struct QueueParams {
    #[serde(default = "default_format")]
    pub format: TrialFormat,
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Axis slug or IRI (`punctum`, `aesthetic`, `technical`, `narrative`, `emotional-intensity`, `arousal`, `weirdness`). Defaults to `punctum`.
    #[serde(default)]
    pub axis: Option<String>,
    #[serde(default)]
    pub pan_store: Option<String>,
    #[serde(default)]
    pub set_id: Option<String>,
    /// Optional comma-separated list of bare image IDs or canonical Pan image IRIs
    /// already buffered/shown client-side so `pand` excludes them at the source.
    #[serde(default)]
    pub exclude_ids: Option<String>,
    /// Exclude images marked `pan:punctumSteered true` in Pan so preference duels
    /// do not train on steered outputs (defaults to `true`).
    #[serde(default = "default_exclude_steered")]
    pub exclude_steered: bool,
}

fn default_exclude_steered() -> bool {
    true
}

fn default_format() -> TrialFormat {
    TrialFormat::Duel
}

fn default_limit() -> usize {
    20
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/queue",
    tag = "queue",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        QueueParams
    ),
    responses((status = 200, body = QueueResponse), (status = 404, body = ErrorBody))
)]
async fn get_queue(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<QueueParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let pan = Arc::clone(&app.pan);
    let pan_store = q.pan_store.clone();
    let set_id = q.set_id.clone();
    let format = q.format;
    let limit = q.limit;
    let exclude_steered = q.exclude_steered;
    let extra_excludes: Vec<String> = q
        .exclude_ids
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let res = tokio::task::spawn_blocking(move || -> QueueResponse {
        let slates = ps.build_queue_via_pan(
            &pan,
            &axis,
            format,
            limit,
            pan_store.as_deref(),
            set_id.as_deref(),
            &extra_excludes,
            exclude_steered,
        );
        QueueResponse { slates }
    })
    .await;

    match res {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(get, path = "/punctum/stores", tag = "meta", responses((status = 200)))]
async fn list_stores(
    State(app): State<Shared>,
    axum::Extension(seen): axum::Extension<Seen>,
) -> Response {
    let mode = app.current_auth_mode();
    let owner = app.machine_owner();
    let out: Vec<_> = app
        .stores_snapshot()
        .iter()
        .map(|s| {
            let graphs = s.graphs();
            let trials_only: Vec<tessera::GraphDescriptor> = graphs
                .iter()
                .filter(|g| g.kind.as_deref() == Some("trials"))
                .cloned()
                .collect();
            let readable = tessera::check_store_read(
                mode,
                seen.0.as_ref(),
                &s.store_identity(),
                if trials_only.is_empty() {
                    &graphs
                } else {
                    &trials_only
                },
                READ_SCOPE,
                owner.as_ref(),
            )
            .is_ok();
            let mut obj = serde_json::Map::new();
            obj.insert("org".into(), serde_json::json!(s.org));
            obj.insert("store".into(), serde_json::json!(s.name));
            obj.insert("base".into(), serde_json::json!(s.base));
            if readable {
                obj.insert("folder".into(), serde_json::json!(s.root));
            }
            obj.insert("graphs".into(), serde_json::json!(graphs));
            obj.insert(
                "as_of".into(),
                serde_json::json!({
                    "loaded": app.started.to_rfc3339(),
                    "trials": s.trial_count(),
                }),
            );
            serde_json::Value::Object(obj)
        })
        .collect();
    Json(out).into_response()
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct CreateStoreRequest {
    pub org: String,
    pub store: String,
    #[serde(default)]
    pub root: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct CreateStoreResponse {
    pub created: bool,
    pub org: String,
    pub store: String,
    pub folder: String,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RemoveStoreResponse {
    pub removed: bool,
    pub org: String,
    pub store: String,
}

#[utoipa::path(
    post,
    path = "/punctum/stores",
    tag = "meta",
    request_body = CreateStoreRequest,
    responses((status = 201, body = CreateStoreResponse), (status = 200, body = CreateStoreResponse))
)]
async fn create_store(
    State(app): State<Shared>,
    axum::Extension(seen): axum::Extension<Seen>,
    Json(req): Json<CreateStoreRequest>,
) -> Response {
    let org = req.org.trim().to_string();
    let store = req.store.trim().to_string();
    if !crate::store::is_safe_slug(&org) || !crate::store::is_safe_slug(&store) {
        return error(
            StatusCode::BAD_REQUEST,
            format!("invalid org/store slug '{org}/{store}'; use ASCII letters, digits, '-', '_' or '.'"),
        );
    }

    let mode = app.current_auth_mode();
    let owner = app.machine_owner();
    let target_id = tessera::StoreIdentity::new(&org, &store);
    if let Err(denial) =
        tessera::check_store_write(mode, seen.0.as_ref(), &target_id, WRITE_SCOPE, owner.as_ref())
    {
        return denial_response(denial);
    }

    if let Some(existing) = app.get_mounted_store(&org, &store) {
        return (
            StatusCode::OK,
            Json(CreateStoreResponse {
                created: false,
                org,
                store,
                folder: existing.root.display().to_string(),
            }),
        )
            .into_response();
    }

    let data_dir = req
        .root
        .map(|s| std::path::PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| app.judges_dir.join(&org).join(&store));

    let mut guard = app.stores.write().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.iter().find(|s| s.org == org && s.name == store) {
        return (
            StatusCode::OK,
            Json(CreateStoreResponse {
                created: false,
                org,
                store,
                folder: existing.root.display().to_string(),
            }),
        )
            .into_response();
    }

    let opened = match PunctumStore::open_substrate(&org, &store, &store, &data_dir, data_dir.clone()) {
        Ok(ps) => ps,
        Err(e) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed opening store {org}/{store} at {}: {e:#}", data_dir.display()),
            );
        }
    };

    if let Err(e) = crate::store::upsert_registered_judge(
        &app.judges_dir,
        crate::store::RegisteredJudgeStore {
            org: org.clone(),
            store: store.clone(),
            root: data_dir.clone(),
        },
    ) {
        return error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("opened store {org}/{store} but failed persisting stores.json: {e:#}"),
        );
    }

    let folder = opened.root.display().to_string();
    guard.push(Arc::new(opened));
    drop(guard);

    (
        StatusCode::CREATED,
        Json(CreateStoreResponse {
            created: true,
            org,
            store,
            folder,
        }),
    )
        .into_response()
}

#[utoipa::path(
    delete,
    path = "/punctum/stores/{org}/{store}",
    tag = "meta",
    params(("org" = String, Path), ("store" = String, Path)),
    responses((status = 200, body = RemoveStoreResponse))
)]
async fn remove_store(
    State(app): State<Shared>,
    axum::Extension(seen): axum::Extension<Seen>,
    Path((org, store)): Path<(String, String)>,
) -> Response {
    let mode = app.current_auth_mode();
    let owner = app.machine_owner();
    let target_id = tessera::StoreIdentity::new(&org, &store);
    if let Err(denial) =
        tessera::check_store_write(mode, seen.0.as_ref(), &target_id, WRITE_SCOPE, owner.as_ref())
    {
        return denial_response(denial);
    }

    let mut guard = app.stores.write().unwrap_or_else(|e| e.into_inner());
    let before = guard.len();
    guard.retain(|s| !(s.org == org && s.name == store));
    let unmounted = guard.len() < before;
    drop(guard);

    let _ = crate::store::remove_registered_judge(&app.judges_dir, &org, &store);
    Json(RemoveStoreResponse {
        removed: unmounted,
        org,
        store,
    })
    .into_response()
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct NewTrial {
    #[serde(default = "default_axis")]
    pub axis_id: String,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub stimulus_id: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    pub trial_format: TrialFormat,
    pub trial_outcome: TrialOutcome,
    pub candidates: Vec<CandidateSlot>,
    #[serde(default)]
    pub winner_id: Option<String>,
    #[serde(default)]
    pub sampling_strategy: Option<SamplingStrategy>,
    #[serde(default)]
    pub decision_milliseconds: Option<i64>,
}

fn default_axis() -> String {
    "punctum".into()
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/trials",
    tag = "trials",
    request_body = NewTrial,
    responses((status = 201, body = TrialRecord), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_trial(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    axum::Extension(seen): axum::Extension<Seen>,
    Json(body): Json<NewTrial>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis_slug = match validate_axis(&ps, Some(&body.axis_id)) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let author = body
        .author
        .or_else(|| seen.0.as_ref().map(|c| c.subject.clone()))
        .unwrap_or_else(|| ps.name.clone());
    // Human UI judges use a 30s AFK cutoff; substrate-qualified agent judges
    // (`<name>-on-<substrate>`) routinely take 30s-5m per tool+vision turn.
    let afk_threshold_ms = if crate::store::parse_substrate_store_name(&ps.name).is_some() {
        600_000
    } else {
        30_000
    };
    let is_afk = body
        .decision_milliseconds
        .is_some_and(|ms| ms > afk_threshold_ms);
    let record = TrialRecord {
        id: new_id(),
        axis_id: body.axis_id,
        run_id: body.run_id,
        stimulus_id: body.stimulus_id,
        author,
        trial_format: body.trial_format,
        trial_outcome: body.trial_outcome,
        candidates: body.candidates,
        winner_id: body.winner_id,
        sampling_strategy: body.sampling_strategy,
        decision_milliseconds: body.decision_milliseconds,
        is_afk,
        created_date: now(),
    };
    let rec_clone = record.clone();
    let ps_for_write = Arc::clone(&ps);
    let pan = Arc::clone(&app.pan);
    match tokio::task::spawn_blocking(move || ps_for_write.record_trial(&rec_clone)).await {
        Ok(Ok(_)) => {
            let count = ps.trial_count_for_axis(&axis_slug);
            if count >= 3 && (count <= 25 || count % 10 == 0) {
                let ps_bg = Arc::clone(&ps);
                tokio::task::spawn_blocking(move || {
                    if let Err(e) = ps_bg.retrain_axis_via_pan(&pan, &axis_slug) {
                        eprintln!("punctumd: background probe retrain error ({axis_slug}): {e:#}");
                    }
                });
            }
            (StatusCode::CREATED, Json(record)).into_response()
        }
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RejectRequest {
    /// Canonical Pan image IRI (`https://subtexture.org/.../pan/Image/{id}`) or media id.
    pub image_id: String,
    /// Optional active screen format (`solo` | `duel` | `quad`); when provided,
    /// returns a fresh replacement slate immediately so the UI can discard & reshuffle.
    #[serde(default)]
    pub format: Option<TrialFormat>,
    #[serde(default)]
    pub axis: Option<String>,
    #[serde(default)]
    pub pan_store: Option<String>,
    #[serde(default)]
    pub set_id: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RejectResponse {
    pub image_id: String,
    pub rejected_in_pan: bool,
    pub trial_discarded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replacement_slate: Option<QueueSlate>,
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/reject",
    tag = "trials",
    request_body = RejectRequest,
    description = "Mark a broken/mutant image as pan:isRejected true in pand, immediately evict it from the live queue pool without recording a taste trial, and optionally return a fresh replacement slate.",
    responses((status = 200, body = RejectResponse), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody), (status = 502, body = ErrorBody))
)]
async fn post_reject(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    headers: axum::http::HeaderMap,
    Json(req): Json<RejectRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    if let Err(r) = validate_axis(&ps, req.axis.as_deref()) {
        return r;
    }
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let pan = Arc::clone(&app.pan);

    let res = tokio::task::spawn_blocking(move || -> Result<RejectResponse, (StatusCode, String)> {
        let trimmed = req
            .image_id
            .trim()
            .trim_start_matches('<')
            .trim_end_matches('>');
        let media_id = trimmed
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (StatusCode::BAD_REQUEST, "empty imageId".to_string()))?;

        let full_iri = trimmed.to_string();

        let store_slug = crate::vectors::parse_pan_image_iri(&full_iri)
            .map(|(org, st, _)| format!("{org}/{st}"));

        // 1. Write `pan:isRejected true` to `pand` (single source of truth).
        pan.reject_media(media_id, store_slug.as_deref(), auth_header.as_deref())
            .map_err(|msg| (StatusCode::BAD_GATEWAY, msg))?;

        // 2. Drop any taste score entry across all axes; `pand`'s live graph already excludes it on the next `/score`.
        if let Ok(mut scores) = ps.scores.write() {
            scores.remove(&full_iri);
        }
        if let Ok(mut by_axis) = ps.scores_by_axis.write() {
            for map in by_axis.values_mut() {
                map.remove(&full_iri);
            }
        }

        // 3. Optionally build one clean replacement slate so the UI reshuffles immediately.
        let axis = req.axis.as_deref().unwrap_or("punctum");
        let replacement_slate = req.format.and_then(|fmt| {
            ps.build_queue_via_pan(
                &pan,
                axis,
                fmt,
                1,
                req.pan_store.as_deref(),
                req.set_id.as_deref(),
                std::slice::from_ref(&full_iri),
                true,
            )
            .into_iter()
            .next()
        });

        Ok(RejectResponse {
            image_id: full_iri,
            rejected_in_pan: true,
            trial_discarded: true,
            replacement_slate,
        })
    })
    .await;

    match res {
        Ok(Ok(resp)) => Json(resp).into_response(),
        Ok(Err((code, msg))) => error(code, msg),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::IntoParams)]
#[serde(rename_all = "camelCase")]
#[into_params(parameter_in = Query)]
pub struct WinsParams {
    /// Axis slug (`punctum`, `arousal`, `aesthetic`, `narrative`, `emotional-intensity`, `technical`, `weirdness`). Defaults to `punctum`.
    #[serde(default)]
    pub axis: Option<String>,
    /// Optional Pan store filter (`org/store`, e.g. `acme/maker`).
    #[serde(default)]
    pub pan_store: Option<String>,
    /// Optional trial layout filter (`solo`, `duel`, `trio`, `quad`).
    #[serde(default)]
    pub format: Option<TrialFormat>,
    /// Optional upper bound on decisionMilliseconds (e.g. `2500` for fast gut-level choices).
    #[serde(default)]
    pub max_ms: Option<i64>,
    /// Sort order: `recent` (default, newest first), `fastest`, or `score`.
    #[serde(default)]
    pub sort: Option<String>,
    #[serde(default = "default_wins_limit")]
    pub limit: usize,
}

fn default_wins_limit() -> usize {
    500
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/wins",
    tag = "trials",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        WinsParams
    ),
    description = "Return non-AFK winning trials on an axis together with the defeated candidate images, decision latency, and live axis scores.",
    responses((status = 200, body = crate::store::WinsResponse), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn get_wins(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<WinsParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let resp = ps.winning_trials(
        &axis,
        q.pan_store.as_deref(),
        q.format,
        q.max_ms,
        q.sort.as_deref(),
        q.limit,
    );
    Json(resp).into_response()
}

#[derive(Deserialize, utoipa::IntoParams)]
#[serde(rename_all = "camelCase")]
#[into_params(parameter_in = Query)]
pub struct AttributionParams {
    /// Target Pan image IRI, `org/store/id`, or bare image id.
    pub image: String,
    /// Optional defeated/comparison image IRI, `org/store/id`, or bare image id for duel attribution.
    #[serde(default)]
    pub compare: Option<String>,
    /// Axis slug (`punctum`, `arousal`, `aesthetic`, `narrative`, `emotional-intensity`, `technical`, `weirdness`). Defaults to `punctum`.
    #[serde(default)]
    pub axis: Option<String>,
    /// Optional Pan store (`org/store`) used when `image` or `compare` is passed as a bare id.
    #[serde(default)]
    pub pan_store: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AttributionPairInput {
    pub image_id: String,
    #[serde(default)]
    pub compare_image_id: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AttributionBatchRequest {
    #[serde(default)]
    pub axis: Option<String>,
    #[serde(default)]
    pub pan_store: Option<String>,
    pub items: Vec<AttributionPairInput>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AttributionBatchResponse {
    pub axis: String,
    pub items: Vec<crate::probe::ImageAttribution>,
}

#[derive(Deserialize, utoipa::IntoParams)]
struct ConsensusParams {
    #[serde(default)]
    axis: Option<String>,
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/consensus",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        ConsensusParams
    ),
    description = "Inspect the fitted M_core + S_vis Generalized Procrustes consensus workspace diagnostics, 5-fold cross-spoke holdout alignment, rotation null p-value, and Perceiver Horizon latency correlation.",
    responses((status = 200, body = crate::consensus::ConsensusDiagnostics), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn get_consensus(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<ConsensusParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || ps.consensus_diagnostics_via_pan(&pan, &axis))
        .await;
    match res {
        Ok(Ok(diag)) => Json(diag).into_response(),
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/ablation",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        ConsensusParams
    ),
    description = "Run a read-only head-to-head 5-fold CV ablation comparing unit-block-v2 against M_core + S_vis consensus variants on the same trial set.",
    responses((status = 200, body = crate::store::AblationReport), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn get_ablation(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<ConsensusParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || ps.ablation_via_pan(&pan, &axis)).await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::IntoParams)]
struct MasterKeyParams {
    #[serde(default)]
    axis: Option<String>,
    #[serde(default)]
    rank: Option<usize>,
}

#[derive(Deserialize, utoipa::IntoParams)]
struct AnchorsParams {
    #[serde(default)]
    axis: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct AnchorsResponse {
    axis: String,
    count: usize,
    image_ids: Vec<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct ExternalAnchorInput {
    image_id: String,
    vector_f16_base64: String,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct Krea2CalibrateRequest {
    #[serde(default)]
    axis: Option<String>,
    spoke_name: String,
    #[serde(default)]
    rank: Option<usize>,
    anchors: Vec<ExternalAnchorInput>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct Krea2CalibrateLiveRequest {
    #[serde(default)]
    axis: Option<String>,
    #[serde(default)]
    pan_store: Option<String>,
    #[serde(default)]
    encode_url: Option<String>,
    #[serde(default)]
    taps: Option<Vec<usize>>,
    #[serde(default)]
    pool: Option<String>,
    #[serde(default)]
    text_source: Option<String>,
    #[serde(default)]
    max_anchors: Option<usize>,
    #[serde(default)]
    batch_size: Option<usize>,
    #[serde(default)]
    rank: Option<usize>,
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/master-key",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        MasterKeyParams
    ),
    description = "Extract the portable 512-byte Core Intuition Capsule and rank-r UNLOCK Master Key in M_core.",
    responses((status = 200, body = crate::consensus::MasterKeyCapsule), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn get_master_key(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<MasterKeyParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let rank = q.rank.unwrap_or(8).clamp(1, 12);
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || ps.master_key_via_pan(&pan, &axis, rank)).await;
    match res {
        Ok(Ok(cap)) => Json(cap).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/anchors",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        AnchorsParams
    ),
    description = "List unique judged image IRIs forming the anchor pool for an axis.",
    responses((status = 200, body = AnchorsResponse), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn get_anchors(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<AnchorsParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let limit = q.limit.unwrap_or(2500).clamp(1, 10_000);
    let image_ids = ps.anchor_ids_for_axis(&axis, limit);
    Json(AnchorsResponse {
        axis,
        count: image_ids.len(),
        image_ids,
    })
    .into_response()
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/krea2/calibrate",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
    ),
    request_body = Krea2CalibrateRequest,
    description = "Calibrate an external conditioning spoke (e.g. Krea2 Qwen3-VL-4B) onto M_core, verify 5-fold holdout + 1,000-draw rotation null + zero-render prompt duel transfer, and return the pulled-back UNLOCK steering vector.",
    responses((status = 200, body = crate::consensus::ExternalSpokeCalibrationReport), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_krea2_calibrate(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Json(req): Json<Krea2CalibrateRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    if req.spoke_name.trim().is_empty() {
        return error(StatusCode::BAD_REQUEST, "spokeName must not be empty");
    }
    let rank = req.rank.unwrap_or(8).clamp(1, 12);
    let mut decoded: Vec<(String, Vec<f32>)> = Vec::with_capacity(req.anchors.len());
    for a in &req.anchors {
        let Some(iri) = ps.resolve_image_iri(&a.image_id, None) else {
            continue;
        };
        match crate::consensus::decode_f16le_b64(&a.vector_f16_base64) {
            Ok(v) => decoded.push((iri, v)),
            Err(e) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    format!("anchor {}: {e}", a.image_id),
                )
            }
        }
    }
    let spoke_name = req.spoke_name.trim().to_string();
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || {
        ps.calibrate_external_spoke_via_pan(&pan, &axis, &spoke_name, rank, &decoded)
    })
    .await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::IntoParams)]
#[serde(rename_all = "camelCase")]
struct Krea2SteerParams {
    /// Comma-separated axis specs, e.g. `punctum:0.20` or `punctum:0.15,aesthetic:0.10,arousal:-0.05`.
    #[serde(default)]
    axes: Option<String>,
    /// Optional explicit eta override (radians, clamped to [-0.50, 0.50]).
    #[serde(default)]
    eta: Option<f32>,
    /// Optional comma-separated tap indices (default: all passing bridge taps).
    #[serde(default)]
    taps: Option<String>,
    /// Optional Stage 2 `S_vis` DiT visual-craft shell steering strength (default 0.08 when dit-bridge is calibrated; pass 0 to disable).
    #[serde(default)]
    dit_eta: Option<f32>,
    /// Optional comma-separated DiT block indices (e.g. `13,19`; default: all passing DiT blocks).
    #[serde(default)]
    dit_blocks: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct DitBlockAnchorsInput {
    block_index: usize,
    #[serde(default)]
    step_index: Option<usize>,
    anchors: Vec<ExternalAnchorInput>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct Krea2DitBridgeCalibrateRequest {
    #[serde(default)]
    axis: Option<String>,
    #[serde(default)]
    pan_store: Option<String>,
    blocks: Vec<DitBlockAnchorsInput>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
struct Krea2SteerFromSetRequest {
    /// Explicit positive Pan image IRIs or `{org}/{store}/{id}` shorthands.
    #[serde(default)]
    positive_image_ids: Vec<String>,
    /// Optional Pan ImageSet spec `{org}/{store}/{setId}` whose images form the positive set.
    #[serde(default)]
    positive_set: Option<String>,
    /// Optional explicit negative Pan image IRIs to contrast against (defaults to corpus mean).
    #[serde(default)]
    negative_image_ids: Vec<String>,
    /// Optional Pan ImageSet spec `{org}/{store}/{setId}` whose images form the negative set.
    #[serde(default)]
    negative_set: Option<String>,
    /// Human-readable label stamped into PNG provenance (e.g. `cat+nighttime`).
    #[serde(default)]
    label: Option<String>,
    /// Steering strength in radians (default 0.20, clamped to [-0.50, 0.50]).
    #[serde(default)]
    eta: Option<f32>,
    /// Optional explicit tap indices (default: all passing bridge taps).
    #[serde(default)]
    taps: Option<Vec<usize>>,
}

#[utoipa::path(
    get,
    path = "/punctum/krea2/bridge",
    tag = "attribution",
    description = "Inspect the cached universal M_core <-> Krea2 Plato's Compass rotation bridge.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus))
)]
async fn get_krea2_bridge(State(app): State<Shared>) -> Response {
    let status = app
        .krea2_bridge
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|b| b.status()))
        .unwrap_or_else(crate::compass::Krea2CompassBridge::uncalibrated_status);
    Json(status).into_response()
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/krea2/bridge/calibrate",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "anchor source org"),
        ("store" = String, Path, description = "anchor source store"),
    ),
    request_body = Krea2CalibrateLiveRequest,
    description = "Calibrate and persist the universal M_core <-> Krea2 rotation bridge once from this store's anchor pool so any judge, axis mix, or ad-hoc Pan set can steer Krea2 in < 2 ms.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_krea2_bridge_calibrate(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    headers: axum::http::HeaderMap,
    Json(req): Json<Krea2CalibrateLiveRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let encode_url = req
        .encode_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:7407/forge-neo/sdapi/v1/punctum-encode".to_string());
    let taps = req
        .taps
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![7, 8, 9, 10]);
    let pool = req.pool.unwrap_or_else(|| "mean".to_string());
    let text_source = req
        .text_source
        .unwrap_or_else(|| "prompt_or_caption".to_string());
    let max_anchors = req.max_anchors.unwrap_or(1500).clamp(64, 3000);
    let batch_size = req.batch_size.unwrap_or(32).clamp(1, 64);
    let pan_store = req.pan_store.clone();
    let caller_auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    let pan = Arc::clone(&app.pan);
    let save_path = app.krea2_bridge_path.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<crate::compass::Krea2CompassBridge> {
        let bridge = ps.calibrate_krea2_bridge_via_pan(
            &pan,
            &axis,
            &encode_url,
            caller_auth.as_deref(),
            &taps,
            &pool,
            &text_source,
            max_anchors,
            batch_size,
            pan_store.as_deref(),
        )?;
        bridge.save_to_path(&save_path)?;
        Ok(bridge)
    })
    .await;

    match res {
        Ok(Ok(bridge)) => {
            let status = bridge.status();
            if let Ok(mut guard) = app.krea2_bridge.write() {
                *guard = Some(Arc::new(bridge));
            }
            Json(status).into_response()
        }
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/krea2/dit-bridge",
    tag = "attribution",
    description = "Inspect the cached universal Stage 2 S_vis <-> SingleStreamDiT visual-craft shell rotation bridge.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus))
)]
async fn get_krea2_dit_bridge(State(app): State<Shared>) -> Response {
    let status = app
        .dit_bridge
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|b| b.status()))
        .unwrap_or_else(crate::compass::Krea2CompassBridge::uncalibrated_status);
    Json(status).into_response()
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/krea2/dit-bridge/calibrate",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "workspace source org"),
        ("store" = String, Path, description = "workspace source store"),
    ),
    request_body = Krea2DitBridgeCalibrateRequest,
    description = "Calibrate and persist the universal Stage 2 S_vis <-> SingleStreamDiT visual-craft shell bridge from captured DiT mid-block descriptors.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_krea2_dit_bridge_calibrate(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Json(req): Json<Krea2DitBridgeCalibrateRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    if req.blocks.is_empty() {
        return error(StatusCode::BAD_REQUEST, "blocks must not be empty");
    }
    let pan_hint = req.pan_store.as_deref();
    let mut blocks_data: Vec<(usize, usize, Vec<(String, Vec<f32>)>)> =
        Vec::with_capacity(req.blocks.len());
    for blk in &req.blocks {
        let mut decoded = Vec::with_capacity(blk.anchors.len());
        for a in &blk.anchors {
            let Some(iri) = ps.resolve_image_iri(&a.image_id, pan_hint) else {
                continue;
            };
            match crate::consensus::decode_f16le_b64(&a.vector_f16_base64) {
                Ok(v) => decoded.push((iri, v)),
                Err(e) => {
                    return error(
                        StatusCode::BAD_REQUEST,
                        format!("block {} anchor {}: {e}", blk.block_index, a.image_id),
                    )
                }
            }
        }
        blocks_data.push((blk.block_index, blk.step_index.unwrap_or(3), decoded));
    }

    let pan = Arc::clone(&app.pan);
    let save_path = app.dit_bridge_path.clone();
    let res = tokio::task::spawn_blocking(
        move || -> anyhow::Result<crate::compass::Krea2CompassBridge> {
            let bridge = ps.calibrate_krea2_dit_shell_bridge_via_pan(&pan, &axis, &blocks_data)?;
            bridge.save_to_path(&save_path)?;
            Ok(bridge)
        },
    )
    .await;

    match res {
        Ok(Ok(bridge)) => {
            let status = bridge.status();
            if let Ok(mut guard) = app.dit_bridge.write() {
                *guard = Some(Arc::new(bridge));
            }
            Json(status).into_response()
        }
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/krea2/steer",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        Krea2SteerParams
    ),
    description = "Generate a ready-to-render Krea2 Punctum Steer payload for one or more weighted axes of this judge using the cached universal bridge (plus Stage 2 S_vis DiT shell steering when calibrated).",
    responses((status = 200, body = crate::compass::Krea2SteerPayload), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody), (status = 503, body = ErrorBody))
)]
async fn get_krea2_steer(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<Krea2SteerParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let Some(bridge) = app.krea2_bridge.read().ok().and_then(|g| g.clone()) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Krea2 compass bridge is not calibrated yet; POST /punctum/{org}/{store}/krea2/bridge/calibrate first",
        );
    };
    let dit_bridge = app.dit_bridge.read().ok().and_then(|g| g.clone());
    let axes_spec = q
        .axes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("punctum")
        .to_string();
    let taps_filter: Option<Vec<usize>> = q.taps.as_deref().map(|s| {
        s.split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect()
    });
    let dit_blocks_filter: Option<Vec<usize>> = q.dit_blocks.as_deref().map(|s| {
        s.split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect()
    });
    let eta = q.eta;
    let dit_eta = q.dit_eta;
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || {
        ps.steer_krea2_two_stage(
            &pan,
            &bridge,
            dit_bridge.as_deref(),
            &axes_spec,
            eta,
            taps_filter.as_deref(),
            dit_eta,
            dit_blocks_filter.as_deref(),
        )
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/text/bridge",
    tag = "attribution",
    description = "Inspect the cached universal M_core <-> Causal Text LLM Plato's Compass rotation bridge.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus))
)]
async fn get_text_bridge(State(app): State<Shared>) -> Response {
    let status = app
        .text_bridge
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|b| b.status()))
        .unwrap_or_else(crate::compass::Krea2CompassBridge::uncalibrated_status);
    Json(status).into_response()
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/text/bridge/calibrate",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "anchor source org"),
        ("store" = String, Path, description = "anchor source store"),
    ),
    request_body = Krea2CalibrateLiveRequest,
    description = "Calibrate and persist the universal M_core <-> Causal Text LLM rotation bridge once from this store's anchor captions so any judge can steer prose generation in < 2 ms.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_text_bridge_calibrate(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    headers: axum::http::HeaderMap,
    Json(req): Json<Krea2CalibrateLiveRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let encode_url = req
        .encode_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:7406/percept/text-encode".to_string());
    let taps = req
        .taps
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![32, 36, 40]);
    let pool = req.pool.unwrap_or_else(|| "mean".to_string());
    let text_source = req
        .text_source
        .unwrap_or_else(|| "prompt_or_caption".to_string());
    let max_anchors = req.max_anchors.unwrap_or(1500).clamp(64, 3000);
    let batch_size = req.batch_size.unwrap_or(32).clamp(1, 64);
    let pan_store = req.pan_store.clone();
    let caller_auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    let pan = Arc::clone(&app.pan);
    let save_path = app.text_bridge_path.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<crate::compass::Krea2CompassBridge> {
        let bridge = ps.calibrate_krea2_bridge_via_pan(
            &pan,
            &axis,
            &encode_url,
            caller_auth.as_deref(),
            &taps,
            &pool,
            &text_source,
            max_anchors,
            batch_size,
            pan_store.as_deref(),
        )?;
        bridge.save_to_path(&save_path)?;
        Ok(bridge)
    })
    .await;

    match res {
        Ok(Ok(bridge)) => {
            let status = bridge.status();
            if let Ok(mut guard) = app.text_bridge.write() {
                *guard = Some(Arc::new(bridge));
            }
            Json(status).into_response()
        }
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/text/steer",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        Krea2SteerParams
    ),
    description = "Generate a ready-to-apply Causal Text LLM steering vector map for one or more weighted axes of this judge using the cached universal text bridge.",
    responses((status = 200, body = crate::compass::Krea2SteerPayload), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody), (status = 503, body = ErrorBody))
)]
async fn get_text_steer(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<Krea2SteerParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let Some(bridge) = app.text_bridge.read().ok().and_then(|g| g.clone()) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Text compass bridge is not calibrated yet; POST /punctum/{org}/{store}/text/bridge/calibrate first",
        );
    };
    let axes_spec = q
        .axes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("punctum")
        .to_string();
    let taps_filter: Option<Vec<usize>> = q.taps.as_deref().map(|s| {
        s.split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect()
    });
    let eta = q.eta;
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || {
        ps.steer_krea2_with_bridge(&pan, &bridge, &axes_spec, eta, taps_filter.as_deref())
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/rerank/bridge",
    tag = "attribution",
    description = "Inspect the cached universal M_core <-> Cross-Encoder Reranker Plato's Compass rotation bridge.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus))
)]
async fn get_rerank_bridge(State(app): State<Shared>) -> Response {
    let status = app
        .rerank_bridge
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|b| b.status()))
        .unwrap_or_else(crate::compass::Krea2CompassBridge::uncalibrated_status);
    Json(status).into_response()
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/rerank/bridge/calibrate",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "anchor source org"),
        ("store" = String, Path, description = "anchor source store"),
    ),
    request_body = Krea2CalibrateLiveRequest,
    description = "Calibrate and persist the universal M_core <-> Cross-Encoder Reranker rotation bridge once from this store's anchor captions so any judge's 512-byte capsule can steer reranking.",
    responses((status = 200, body = crate::compass::Krea2BridgeStatus), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_rerank_bridge_calibrate(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    headers: axum::http::HeaderMap,
    Json(req): Json<Krea2CalibrateLiveRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let encode_url = req
        .encode_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:7514/rerank-encode".to_string());
    let taps = req
        .taps
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![24, 27, 30, 33]);
    let pool = req.pool.unwrap_or_else(|| "query_span_mean".to_string());
    let text_source = req
        .text_source
        .unwrap_or_else(|| "prompt_or_caption".to_string());
    let max_anchors = req.max_anchors.unwrap_or(1200).clamp(64, 3000);
    let batch_size = req.batch_size.unwrap_or(32).clamp(1, 64);
    let pan_store = req.pan_store.clone();
    let caller_auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    let pan = Arc::clone(&app.pan);
    let save_path = app.rerank_bridge_path.clone();
    let res = tokio::task::spawn_blocking(
        move || -> anyhow::Result<crate::compass::Krea2CompassBridge> {
            let bridge = ps.calibrate_krea2_bridge_via_pan(
                &pan,
                &axis,
                &encode_url,
                caller_auth.as_deref(),
                &taps,
                &pool,
                &text_source,
                max_anchors,
                batch_size,
                pan_store.as_deref(),
            )?;
            bridge.save_to_path(&save_path)?;
            Ok(bridge)
        },
    )
    .await;

    match res {
        Ok(Ok(bridge)) => {
            let status = bridge.status();
            if let Ok(mut guard) = app.rerank_bridge.write() {
                *guard = Some(Arc::new(bridge));
            }
            Json(status).into_response()
        }
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/rerank/steer",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        Krea2SteerParams
    ),
    description = "Lift this judge's 512-byte M_core preference capsule into ready-to-apply Cross-Encoder Reranker <Query>-span steering vectors using the cached universal rerank bridge.",
    responses((status = 200, body = crate::compass::Krea2SteerPayload), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody), (status = 503, body = ErrorBody))
)]
async fn get_rerank_steer(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<Krea2SteerParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let Some(bridge) = app.rerank_bridge.read().ok().and_then(|g| g.clone()) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Rerank compass bridge is not calibrated yet; POST /punctum/{org}/{store}/rerank/bridge/calibrate first",
        );
    };
    let axes_spec = q
        .axes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("punctum")
        .to_string();
    let taps_filter: Option<Vec<usize>> = q.taps.as_deref().map(|s| {
        s.split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect()
    });
    let eta = q.eta;
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || {
        ps.steer_krea2_with_bridge(&pan, &bridge, &axes_spec, eta, taps_filter.as_deref())
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

fn parse_set_spec(spec: &str) -> Result<(String, String, String), String> {
    let parts: Vec<&str> = spec.trim().split('/').collect();
    if parts.len() != 3 || parts.iter().any(|p| p.trim().is_empty()) {
        return Err(format!(
            "expected ImageSet spec '{{org}}/{{store}}/{{setId}}', got '{spec}'"
        ));
    }
    Ok((
        parts[0].trim().to_string(),
        parts[1].trim().to_string(),
        parts[2].trim().to_string(),
    ))
}

#[utoipa::path(
    post,
    path = "/punctum/krea2/steer-from-set",
    tag = "attribution",
    request_body = Krea2SteerFromSetRequest,
    description = "Construct an ad-hoc concept axis on the fly from any Pan image IDs or ImageSets (S+ vs S- or corpus mean) and emit a ready-to-render Krea2 steering payload via the universal bridge.",
    responses((status = 200, body = crate::compass::Krea2SteerPayload), (status = 400, body = ErrorBody), (status = 503, body = ErrorBody))
)]
async fn post_krea2_steer_from_set(
    State(app): State<Shared>,
    Json(req): Json<Krea2SteerFromSetRequest>,
) -> Response {
    let Some(bridge) = app.krea2_bridge.read().ok().and_then(|g| g.clone()) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Krea2 compass bridge is not calibrated yet; POST /punctum/{org}/{store}/krea2/bridge/calibrate first",
        );
    };
    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<crate::compass::Krea2SteerPayload> {
        let normalize_iri = |raw: &str| -> Option<String> {
            let trimmed = raw.trim().trim_start_matches('<').trim_end_matches('>');
            if let Some((org, st, id)) = crate::vectors::parse_pan_image_iri(trimmed) {
                return Some(crate::vectors::canonical_image_iri(&org, &st, &id));
            }
            let parts: Vec<&str> = trimmed.split('/').collect();
            if parts.len() == 3 && !parts.iter().any(|p| p.is_empty()) {
                return Some(crate::vectors::canonical_image_iri(parts[0], parts[1], parts[2]));
            }
            None
        };

        let mut pos_iris: Vec<String> = req
            .positive_image_ids
            .iter()
            .filter_map(|s| normalize_iri(s))
            .collect();
        if let Some(ref set_spec) = req.positive_set {
            let (org, store, set_id) =
                parse_set_spec(set_spec).map_err(|e| anyhow::anyhow!("{e}"))?;
            let from_set = pan.fetch_imageset_iris(&org, &store, &set_id, 1000)?;
            pos_iris.extend(from_set);
        }
        pos_iris.sort();
        pos_iris.dedup();
        if pos_iris.is_empty() {
            anyhow::bail!("supply positiveImageIds or positiveSet with at least one Pan image");
        }

        let mut neg_iris: Vec<String> = req
            .negative_image_ids
            .iter()
            .filter_map(|s| normalize_iri(s))
            .collect();
        if let Some(ref set_spec) = req.negative_set {
            let (org, store, set_id) =
                parse_set_spec(set_spec).map_err(|e| anyhow::anyhow!("{e}"))?;
            let from_set = pan.fetch_imageset_iris(&org, &store, &set_id, 1000)?;
            neg_iris.extend(from_set);
        }
        neg_iris.sort();
        neg_iris.dedup();

        let spoke_names: Vec<String> = bridge.spokes.iter().map(|s| s.index.clone()).collect();
        let mut all_iris = pos_iris.clone();
        all_iris.extend(neg_iris.iter().cloned());
        all_iris.sort();
        all_iris.dedup();
        let vectors_by_index = pan.fetch_multi_index_vectors(&spoke_names, &all_iris);

        let (dir_unit, n_pos, n_neg) = bridge
            .direction_from_image_vectors(&vectors_by_index, &pos_iris, &neg_iris)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let eta = req.eta.unwrap_or(crate::compass::DEFAULT_STEER_ETA);
        let label = req
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(req.positive_set.as_deref())
            .unwrap_or("adhoc-set")
            .to_string();
        let axes_spec = format!("{label}:{eta:.2}");

        bridge
            .build_steer_payload(
                "adhoc-set",
                vec![crate::compass::SteerAxisContribution {
                    axis: label,
                    weight: eta,
                    trials: n_pos,
                }],
                &axes_spec,
                &dir_unit,
                eta,
                req.taps.as_deref(),
                Some(n_pos),
                if n_neg > 0 { Some(n_neg) } else { None },
            )
            .map_err(|e| anyhow::anyhow!("{e}"))
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/krea2/calibrate-live",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
    ),
    request_body = Krea2CalibrateLiveRequest,
    description = "End-to-end live Krea2 spoke calibration: fetches anchor texts from Pan internally, batches encoding through a Krea2 /sdapi/v1/punctum-encode endpoint, and returns multi-tap validation + steering vectors.",
    responses((status = 200, body = crate::store::Krea2LiveCalibrationReport), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_krea2_calibrate_live(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    headers: axum::http::HeaderMap,
    Json(req): Json<Krea2CalibrateLiveRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let encode_url = req
        .encode_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:7407/forge-neo/sdapi/v1/punctum-encode".to_string());
    let taps = req
        .taps
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![7, 8, 9, 10]);
    let pool = req.pool.unwrap_or_else(|| "mean".to_string());
    let text_source = req
        .text_source
        .unwrap_or_else(|| "prompt_or_caption".to_string());
    let max_anchors = req.max_anchors.unwrap_or(1500).clamp(64, 3000);
    let batch_size = req.batch_size.unwrap_or(32).clamp(1, 64);
    let rank = req.rank.unwrap_or(8).clamp(1, 12);
    let caller_auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    let pan = Arc::clone(&app.pan);
    let res = tokio::task::spawn_blocking(move || {
        ps.calibrate_krea2_live_via_pan(
            &pan,
            &axis,
            &encode_url,
            caller_auth.as_deref(),
            &taps,
            &pool,
            &text_source,
            max_anchors,
            batch_size,
            rank,
        )
    })
    .await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/attribution",
    tag = "attribution",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
        AttributionParams
    ),
    description = "Decompose one image's score (or a winner-vs-loser duel delta) into additive log-odds across scene, composition, light-color, pose-framing, identity, and expression.",
    responses((status = 200, body = crate::probe::ImageAttribution), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn get_attribution(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Query(q): Query<AttributionParams>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, q.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let pan = Arc::clone(&app.pan);
    let pairs = vec![(q.image, q.compare)];
    let hint = q.pan_store;
    let res = tokio::task::spawn_blocking(move || {
        ps.attribute_items_via_pan(&pan, &axis, hint.as_deref(), &pairs)
    })
    .await;
    match res {
        Ok(Ok(mut items)) if !items.is_empty() => Json(items.remove(0)).into_response(),
        Ok(Ok(_)) => error(StatusCode::BAD_REQUEST, "empty attribution result"),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/attribution",
    tag = "attribution",
    request_body = AttributionBatchRequest,
    description = "Batch per-channel attribution for multiple images or winner-vs-loser pairs in one Pan vector fetch.",
    responses((status = 200, body = AttributionBatchResponse), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody))
)]
async fn post_attribution(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Json(req): Json<AttributionBatchRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    if req.items.is_empty() {
        return error(StatusCode::BAD_REQUEST, "items must not be empty");
    }
    let pan = Arc::clone(&app.pan);
    let pairs: Vec<(String, Option<String>)> = req
        .items
        .into_iter()
        .map(|it| (it.image_id, it.compare_image_id))
        .collect();
    let hint = req.pan_store;
    let axis_ret = axis.clone();
    let res = tokio::task::spawn_blocking(move || {
        ps.attribute_items_via_pan(&pan, &axis, hint.as_deref(), &pairs)
    })
    .await;
    match res {
        Ok(Ok(items)) => Json(AttributionBatchResponse {
            axis: axis_ret,
            items,
        })
        .into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ScoreTextRequest {
    /// Draft prompt and/or caption text to embed via `pand` and score against nearest archive neighbors.
    #[serde(default)]
    pub text: Option<String>,
    /// Optional pre-computed primary-index vector (alternative to `text` for offline callers).
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
    /// Preference axis (`punctum`, `arousal`, `aesthetic`, `narrative`, `emotional-intensity`, `technical`, `weirdness`). Defaults to `punctum`.
    #[serde(default)]
    pub axis: Option<String>,
    /// Optional Pan store scope (`org/store`, e.g. `acme/maker`). Omit to search across Pan's default/all store scope.
    #[serde(default)]
    pub pan_store: Option<String>,
    /// Number of nearest visual neighbors (`1..=64`, default `16`) used to estimate archive percentile.
    #[serde(default = "default_score_text_k")]
    pub k: usize,
}

fn default_score_text_k() -> usize {
    16
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/score-text",
    tag = "advise",
    params(
        ("org" = String, Path, description = "judge org"),
        ("store" = String, Path, description = "judge store"),
    ),
    request_body = ScoreTextRequest,
    description = "Estimate where a draft text seed (prompt + caption) lands on an axis's `storePercentile` and `globalScore` scale before rendering, using similarity-weighted nearest visual neighbors in `pand` to bridge the text-to-image modality gap.",
    responses(
        (status = 200, body = crate::store::TextScoreEstimate),
        (status = 400, body = ErrorBody),
        (status = 404, body = ErrorBody),
        (status = 502, body = ErrorBody)
    )
)]
async fn post_score_text(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Json(req): Json<ScoreTextRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = match validate_axis(&ps, req.axis.as_deref()) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let has_text = req.text.as_ref().is_some_and(|t| !t.trim().is_empty());
    let has_vec = req.vector.as_ref().is_some_and(|v| !v.is_empty());
    if has_text == has_vec {
        return error(
            StatusCode::BAD_REQUEST,
            "provide exactly one of non-empty 'text' or 'vector'",
        );
    }
    let pan = Arc::clone(&app.pan);
    let text = req.text;
    let vector = req.vector;
    let pan_store = req.pan_store;
    let k = req.k;
    let res = tokio::task::spawn_blocking(move || {
        ps.score_text_via_pan(
            &pan,
            &axis,
            pan_store.as_deref(),
            text.as_deref(),
            vector.as_deref(),
            k,
        )
    })
    .await;
    match res {
        Ok(Ok(est)) => Json(est).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_GATEWAY, format!("text neighbor lookup failed: {e}")),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AdviseRequest {
    pub author_store: String,
    pub prompt: String,
    #[serde(default)]
    pub axis_id: Option<String>,
    #[serde(default)]
    pub target_region_id: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ContrastiveHints {
    pub associated_with_lower_scores: Vec<String>,
    pub associated_with_higher_neighbors: Vec<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AdviseResponse {
    /// Strictly non-blocking: one of `uncharted`, `known_peak`, `gray_zone`, `known_valley`.
    pub advisory_status: String,
    pub non_blocking: bool,
    pub predicted_global_score: Option<f64>,
    pub predicted_store_percentile: Option<f64>,
    pub novelty: f64,
    pub why: String,
    pub contrastive_hints: ContrastiveHints,
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/advise",
    tag = "advise",
    request_body = AdviseRequest,
    responses((status = 200, body = AdviseResponse), (status = 404, body = ErrorBody))
)]
async fn advise(
    State(app): State<Shared>,
    Path(id): Path<(String, String)>,
    Json(req): Json<AdviseRequest>,
) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let axis = req
        .axis_id
        .as_deref()
        .map(crate::store::canonical_axis_slug)
        .unwrap_or_else(|| "punctum".to_string());
    let judged = ps.scores.read().map(|m| m.len()).unwrap_or(0);
    if judged >= 10 && !req.prompt.trim().is_empty() {
        let pan = Arc::clone(&app.pan);
        let ps_bg = Arc::clone(&ps);
        let prompt = req.prompt.clone();
        let author_store = (!req.author_store.trim().is_empty()).then(|| req.author_store.clone());
        let axis_bg = axis.clone();
        if let Ok(Ok(est)) = tokio::task::spawn_blocking(move || {
            ps_bg.score_text_via_pan(&pan, &axis_bg, author_store.as_deref(), Some(&prompt), None, 16)
        })
        .await
        {
            if let Some(pct) = est.predicted_store_percentile {
                let status = if est.novelty > 0.45 {
                    "uncharted"
                } else if pct >= 0.75 {
                    "known_peak"
                } else if pct <= 0.25 {
                    "known_valley"
                } else {
                    "gray_zone"
                };
                let higher: Vec<String> = est
                    .neighbors
                    .iter()
                    .filter(|n| n.store_percentile >= 0.75)
                    .take(3)
                    .map(|n| n.image_id.clone())
                    .collect();
                let lower: Vec<String> = est
                    .neighbors
                    .iter()
                    .filter(|n| n.store_percentile <= 0.25)
                    .take(3)
                    .map(|n| n.image_id.clone())
                    .collect();
                return Json(AdviseResponse {
                    advisory_status: status.into(),
                    non_blocking: true,
                    predicted_global_score: est.predicted_global_score,
                    predicted_store_percentile: Some(pct),
                    novelty: est.novelty,
                    why: format!(
                        "Estimated from {} visual neighbors on axis '{}' (novelty {:.2}); advisory is non-blocking.",
                        est.matched_neighbors, axis, est.novelty
                    ),
                    contrastive_hints: ContrastiveHints {
                        associated_with_lower_scores: lower,
                        associated_with_higher_neighbors: higher,
                    },
                })
                .into_response();
            }
        }
    }
    // Creativity protection fallback: when few images have been judged, embedder is
    // unavailable, or prompt sits in uncharted territory, return `uncharted` with zero rewrite pressure.
    Json(AdviseResponse {
        advisory_status: "uncharted".into(),
        non_blocking: true,
        predicted_global_score: None,
        predicted_store_percentile: None,
        novelty: 1.0,
        why: format!(
            "Advisory is non-blocking ({} scored images in {} so far for {}); render freely.",
            judged,
            ps.store_slug(),
            req.author_store
        ),
        contrastive_hints: ContrastiveHints {
            associated_with_lower_scores: vec![],
            associated_with_higher_neighbors: vec![],
        },
    })
    .into_response()
}

#[utoipa::path(
    get,
    path = "/punctum/{org}/{store}/sparql",
    tag = "query",
    params(
        ("org" = String, Path, description = "the store's org"),
        ("store" = String, Path, description = "the store's username"),
        ("query" = String, Query, description = "read-only SPARQL query")
    ),
    responses((status = 200, content_type = "application/sparql-results+json"), (status = 400, body = ErrorBody))
)]
async fn sparql_get(
    State(app): State<Shared>,
    axum::Extension(seen): axum::Extension<Seen>,
    Path(id): Path<(String, String)>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    match q.get("query") {
        Some(text) => sparql(app, seen, id, text.clone()).await,
        None => error(StatusCode::BAD_REQUEST, "missing ?query="),
    }
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/sparql",
    tag = "query",
    description = "Read-only SPARQL 1.2 endpoint over a judge's Punctum Oxigraph store, with virtual `SERVICE punctum:score` joining live in-memory preference scores (`punctum:globalScore`, `punctum:storePercentile`, `punctum:uncertainty`, optional `punctum:axis`). Prefixes `punctum:`, `subtexture:`, `pan:`, `rdf:`, `rdfs:`, `xsd:` are pre-bound.\n\n**Example 1 — Score for one image IRI (returns empty bindings if unscored or rejected; wrap in OPTIONAL for a fallback):**\n```sparql\nSELECT ?g ?p ?u WHERE {\n  SERVICE punctum:score {\n    <https://subtexture.org/acme/maker/pan/Image/EXAMPLE> punctum:globalScore ?g ;\n      punctum:storePercentile ?p ;\n      punctum:uncertainty ?u .\n  }\n}\n```\n\n**Example 2 — Top 20 highest-scoring images:**\n```sparql\nSELECT ?img ?g ?p ?u WHERE {\n  SERVICE punctum:score {\n    ?img punctum:globalScore ?g ; punctum:storePercentile ?p ; punctum:uncertainty ?u .\n  }\n} ORDER BY DESC(?g) LIMIT 20\n```\n\n**Example 3 — Count recorded trials:**\n```sparql\nSELECT (COUNT(?t) AS ?trials) WHERE { ?t a punctum:Trial }\n```",
    params(
        ("org" = String, Path, description = "the store's org"),
        ("store" = String, Path, description = "the store's username")
    ),
    request_body(content = String, content_type = "application/sparql-query"),
    responses((status = 200, content_type = "application/sparql-results+json"), (status = 400, body = ErrorBody))
)]
async fn sparql_post(
    State(app): State<Shared>,
    axum::Extension(seen): axum::Extension<Seen>,
    Path(id): Path<(String, String)>,
    headers: axum::http::HeaderMap,
    body: String,
) -> Response {
    let form = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/x-www-form-urlencoded"));
    let text = if form {
        match serde_urlencoded::from_str::<HashMap<String, String>>(&body)
            .ok()
            .and_then(|mut m| m.remove("query"))
        {
            Some(q) => q,
            None => return error(StatusCode::BAD_REQUEST, "missing query="),
        }
    } else {
        body
    };
    sparql(app, seen, id, text).await
}

const PROLOGUE: &str = "PREFIX punctum: <https://subtexture.org/ontology/punctum/>\n\
PREFIX subtexture: <https://subtexture.org/ontology/subtexture/>\n\
PREFIX pan: <https://subtexture.org/ontology/pan/>\n\
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n\
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n\
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n";

async fn sparql(app: Shared, seen: Seen, id: (String, String), text: String) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let mode = app.current_auth_mode();
    let owner = app.machine_owner();
    let all_graphs = ps.graphs();
    let allowed = match tessera::permitted_graphs(
        mode,
        seen.0.as_ref(),
        &ps.store_identity(),
        &all_graphs,
        READ_SCOPE,
        owner.as_ref(),
    ) {
        Ok(list) => list,
        Err(denial) => return denial_response(denial),
    };
    let mut allowed_nodes: Vec<NamedNode> = Vec::with_capacity(allowed.len());
    for g in &allowed {
        if let Ok(nn) = NamedNode::new(&g.graph) {
            allowed_nodes.push(nn);
        }
    }
    let full_store_access = !mode.is_enforced()
        || seen.0.as_ref().is_some_and(|c| {
            owner.as_ref().is_some_and(|mo| mo.matches(c)) || ps.store_identity().matches_caller(c)
        });
    let result = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, &'static str), String> {
        let parser = spargebra::SparqlParser::new()
            .with_base_iri(&ps.base)
            .map_err(|e| e.to_string())?;
        let mut query = parser
            .parse_query(&format!("{PROLOGUE}{text}"))
            .map_err(|e| format!("SPARQL error: {e}"))?;
        calamus::rewrite(
            &mut query,
            &app.index,
            &calamus::Options {
                ontology_graph_prefixes: vec![PUNCTUM_NS.to_string()],
                ontology_graphs: vec![],
            },
        )
        .map_err(|e| format!("SPARQL error: refused, cannot prepare this query: {e}"))?;
        let evaluator = ps.sparql_evaluator().map_err(|e| e.to_string())?;
        let mut prepared = evaluator.for_query(query);
        let mut default_graphs = vec![GraphName::DefaultGraph];
        for nn in &allowed_nodes {
            default_graphs.push(GraphName::NamedNode(nn.clone()));
        }
        prepared.dataset_mut().set_default_graph(default_graphs);
        if !full_store_access {
            prepared.dataset_mut().set_available_named_graphs(
                allowed_nodes
                    .iter()
                    .cloned()
                    .map(NamedOrBlankNode::NamedNode)
                    .collect::<Vec<_>>(),
            );
        }
        let results = prepared
            .on_store(&ps.store)
            .execute()
            .map_err(|e| format!("SPARQL error: {e}"))?;
        let mut out = Vec::new();
        match results {
            QueryResults::Solutions(solutions) => {
                let mut w = QueryResultsSerializer::from_format(QueryResultsFormat::Json)
                    .serialize_solutions_to_writer(&mut out, solutions.variables().to_vec())
                    .map_err(|e| e.to_string())?;
                for s in solutions {
                    w.serialize(&s.map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                }
                w.finish().map_err(|e| e.to_string())?;
                Ok((out, "application/sparql-results+json"))
            }
            QueryResults::Boolean(b) => {
                QueryResultsSerializer::from_format(QueryResultsFormat::Json)
                    .serialize_boolean_to_writer(&mut out, b)
                    .map_err(|e| e.to_string())?;
                Ok((out, "application/sparql-results+json"))
            }
            QueryResults::Graph(triples) => {
                let mut s = String::new();
                for t in triples {
                    s.push_str(&format!("{} .\n", t.map_err(|e| e.to_string())?));
                }
                Ok((s.into_bytes(), "application/n-triples"))
            }
        }
    })
    .await;
    match result {
        Ok(Ok((bytes, kind))) => ([(header::CONTENT_TYPE, kind)], bytes).into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}
