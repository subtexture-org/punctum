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
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, FixedOffset};
use oxigraph::model::GraphName;
use oxigraph::sparql::results::{QueryResultsFormat, QueryResultsSerializer};
use oxigraph::sparql::QueryResults;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

pub struct App {
    pub stores: Vec<Arc<PunctumStore>>,
    pub pan: Arc<PanClient>,
    pub index: calamus::Index,
    pub keyring: tessera::Keyring,
    pub started: DateTime<FixedOffset>,
    pub pan_url: String,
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

fn find_store(app: &App, (org, name): &(String, String)) -> Result<Arc<PunctumStore>, Response> {
    app.stores
        .iter()
        .find(|s| s.org == *org && s.name == *name)
        .cloned()
        .ok_or_else(|| {
            let known: Vec<String> = app.stores.iter().map(|s| s.store_slug()).collect();
            error(
                StatusCode::NOT_FOUND,
                format!("no store {org}/{name}; stores here: {}", known.join(", ")),
            )
        })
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
    paths(health, whoami, list_stores, get_axes, get_status, post_rescore, get_queue, post_trial, post_reject, get_wins, get_attribution, post_attribution, advise, sparql_get, sparql_post),
    components(schemas(
        ErrorBody,
        AxesResponse,
        crate::store::AxisSummary,
        StatusResponse,
        crate::store::AxisStatus,
        crate::store::WinsResponse,
        crate::store::WinRow,
        crate::store::DefeatedCandidate,
        crate::probe::ImageAttribution,
        crate::probe::ChannelBreakdown,
        AttributionBatchRequest,
        AttributionPairInput,
        AttributionBatchResponse,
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
    Router::new()
        .route("/punctum/health", get(health))
        .route("/punctum/whoami", get(whoami))
        .route("/punctum/stores", get(list_stores))
        .route("/punctum/{org}/{store}/axes", get(get_axes))
        .route("/punctum/{org}/{store}/status", get(get_status))
        .route("/punctum/{org}/{store}/rescore", post(post_rescore))
        .route("/punctum/{org}/{store}/queue", get(get_queue))
        .route("/punctum/{org}/{store}/trials", post(post_trial))
        .route("/punctum/{org}/{store}/wins", get(get_wins))
        .route("/punctum/{org}/{store}/attribution", get(get_attribution).post(post_attribution))
        .route("/punctum/{org}/{store}/reject", post(post_reject))
        .route("/punctum/{org}/{store}/advise", post(advise))
        .route("/punctum/{org}/{store}/sparql", get(sparql_get).post(sparql_post))
        .merge(
            utoipa_swagger_ui::SwaggerUi::new("/punctum/swagger-ui")
                .url("/punctum/api-docs/openapi.json", ApiDoc::openapi()),
        )
        .layer(axum::middleware::from_fn_with_state(app.clone(), identify))
        .with_state(app)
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
        .stores
        .iter()
        .map(|s| {
            let scored = s.scores.read().map(|m| m.len()).unwrap_or(0);
            serde_json::json!({
                "org": s.org,
                "store": s.name,
                "trials": s.trial_count(),
                "scoredImages": scored,
            })
        })
        .collect();
    Json(serde_json::json!({
        "service": "punctumd",
        "version": env!("CARGO_PKG_VERSION"),
        "started": app.started.to_rfc3339(),
        "panUrl": app.pan_url,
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
    /// Axis slug or IRI (`punctum`, `aesthetic`, `technical`, `narrative`, `emotional-intensity`, `arousal`). Defaults to `punctum`.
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
async fn list_stores(State(app): State<Shared>) -> Response {
    let out: Vec<_> = app
        .stores
        .iter()
        .map(|s| {
            serde_json::json!({
                "org": s.org,
                "store": s.name,
                "base": s.base,
                "folder": s.root,
                "as_of": {
                    "loaded": app.started.to_rfc3339(),
                    "trials": s.trial_count(),
                }
            })
        })
        .collect();
    Json(out).into_response()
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
    let is_afk = body.decision_milliseconds.is_some_and(|ms| ms > 30_000);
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
    /// Canonical Pan image IRI (`https://repolex.ai/.../pan/Image/{id}`) or media id.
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
    let pan_url = app.pan_url.clone();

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

        // 1. Write `pan:isRejected true` to `pand` (single source of truth).
        let pan_endpoint = format!("{}/pan/media/{media_id}/set", pan_url.trim_end_matches('/'));
        let mut call = reqwest::blocking::Client::new()
            .post(&pan_endpoint)
            .json(&serde_json::json!({ "isRejected": true }))
            .timeout(std::time::Duration::from_secs(10));
        if let Some(auth) = auth_header {
            call = call.header(header::AUTHORIZATION, auth);
        }
        let pan_resp = call.send().map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                format!("could not reach pand at {pan_endpoint}: {e}"),
            )
        })?;
        if !pan_resp.status().is_success() {
            let status = pan_resp.status();
            let body = pan_resp.text().unwrap_or_default();
            return Err((
                StatusCode::BAD_GATEWAY,
                format!("pand rejected set isRejected ({status}): {body}"),
            ));
        }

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
    /// Axis slug (`punctum`, `arousal`, `aesthetic`, `narrative`, `emotional-intensity`, `technical`). Defaults to `punctum`.
    #[serde(default)]
    pub axis: Option<String>,
    /// Optional Pan store filter (`org/store`, e.g. `7r1pl3f0rc3/s3lk13`).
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
    /// Axis slug (`punctum`, `arousal`, `aesthetic`, `narrative`, `emotional-intensity`, `technical`). Defaults to `punctum`.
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
    let judged = ps.scores.read().map(|m| m.len()).unwrap_or(0);
    // Creativity protection rule: when few images have been judged or prompt sits in
    // uncharted territory, return `uncharted` with zero rewrite pressure.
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
    Path(id): Path<(String, String)>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    match q.get("query") {
        Some(text) => sparql(app, id, text.clone()).await,
        None => error(StatusCode::BAD_REQUEST, "missing ?query="),
    }
}

#[utoipa::path(
    post,
    path = "/punctum/{org}/{store}/sparql",
    tag = "query",
    description = "Read-only SPARQL 1.2 endpoint over a judge's Punctum Oxigraph store, with virtual `SERVICE punctum:score` joining live in-memory taste scores (`punctum:globalScore`, `punctum:storePercentile`, `punctum:uncertainty`). Prefixes `punctum:`, `subtexture:`, `pan:`, `rdf:`, `rdfs:`, `xsd:` are pre-bound.\n\n**Example 1 — Score for one image IRI (returns empty bindings if unscored or rejected; wrap in OPTIONAL for a fallback):**\n```sparql\nSELECT ?g ?p ?u WHERE {\n  SERVICE punctum:score {\n    <https://repolex.ai/7r1pl3f0rc3/s3lk13/pan/Image/EXAMPLE> punctum:globalScore ?g ;\n      punctum:storePercentile ?p ;\n      punctum:uncertainty ?u .\n  }\n}\n```\n\n**Example 2 — Top 20 highest-scoring images:**\n```sparql\nSELECT ?img ?g ?p ?u WHERE {\n  SERVICE punctum:score {\n    ?img punctum:globalScore ?g ; punctum:storePercentile ?p ; punctum:uncertainty ?u .\n  }\n} ORDER BY DESC(?g) LIMIT 20\n```\n\n**Example 3 — Count recorded trials:**\n```sparql\nSELECT (COUNT(?t) AS ?trials) WHERE { ?t a punctum:Trial }\n```",
    params(
        ("org" = String, Path, description = "the store's org"),
        ("store" = String, Path, description = "the store's username")
    ),
    request_body(content = String, content_type = "application/sparql-query"),
    responses((status = 200, content_type = "application/sparql-results+json"), (status = 400, body = ErrorBody))
)]
async fn sparql_post(
    State(app): State<Shared>,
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
    sparql(app, id, text).await
}

const PROLOGUE: &str = "PREFIX punctum: <https://repolex.ai/ontology/punctum/>\n\
PREFIX subtexture: <https://repolex.ai/ontology/subtexture/>\n\
PREFIX pan: <https://repolex.ai/ontology/pan/>\n\
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n\
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n\
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n";

async fn sparql(app: Shared, id: (String, String), text: String) -> Response {
    let ps = match find_store(&app, &id) {
        Ok(s) => s,
        Err(r) => return r,
    };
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
        prepared.dataset_mut().set_default_graph(vec![
            GraphName::DefaultGraph,
            GraphName::NamedNode(ps.trials_graph.clone()),
            GraphName::NamedNode(ps.landscape_graph.clone()),
        ]);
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
