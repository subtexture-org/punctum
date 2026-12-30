//! Thin HTTP client for `pand`'s multi-index vector & scoring routes.
//!
//! `punctumd` holds ZERO local vector matrix in memory. All embeddings live once
//! in `pand` and are accessed on demand via:
//!   - `GET  /pan/stores` — store inventory, available indexes, dims, counts (~13 ms)
//!   - `POST /pan/{org}/{store}/vectors` — batch vector fetch by IDs & index (~2 ms)
//!   - `POST /pan/{org}/{store}/score` — in-place multi-index additive linear scoring
//!     with live `pan:isRejected` exclusion and top / gray_zone / random slicing

use crate::config::{
    EmbeddingSpec, DEFAULT_IRIS_PORT, DEFAULT_PRIMARY_INDEX, DEFAULT_QWEN2B_INDEX,
    DEFAULT_QWEN8B_INDEX,
};
use crate::service_token::ServiceToken;
use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

pub const DEFAULT_INDEX_NAME: &str = DEFAULT_PRIMARY_INDEX;
pub const DEFAULT_DIM: usize = 4096;

#[derive(Clone, Debug)]
pub struct PanStoreDir {
    pub org: String,
    pub store: String,
    pub root: PathBuf,
}

impl PanStoreDir {
    pub fn slug(&self) -> String {
        format!("{}/{}", self.org, self.store)
    }
}

#[derive(Clone, Debug)]
pub struct PanIndexMeta {
    pub dim: usize,
    pub count: usize,
}

#[derive(Clone, Debug)]
pub struct PanStoreMeta {
    pub org: String,
    pub store: String,
    pub slug: String,
    /// Primary configured index dimension (for quick summaries).
    pub dim: usize,
    /// Primary configured index count (for quick summaries).
    pub count: usize,
    /// Every populated index reported by `pand` for this store (`index_name -> {dim, count}`).
    pub indexes: HashMap<String, PanIndexMeta>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PanIndexHeads {
    pub index: String,
    pub heads: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub present_bias: Option<Vec<f32>>,
}

#[derive(Serialize)]
pub struct PanScoreSlices {
    pub top: usize,
    pub gray_zone: usize,
    pub random: usize,
}

#[derive(Serialize)]
pub struct PanScoreWhere {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set_id: Option<String>,
}

#[derive(Serialize)]
pub struct PanScoreRequest {
    pub indexes: Vec<PanIndexHeads>,
    pub bias: Vec<f32>,
    pub exclude_rejected: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub exclude_ids: Vec<String>,
    #[serde(rename = "where", skip_serializing_if = "Option::is_none")]
    pub where_clause: Option<PanScoreWhere>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slices: Option<PanScoreSlices>,
    pub include_all_scores: bool,
}

#[derive(Deserialize, Clone, Debug)]
pub struct PanScoreRow {
    pub id: String,
    pub mean: f64,
    pub std: f64,
    pub percentile: f64,
}

#[derive(Deserialize, Clone, Debug)]
pub struct PanScoreResponse {
    pub scored: usize,
    pub excluded: usize,
    pub missing_vectors: usize,
    pub milliseconds: u64,
    #[serde(default)]
    pub top: Vec<PanScoreRow>,
    #[serde(default)]
    pub gray_zone: Vec<PanScoreRow>,
    #[serde(default)]
    pub random: Vec<PanScoreRow>,
    #[serde(default)]
    pub all: Option<Vec<PanScoreRow>>,
}

#[derive(Deserialize)]
struct PanConfigYml {
    #[serde(default)]
    stores: Vec<String>,
}

#[derive(Deserialize)]
struct PanStoreApiRow {
    org: String,
    store: String,
    #[serde(default)]
    indexes: HashMap<String, PanIndexInfo>,
}

#[derive(Deserialize)]
struct PanIndexInfo {
    #[serde(default)]
    dim: usize,
    #[serde(default)]
    count: usize,
}

#[derive(Serialize)]
struct PanVectorsRequest<'a> {
    index: &'a str,
    ids: &'a [String],
    format: &'a str,
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

#[derive(Deserialize)]
struct SharedStoresToml {
    #[serde(default)]
    stores: Vec<String>,
}

#[derive(Serialize)]
struct PanSearchRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<&'a [f32]>,
    k: usize,
}

#[derive(Deserialize)]
struct PanSearchResponse {
    #[serde(default)]
    hits: Vec<PanSearchHit>,
}

#[derive(Deserialize)]
struct PanSearchHit {
    id: String,
    score: f64,
}

#[derive(Deserialize)]
struct IrisEmbedResponse {
    #[serde(default)]
    vector: Vec<f32>,
    #[serde(default)]
    dim: usize,
}

/// Discover soul/store folders from Subtexture `stores.toml` (when present) and
/// `~/.config/pan/config.yml` so operator/judge stores without active Git repos
/// are mounted alongside Syrinx stores.
pub fn discover_pan_stores_from_config() -> Vec<PanStoreDir> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let mut raw_entries: Vec<String> = Vec::new();
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        let stores_toml = paths.stores_registry_file();
        if let Ok(text) = fs::read_to_string(&stores_toml) {
            if let Ok(parsed) = toml::from_str::<SharedStoresToml>(&text) {
                raw_entries.extend(parsed.stores);
            }
        }
        let pan_toml = paths.app_config_file("pan");
        if let Ok(text) = fs::read_to_string(&pan_toml) {
            if let Ok(parsed) = toml::from_str::<SharedStoresToml>(&text) {
                raw_entries.extend(parsed.stores);
            }
        }
    }
    let cfg_path = home.join(".config/pan/config.yml");
    if let Ok(raw) = fs::read_to_string(&cfg_path) {
        if let Ok(parsed) = serde_yaml::from_str::<PanConfigYml>(&raw) {
            raw_entries.extend(parsed.stores);
        }
    }
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for entry in raw_entries {
        let path = expand_tilde(&entry);
        if !path.exists() {
            continue;
        }
        if path.file_name().and_then(|s| s.to_str()) == Some(".pan") {
            continue;
        }
        let Some(store) = path.file_name().and_then(|s| s.to_str()).map(String::from) else {
            continue;
        };
        let Some(org) = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(String::from)
        else {
            continue;
        };
        if seen.insert((org.clone(), store.clone())) {
            out.push(PanStoreDir {
                org,
                store,
                root: path,
            });
        }
    }
    out
}

/// Parse `https://subtexture.org/{org}/{store}/pan/Image/{bare_id}` into `(org, store, bare_id)`.
pub fn parse_pan_image_iri(iri: &str) -> Option<(String, String, String)> {
    let trimmed = iri.trim().trim_start_matches('<').trim_end_matches('>');
    // An address under the earlier root, from a trial recorded before the
    // move, names the same image.
    let rest = trimmed
        .strip_prefix("https://subtexture.org/")
        .or_else(|| trimmed.strip_prefix("https://repolex.ai/"))?;
    let mut parts = rest.split('/');
    let org = parts.next()?.to_string();
    let store = parts.next()?.to_string();
    let _pan = parts.next()?;
    let _cls = parts.next()?;
    let id = parts.next()?.to_string();
    if org.is_empty() || store.is_empty() || id.is_empty() {
        return None;
    }
    Some((org, store, id))
}

pub fn canonical_image_iri(org: &str, store: &str, bare_id: &str) -> String {
    format!("https://subtexture.org/{org}/{store}/pan/Image/{bare_id}")
}

/// Parse `pand`'s binary `format=f16` stream:
/// repeated `[u8 id_len][bare_id UTF-8][dim little-endian f16s]`.
/// When `l2_normalize` is `false`, raw feature values are preserved for
/// per-dimension standardization in `TrainedProbe`.
pub fn parse_f16_stream(
    bytes: &[u8],
    dim: usize,
    l2_normalize: bool,
) -> anyhow::Result<Vec<(String, Vec<f32>)>> {
    if dim == 0 {
        anyhow::bail!("dim must be > 0");
    }
    let vec_bytes = dim * 2;
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let id_len = bytes[pos] as usize;
        pos += 1;
        if pos + id_len + vec_bytes > bytes.len() {
            anyhow::bail!("truncated f16 embedding record at byte offset {pos}");
        }
        let id = std::str::from_utf8(&bytes[pos..pos + id_len])?.to_string();
        pos += id_len;

        let mut vec_f32 = vec![0.0_f32; dim];
        for (i, chunk) in bytes[pos..pos + vec_bytes].chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let v = f16::from_bits(bits).to_f32();
            vec_f32[i] = if v.is_finite() { v } else { 0.0 };
        }
        pos += vec_bytes;
        if l2_normalize {
            l2_normalize_in_place(&mut vec_f32);
        }
        out.push((id, vec_f32));
    }
    Ok(out)
}

pub struct PanClient {
    pan_url: String,
    iris_url: String,
    embeddings: Vec<EmbeddingSpec>,
    consensus: crate::consensus::ConsensusConfig,
    client: Option<reqwest::blocking::Client>,
    service_token: Arc<ServiceToken>,
    stores_cache: RwLock<(Option<Instant>, Vec<PanStoreMeta>)>,
    /// Cached set of Pan image IRIs marked `pan:punctumSteered true` across stores.
    steered_cache: RwLock<(Option<Instant>, std::collections::HashSet<String>)>,
    /// Cached set of Pan image IRIs marked `pan:isRejected true` across stores.
    rejected_cache: RwLock<(Option<Instant>, std::collections::HashSet<String>)>,
    /// Last observed `(scored, excluded)` counts per `org/store` from unfiltered `POST /score`.
    store_stats: RwLock<HashMap<String, (usize, usize)>>,
}

fn build_blocking_http_client() -> reqwest::blocking::Client {
    let make = || {
        reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new())
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::spawn(make)
            .join()
            .unwrap_or_else(|_| panic!("failed to initialize blocking HTTP client"))
    } else {
        make()
    }
}

impl Drop for PanClient {
    fn drop(&mut self) {
        if let Some(client) = self.client.take() {
            if tokio::runtime::Handle::try_current().is_ok() {
                let _ = std::thread::spawn(move || drop(client)).join();
            }
        }
    }
}

impl PanClient {
    pub fn new(pan_url: impl Into<String>, embeddings: Vec<EmbeddingSpec>) -> Self {
        let embeddings = if embeddings.is_empty() {
            crate::config::default_embeddings()
        } else {
            embeddings
        };
        let client = build_blocking_http_client();
        Self {
            pan_url: pan_url.into().trim_end_matches('/').to_string(),
            iris_url: format!("http://127.0.0.1:{DEFAULT_IRIS_PORT}"),
            embeddings,
            consensus: crate::consensus::ConsensusConfig::default(),
            client: Some(client),
            service_token: Arc::new(ServiceToken::punctumd()),
            stores_cache: RwLock::new((None, Vec::new())),
            steered_cache: RwLock::new((None, std::collections::HashSet::new())),
            rejected_cache: RwLock::new((None, std::collections::HashSet::new())),
            store_stats: RwLock::new(HashMap::new()),
        }
    }

    fn http_client(&self) -> &reqwest::blocking::Client {
        self.client
            .as_ref()
            .expect("PanClient blocking HTTP client active before drop")
    }

    pub fn with_iris_url(mut self, iris_url: impl Into<String>) -> Self {
        self.iris_url = iris_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn with_service_token(mut self, service_token: Arc<ServiceToken>) -> Self {
        self.service_token = service_token;
        self
    }

    pub fn with_consensus(mut self, consensus: crate::consensus::ConsensusConfig) -> Self {
        self.consensus = consensus;
        self
    }

    pub fn consensus(&self) -> &crate::consensus::ConsensusConfig {
        &self.consensus
    }

    pub fn iris_url(&self) -> &str {
        &self.iris_url
    }

    pub fn service_token(&self) -> &Arc<ServiceToken> {
        &self.service_token
    }

    fn send_with_service_token(
        &self,
        build: impl Fn(&reqwest::blocking::Client) -> reqwest::blocking::RequestBuilder,
    ) -> Result<reqwest::blocking::Response, reqwest::Error> {
        let token = self.service_token.get();
        let client = self.http_client();
        let mut req = build(client);
        if let Some(ref tok) = token {
            req = req.bearer_auth(tok);
        }
        let resp = req.send()?;
        if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
            if let Some(fresh) = self.service_token.refresh_on_401(token.as_deref()) {
                return build(client).bearer_auth(&fresh).send();
            }
        }
        Ok(resp)
    }

    pub fn embeddings(&self) -> &[EmbeddingSpec] {
        &self.embeddings
    }

    pub fn primary_index(&self) -> &str {
        self.embeddings
            .first()
            .map(|e| e.index.as_str())
            .unwrap_or(DEFAULT_INDEX_NAME)
    }

    pub fn pan_url(&self) -> &str {
        &self.pan_url
    }

    pub fn l2_lambda_for(&self, index_name: &str) -> f32 {
        self.embeddings
            .iter()
            .find(|e| e.index == index_name)
            .and_then(|e| e.l2_lambda)
            .unwrap_or(0.08)
    }

    pub fn is_optional(&self, index_name: &str) -> bool {
        self.embeddings
            .iter()
            .find(|e| e.index == index_name)
            .map(|e| e.optional)
            .unwrap_or(false)
    }

    pub fn is_raw(&self, index_name: &str) -> bool {
        self.embeddings
            .iter()
            .find(|e| e.index == index_name)
            .map(|e| e.raw)
            .unwrap_or(false)
    }

    /// Select which configured embedding indexes are active for `st`, respecting
    /// each `EmbeddingSpec::min_coverage` threshold against the store's largest
    /// populated core image index.
    ///
    /// Once `qwen3-vl-embedding-8b` reaches its coverage floor on a store, the
    /// legacy `qwen3-vl-embedding-2b` index is omitted on that store so probes
    /// use `8B` cleanly without fetching redundant `2B` vectors; stores still
    /// backfilling `8B` seamlessly fall back to `2B` until `8B` catches up.
    pub fn active_indexes_for_store(&self, st: &PanStoreMeta) -> Vec<(String, usize)> {
        let base_count = self
            .embeddings
            .iter()
            .filter(|e| !e.raw)
            .filter_map(|e| st.indexes.get(&e.index).map(|i| i.count))
            .max()
            .unwrap_or(st.count);

        let qwen8b_ready = self
            .embeddings
            .iter()
            .find(|e| e.index == DEFAULT_QWEN8B_INDEX)
            .and_then(|spec| {
                let info = st.indexes.get(&spec.index)?;
                if info.count == 0 {
                    return None;
                }
                let cov = if base_count == 0 {
                    1.0
                } else {
                    info.count as f64 / base_count as f64
                };
                (cov >= spec.min_coverage).then_some(())
            })
            .is_some();

        let mut active = Vec::new();
        for spec in &self.embeddings {
            if qwen8b_ready && spec.index == DEFAULT_QWEN2B_INDEX {
                continue;
            }
            let Some(info) = st.indexes.get(&spec.index) else {
                continue;
            };
            if info.count == 0 {
                continue;
            }
            let coverage = if base_count == 0 {
                1.0
            } else {
                info.count as f64 / base_count as f64
            };
            if coverage >= spec.min_coverage {
                active.push((spec.index.clone(), info.dim));
            }
        }
        // Fallback: if nothing passed coverage, use any configured index with vectors.
        if active.is_empty() {
            for spec in &self.embeddings {
                if let Some(info) = st.indexes.get(&spec.index) {
                    if info.count > 0 {
                        active.push((spec.index.clone(), info.dim));
                        break;
                    }
                }
            }
        }
        active
    }

    pub fn last_store_stats(&self, slug: &str) -> Option<(usize, usize)> {
        self.store_stats.read().ok()?.get(slug).copied()
    }

    pub fn record_store_stats(&self, slug: &str, scored: usize, excluded: usize) {
        if let Ok(mut g) = self.store_stats.write() {
            g.insert(slug.to_string(), (scored, excluded));
        }
    }

    pub fn all_store_stats(&self) -> HashMap<String, (usize, usize)> {
        self.store_stats
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Fetch populated Pan stores from `GET /pan/stores`, throttled by `min_interval_secs`.
    pub fn refresh_stores(&self, min_interval_secs: u64) -> Vec<PanStoreMeta> {
        if min_interval_secs > 0 {
            if let Ok(guard) = self.stores_cache.read() {
                if let Some(ts) = guard.0 {
                    if ts.elapsed() < Duration::from_secs(min_interval_secs) && !guard.1.is_empty() {
                        return guard.1.clone();
                    }
                }
            }
        }

        let url = format!("{}/pan/stores", self.pan_url);
        let Ok(resp) = self
            .send_with_service_token(|c| c.get(&url).timeout(Duration::from_secs(10)))
        else {
            return self.cached_stores();
        };
        if !resp.status().is_success() {
            return self.cached_stores();
        }
        let Ok(rows) = resp.json::<Vec<PanStoreApiRow>>() else {
            return self.cached_stores();
        };

        let primary = self.primary_index();
        // `pand` lazily loads vector indexes on first access, so `GET /pan/stores`
        // may report `dim: 0` with `count > 0` for any index not yet touched since
        // `pand` restarted. Propagate known non-zero dims across stores (and fall
        // back to known standard index dims) so unloaded stores remain discoverable.
        let mut known_dims: HashMap<String, usize> = HashMap::from([
            ("qwen3-vl-embedding-8b".to_string(), 4096),
            ("qwen3-vl-embedding-2b".to_string(), 2048),
            ("dinov3-vith16plus-s512-clsmean".to_string(), 2560),
            ("siglip2-so400m-patch14-384".to_string(), 1152),
            ("topiq-nr".to_string(), 1),
            ("color-light-craft-v1".to_string(), 48),
            ("pose-depth-geo-v1".to_string(), 48),
            ("buffalo-l-primary-v1".to_string(), 512),
            ("face-affect-v1".to_string(), 1290),
        ]);
        for st in &rows {
            for (name, info) in &st.indexes {
                if info.dim > 0 {
                    known_dims.insert(name.clone(), info.dim);
                }
            }
        }

        let mut stores = Vec::new();
        for st in rows {
            let mut indexes = HashMap::new();
            for (name, info) in st.indexes {
                if info.count > 0 {
                    let resolved_dim = if info.dim > 0 {
                        info.dim
                    } else {
                        known_dims.get(&name).copied().unwrap_or(0)
                    };
                    indexes.insert(
                        name,
                        PanIndexMeta {
                            dim: resolved_dim,
                            count: info.count,
                        },
                    );
                }
            }
            // Keep store if it has at least one of our configured embeddings populated.
            let any_configured = self
                .embeddings
                .iter()
                .any(|e| indexes.contains_key(&e.index));
            if !any_configured {
                continue;
            }
            let max_core_count = self
                .embeddings
                .iter()
                .filter(|e| !e.raw)
                .filter_map(|e| indexes.get(&e.index).map(|i| i.count))
                .max();
            let primary_dim = indexes
                .get(primary)
                .or_else(|| {
                    self.embeddings
                        .iter()
                        .find_map(|e| indexes.get(&e.index))
                })
                .map(|i| if i.dim > 0 { i.dim } else { DEFAULT_DIM })
                .unwrap_or(DEFAULT_DIM);
            let count = max_core_count
                .or_else(|| indexes.values().map(|i| i.count).max())
                .unwrap_or(0);
            let dim = primary_dim;

            let slug = format!("{}/{}", st.org, st.store);
            stores.push(PanStoreMeta {
                org: st.org,
                store: st.store,
                slug,
                dim,
                count,
                indexes,
            });
        }
        stores.sort_by(|a, b| b.count.cmp(&a.count));

        if let Ok(mut guard) = self.stores_cache.write() {
            *guard = (Some(Instant::now()), stores.clone());
        }
        stores
    }

    pub fn cached_stores(&self) -> Vec<PanStoreMeta> {
        self.stores_cache
            .read()
            .map(|g| g.1.clone())
            .unwrap_or_default()
    }

    pub fn total_images(&self) -> usize {
        self.cached_stores().iter().map(|s| s.count).sum()
    }

    pub fn pan_store_count(&self) -> usize {
        self.cached_stores().len()
    }

    pub fn dim(&self) -> usize {
        self.cached_stores()
            .first()
            .map(|s| s.dim)
            .unwrap_or(DEFAULT_DIM)
    }

    pub fn is_ready(&self) -> bool {
        self.stores_cache
            .read()
            .map(|g| g.0.is_some())
            .unwrap_or(false)
    }

    /// Fetch L2-normalized `f32` vectors for a specific `index_name` and set of
    /// canonical Pan image IRIs via `POST /pan/{org}/{store}/vectors` (chunked <= 10k).
    pub fn fetch_vectors_for_index(
        &self,
        index_name: &str,
        iris: &[String],
    ) -> HashMap<String, Vec<f32>> {
        self.fetch_vectors_for_index_with_timeout(index_name, iris, Duration::from_secs(60))
    }

    pub fn fetch_vectors_for_index_with_timeout(
        &self,
        index_name: &str,
        iris: &[String],
        timeout: Duration,
    ) -> HashMap<String, Vec<f32>> {
        let mut by_store: HashMap<(String, String), Vec<String>> = HashMap::new();
        for iri in iris {
            if let Some((org, store, id)) = parse_pan_image_iri(iri) {
                by_store.entry((org, store)).or_default().push(id);
            }
        }

        let mut out = HashMap::with_capacity(iris.len());
        for ((org, store), mut ids) in by_store {
            ids.sort();
            ids.dedup();
            let url = format!("{}/pan/{org}/{store}/vectors", self.pan_url);
            for chunk in ids.chunks(10_000) {
                let req = PanVectorsRequest {
                    index: index_name,
                    ids: chunk,
                    format: "f16",
                };
                let Ok(resp) =
                    self.send_with_service_token(|c| c.post(&url).timeout(timeout).json(&req))
                else {
                    continue;
                };
                if !resp.status().is_success() {
                    continue;
                }
                let dim = resp
                    .headers()
                    .get("x-pan-dim")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or_else(|| self.dim());
                let Ok(bytes) = resp.bytes() else {
                    continue;
                };
                let Ok(records) = parse_f16_stream(&bytes, dim, !self.is_raw(index_name)) else {
                    continue;
                };
                for (bare_id, vec_f32) in records {
                    let full_iri = canonical_image_iri(&org, &store, &bare_id);
                    out.insert(full_iri, vec_f32);
                }
            }
        }
        out
    }

    /// Fetch vectors across multiple named indexes in one helper call.
    pub fn fetch_multi_index_vectors(
        &self,
        index_names: &[String],
        iris: &[String],
    ) -> HashMap<String, HashMap<String, Vec<f32>>> {
        let mut out = HashMap::with_capacity(index_names.len());
        for name in index_names {
            out.insert(name.clone(), self.fetch_vectors_for_index(name, iris));
        }
        out
    }

    /// Fetch image text descriptions (`pan:renderPrompt`, `pan:longCaption`, `pan:shortCaption`)
    /// from `pand` SPARQL using `punctumd`'s service token. Never exposes raw text to callers;
    /// used internally for conditioning-spoke calibration against `M_core`.
    pub fn fetch_image_texts(
        &self,
        iris: &[String],
        text_source: &str,
    ) -> HashMap<String, String> {
        let mut by_store: HashMap<(String, String), Vec<String>> = HashMap::new();
        for iri in iris {
            if let Some((org, store, id)) = parse_pan_image_iri(iri) {
                let canon = canonical_image_iri(&org, &store, &id);
                by_store.entry((org, store)).or_default().push(canon);
            }
        }

        let mut out: HashMap<String, String> = HashMap::new();
        for ((org, store), mut store_iris) in by_store {
            store_iris.sort();
            store_iris.dedup();
            let url = format!("{}/pan/{org}/{store}/sparql", self.pan_url);
            for chunk in store_iris.chunks(80) {
                let values: String = chunk
                    .iter()
                    .map(|iri| format!("<{iri}>"))
                    .collect::<Vec<_>>()
                    .join(" ");
                let query = format!(
                    "PREFIX pan: <https://subtexture.org/ontology/pan/>\n\
                     SELECT ?img ?rp ?lc ?sc WHERE {{\n\
                       VALUES ?img {{ {values} }}\n\
                       GRAPH ?g {{\n\
                         ?img a pan:Image .\n\
                         OPTIONAL {{ ?img pan:renderPrompt ?rp }}\n\
                         OPTIONAL {{ ?img pan:longCaption ?lc }}\n\
                         OPTIONAL {{ ?img pan:shortCaption ?sc }}\n\
                       }}\n\
                     }}"
                );
                let Ok(resp) = self.send_with_service_token(|c| {
                    c.post(&url)
                        .timeout(Duration::from_secs(30))
                        .header("Content-Type", "application/sparql-query")
                        .header("Accept", "application/sparql-results+json")
                        .body(query.clone())
                }) else {
                    continue;
                };
                if !resp.status().is_success() {
                    continue;
                }
                let Ok(val) = resp.json::<serde_json::Value>() else {
                    continue;
                };
                let Some(bindings) = val
                    .get("results")
                    .and_then(|r| r.get("bindings"))
                    .and_then(|b| b.as_array())
                else {
                    continue;
                };
                for row in bindings {
                    let Some(img) = row
                        .get("img")
                        .and_then(|v| v.get("value"))
                        .and_then(|v| v.as_str())
                    else {
                        continue;
                    };
                    let rp = row
                        .get("rp")
                        .and_then(|v| v.get("value"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let lc = row
                        .get("lc")
                        .and_then(|v| v.get("value"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let sc = row
                        .get("sc")
                        .and_then(|v| v.get("value"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty());

                    let chosen = match text_source {
                        "prompt_only" => rp,
                        "caption_only" => lc.or(sc),
                        _ => rp.or(lc).or(sc),
                    };
                    if let Some(txt) = chosen {
                        out.entry(img.to_string()).or_insert_with(|| txt.to_string());
                    }
                }
            }
        }
        out
    }

    /// Deterministically sample up to `max_anchors` non-rejected `(image_iri, text)` pairs
    /// directly from a Pan corpus store (`"{org}/{store}"`) so universal `M_core` Procrustes
    /// bridges can be calibrated directly on a multimodal corpus without prior duel trials.
    pub fn sample_store_anchor_texts(
        &self,
        pan_store: &str,
        text_source: &str,
        max_anchors: usize,
    ) -> anyhow::Result<Vec<(String, String)>> {
        let trimmed = pan_store.trim().trim_matches('/');
        let Some((org, store)) = trimmed.split_once('/') else {
            anyhow::bail!("expected Pan store slug '{{org}}/{{store}}', got '{pan_store}'");
        };
        let fetch_limit = (max_anchors.saturating_mul(4)).clamp(256, 8000);
        let url = format!("{}/pan/{org}/{store}/sparql", self.pan_url);
        let query = format!(
            "PREFIX pan: <https://subtexture.org/ontology/pan/>\n\
             SELECT ?img ?rp ?lc ?sc WHERE {{\n\
               GRAPH ?g {{\n\
                 ?img a pan:Image .\n\
                 FILTER NOT EXISTS {{ ?img pan:isRejected true }}\n\
                 OPTIONAL {{ ?img pan:renderPrompt ?rp }}\n\
                 OPTIONAL {{ ?img pan:longCaption ?lc }}\n\
                 OPTIONAL {{ ?img pan:shortCaption ?sc }}\n\
               }}\n\
             }} LIMIT {fetch_limit}"
        );
        let resp = self
            .send_with_service_token(|c| {
                c.post(&url)
                    .timeout(Duration::from_secs(45))
                    .header("Content-Type", "application/sparql-query")
                    .header("Accept", "application/sparql-results+json")
                    .body(query.clone())
            })
            .map_err(|e| anyhow::anyhow!("pand SPARQL request to {pan_store} failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().unwrap_or_default();
            anyhow::bail!("pand SPARQL on {pan_store} returned {status}: {txt}");
        }
        let val: serde_json::Value = resp.json()?;
        let bindings = val
            .get("results")
            .and_then(|r| r.get("bindings"))
            .and_then(|b| b.as_array())
            .cloned()
            .unwrap_or_default();

        let mut by_iri: HashMap<String, String> = HashMap::new();
        for row in &bindings {
            let Some(img) = row
                .get("img")
                .and_then(|v| v.get("value"))
                .and_then(|v| v.as_str())
            else {
                continue;
            };
            let canon = parse_pan_image_iri(img)
                .map(|(o, s, id)| canonical_image_iri(&o, &s, &id))
                .unwrap_or_else(|| img.to_string());
            let rp = row
                .get("rp")
                .and_then(|v| v.get("value"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let lc = row
                .get("lc")
                .and_then(|v| v.get("value"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let sc = row
                .get("sc")
                .and_then(|v| v.get("value"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let chosen = match text_source {
                "prompt_only" => rp,
                "caption_only" => lc.or(sc),
                _ => rp.or(lc).or(sc),
            };
            if let Some(txt) = chosen {
                by_iri.entry(canon).or_insert_with(|| txt.to_string());
            }
        }
        let mut pairs: Vec<(String, String)> = by_iri.into_iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        if pairs.len() > max_anchors && max_anchors > 0 {
            let n = pairs.len();
            let mut strided = Vec::with_capacity(max_anchors);
            for i in 0..max_anchors {
                let idx = i * n / max_anchors;
                strided.push(pairs[idx].clone());
            }
            pairs = strided;
        }
        Ok(pairs)
    }

    /// List image IRIs belonging to a Pan `ImageSet` (`org/store/set_id`) via `pand` SPARQL.
    pub fn fetch_imageset_iris(
        &self,
        org: &str,
        store: &str,
        set_id: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<String>> {
        let valid_seg = |s: &str| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        if !valid_seg(org) || !valid_seg(store) || !valid_seg(set_id) {
            anyhow::bail!("invalid Pan ImageSet spec '{org}/{store}/{set_id}'");
        }
        let lim = limit.clamp(1, 2000);
        let set_iri = format!("https://subtexture.org/{org}/{store}/pan/ImageSet/{set_id}");
        let query = format!(
            "PREFIX pan: <https://subtexture.org/ontology/pan/>\n\
             SELECT DISTINCT ?img WHERE {{\n\
               GRAPH ?g {{\n\
                 ?img a pan:Image ;\n\
                      pan:relatedToId <{set_iri}> .\n\
               }}\n\
             }} LIMIT {lim}"
        );
        let url = format!("{}/pan/{org}/{store}/sparql", self.pan_url);
        let resp = self.send_with_service_token(|c| {
            c.post(&url)
                .timeout(Duration::from_secs(30))
                .header("Content-Type", "application/sparql-query")
                .header("Accept", "application/sparql-results+json")
                .body(query.clone())
        })?;
        if !resp.status().is_success() {
            anyhow::bail!("pand sparql for ImageSet returned {}", resp.status());
        }
        let val: serde_json::Value = resp.json()?;
        let mut out = Vec::new();
        if let Some(bindings) = val
            .get("results")
            .and_then(|r| r.get("bindings"))
            .and_then(|b| b.as_array())
        {
            for row in bindings {
                if let Some(img) = row
                    .get("img")
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_str())
                {
                    out.push(img.to_string());
                }
            }
        }
        Ok(out)
    }

    /// Return all Pan image IRIs marked `pan:punctumSteered true` across `stores`,
    /// cached for `min_interval_secs` so `/queue` stays sub-50ms.
    pub fn fetch_steered_iris(
        &self,
        stores: &[PanStoreMeta],
        min_interval_secs: u64,
    ) -> std::collections::HashSet<String> {
        if let Ok(guard) = self.steered_cache.read() {
            if let Some(at) = guard.0 {
                if at.elapsed() < Duration::from_secs(min_interval_secs) {
                    return guard.1.clone();
                }
            }
        }
        let query = "PREFIX pan: <https://subtexture.org/ontology/pan/>\n\
                     SELECT DISTINCT ?img WHERE {\n\
                       GRAPH ?g { ?img pan:punctumSteered true . }\n\
                     }";
        let mut found = std::collections::HashSet::new();
        for st in stores {
            let url = format!("{}/pan/{}/{}/sparql", self.pan_url, st.org, st.store);
            let Ok(resp) = self.send_with_service_token(|c| {
                c.post(&url)
                    .timeout(Duration::from_secs(10))
                    .header("Content-Type", "application/sparql-query")
                    .header("Accept", "application/sparql-results+json")
                    .body(query)
            }) else {
                continue;
            };
            if !resp.status().is_success() {
                continue;
            }
            let Ok(val) = resp.json::<serde_json::Value>() else {
                continue;
            };
            if let Some(bindings) = val
                .get("results")
                .and_then(|r| r.get("bindings"))
                .and_then(|b| b.as_array())
            {
                for row in bindings {
                    if let Some(img) = row
                        .get("img")
                        .and_then(|v| v.get("value"))
                        .and_then(|v| v.as_str())
                    {
                        found.insert(img.to_string());
                    }
                }
            }
        }
        if let Ok(mut guard) = self.steered_cache.write() {
            *guard = (Some(Instant::now()), found.clone());
        }
        found
    }

    /// Return all Pan image IRIs marked `pan:isRejected true` across `stores`,
    /// cached for `min_interval_secs` so `/queue`'s in-memory fast path immediately
    /// excludes images rejected directly in Pan without waiting for a full rescore.
    pub fn fetch_rejected_iris(
        &self,
        stores: &[PanStoreMeta],
        min_interval_secs: u64,
    ) -> std::collections::HashSet<String> {
        if let Ok(guard) = self.rejected_cache.read() {
            if let Some(at) = guard.0 {
                if at.elapsed() < Duration::from_secs(min_interval_secs) {
                    return guard.1.clone();
                }
            }
        }
        let query = "PREFIX pan: <https://subtexture.org/ontology/pan/>\n\
                     SELECT DISTINCT ?img WHERE {\n\
                       GRAPH ?g { ?img pan:isRejected true . }\n\
                     }";
        let mut found = std::collections::HashSet::new();
        for st in stores {
            let url = format!("{}/pan/{}/{}/sparql", self.pan_url, st.org, st.store);
            let Ok(resp) = self.send_with_service_token(|c| {
                c.post(&url)
                    .timeout(Duration::from_secs(10))
                    .header("Content-Type", "application/sparql-query")
                    .header("Accept", "application/sparql-results+json")
                    .body(query)
            }) else {
                continue;
            };
            if !resp.status().is_success() {
                continue;
            }
            let Ok(val) = resp.json::<serde_json::Value>() else {
                continue;
            };
            if let Some(bindings) = val
                .get("results")
                .and_then(|r| r.get("bindings"))
                .and_then(|b| b.as_array())
            {
                for row in bindings {
                    if let Some(img) = row
                        .get("img")
                        .and_then(|v| v.get("value"))
                        .and_then(|v| v.as_str())
                    {
                        found.insert(img.to_string());
                    }
                }
            }
        }
        if let Ok(mut guard) = self.rejected_cache.write() {
            *guard = (Some(Instant::now()), found.clone());
        }
        found
    }

    /// Score all non-rejected images in one Pan store in-place via `POST /pan/{org}/{store}/score`.
    pub fn score_store(
        &self,
        org: &str,
        store: &str,
        req: &PanScoreRequest,
    ) -> anyhow::Result<PanScoreResponse> {
        let url = format!("{}/pan/{org}/{store}/score", self.pan_url);
        let resp = self
            .send_with_service_token(|c| c.post(&url).json(req))?
            .error_for_status()?
            .json::<PanScoreResponse>()?;
        Ok(resp)
    }

    /// Mark an image `isRejected: true` in `pand` (`POST /pan/media/{media_id}/set`).
    /// Appends `?store={org}/{store}` when `store_slug` is provided so bare IDs
    /// shared across stores remain unambiguous.
    pub fn reject_media(
        &self,
        media_id: &str,
        store_slug: Option<&str>,
        caller_authorization: Option<&str>,
    ) -> Result<(), String> {
        let pan_endpoint = match store_slug {
            Some(slug) if !slug.is_empty() => {
                format!("{}/pan/media/{media_id}/set?store={slug}", self.pan_url)
            }
            _ => format!("{}/pan/media/{media_id}/set", self.pan_url),
        };
        let payload = serde_json::json!({ "isRejected": true });
        let resp = if let Some(auth) = caller_authorization {
            self.http_client()
                .post(&pan_endpoint)
                .header(reqwest::header::AUTHORIZATION, auth)
                .json(&payload)
                .timeout(Duration::from_secs(10))
                .send()
                .map_err(|e| format!("could not reach pand at {pan_endpoint}: {e}"))?
        } else {
            self.send_with_service_token(|c| {
                c.post(&pan_endpoint)
                    .json(&payload)
                    .timeout(Duration::from_secs(10))
            })
            .map_err(|e| format!("could not reach pand at {pan_endpoint}: {e}"))?
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().unwrap_or_default();
            return Err(format!("pand rejected set isRejected ({status}): {body}"));
        }
        Ok(())
    }

    /// Embed text via `iris` into the active primary multimodal embedding space
    /// (`/percept/embed-8b` for `qwen3-vl-embedding-8b`, `/percept/embed` otherwise),
    /// attaching `ServiceToken` when available.
    pub fn embed_text(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        let route = if self.primary_index() == DEFAULT_QWEN8B_INDEX {
            "percept/embed-8b"
        } else {
            "percept/embed"
        };
        let url = format!("{}/{route}", self.iris_url);
        let text_owned = text.to_string();
        let resp = self
            .send_with_service_token(|c| {
                let form =
                    reqwest::blocking::multipart::Form::new().text("text", text_owned.clone());
                c.post(&url).multipart(form).timeout(Duration::from_secs(30))
            })?
            .error_for_status()?
            .json::<IrisEmbedResponse>()?;
        if resp.vector.is_empty() {
            anyhow::bail!("iris /{route} returned an empty vector");
        }
        if resp.dim != 0 && resp.dim != resp.vector.len() {
            anyhow::bail!(
                "iris /{route} dim {} != vector length {}",
                resp.dim,
                resp.vector.len()
            );
        }
        Ok(resp.vector)
    }

    /// Search nearest archive images in `pand` by either text (embedded via `pand`'s
    /// configured default embedder, falling back to `iris`) or a pre-computed
    /// primary vector, returning `(canonical_iri, similarity)`.
    pub fn search_neighbors(
        &self,
        pan_store: Option<&str>,
        text: Option<&str>,
        vector: Option<&[f32]>,
        k: usize,
    ) -> anyhow::Result<Vec<(String, f64)>> {
        let url = format!("{}/pan/search", self.pan_url);
        let clamped_k = k.clamp(1, 100);
        // When searching by text, omit `index` so `pand` uses whichever text
        // embedder (`embed` or `embed-8b`) is currently active.
        let index_override = vector.map(|_| self.primary_index());
        let body = PanSearchRequest {
            store: pan_store,
            index: index_override,
            text,
            vector,
            k: clamped_k,
        };
        let first = self
            .send_with_service_token(|c| c.post(&url).json(&body))?
            .error_for_status();
        let resp = match first {
            Ok(ok_resp) => ok_resp.json::<PanSearchResponse>()?,
            Err(err) => {
                if let (Some(txt), None) = (text, vector) {
                    let embedded = self.embed_text(txt)?;
                    let retry_body = PanSearchRequest {
                        store: pan_store,
                        index: Some(self.primary_index()),
                        text: None,
                        vector: Some(&embedded),
                        k: clamped_k,
                    };
                    self.send_with_service_token(|c| c.post(&url).json(&retry_body))?
                        .error_for_status()?
                        .json::<PanSearchResponse>()?
                } else {
                    return Err(err.into());
                }
            }
        };

        let fallback_store: Option<(String, String)> = pan_store.and_then(|s| {
            let mut parts = s.split('/');
            let o = parts.next()?.trim();
            let n = parts.next()?.trim();
            (!o.is_empty() && !n.is_empty()).then(|| (o.to_string(), n.to_string()))
        });

        let mut out = Vec::with_capacity(resp.hits.len());
        for h in resp.hits {
            let raw = h.id.trim().trim_start_matches('<').trim_end_matches('>');
            let iri = if raw.starts_with("https://subtexture.org/") {
                raw.to_string()
            } else if let Some(rest) = raw.strip_prefix("https://repolex.ai/") {
                format!("https://subtexture.org/{rest}")
            } else if let Some(bare) = raw.rsplit('/').next() {
                if let Some((ref o, ref s)) = fallback_store {
                    canonical_image_iri(o, s, bare)
                } else {
                    raw.to_string()
                }
            } else {
                raw.to_string()
            };
            out.push((iri, h.score));
        }
        Ok(out)
    }
}

pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_address_under_the_earlier_root_names_the_same_image() {
        let now = parse_pan_image_iri("https://subtexture.org/alpha/alice/pan/Image/abcd2345");
        assert_eq!(now, Some(("alpha".into(), "alice".into(), "abcd2345".into())));
        assert_eq!(parse_pan_image_iri("<https://repolex.ai/alpha/alice/pan/Image/abcd2345>"), now);
    }

    #[test]
    fn parse_f16_stream_roundtrip() {
        let dim = 4;
        let mut buf = Vec::new();
        for (id, raw) in [("abc123", [1.0_f32, 0.0, 0.0, 0.0]), ("xyz9", [0.0, 3.0, 4.0, 0.0])] {
            buf.push(id.len() as u8);
            buf.extend_from_slice(id.as_bytes());
            for x in raw {
                buf.extend_from_slice(&f16::from_f32(x).to_bits().to_le_bytes());
            }
        }
        let parsed = parse_f16_stream(&buf, dim, true).expect("parse f16");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, "abc123");
        assert!((parsed[0].1[0] - 1.0).abs() < 1e-3);
        assert_eq!(parsed[1].0, "xyz9");
        assert!((parsed[1].1[1] - 0.6).abs() < 1e-2);
        assert!((parsed[1].1[2] - 0.8).abs() < 1e-2);
    }

    #[test]
    fn active_indexes_prefers_8b_when_covered_and_falls_back_to_2b_during_backfill() {
        let client = PanClient::new("http://127.0.0.1:7403", Vec::new());

        // Case 1: Store with >= 80% 8B coverage (e.g. roland/corpus) selects 8B and omits redundant 2B.
        let full_8b = PanStoreMeta {
            org: "roland".into(),
            store: "corpus".into(),
            slug: "roland/corpus".into(),
            dim: 4096,
            count: 42957,
            indexes: HashMap::from([
                ("qwen3-vl-embedding-8b".into(), PanIndexMeta { dim: 4096, count: 42957 }),
                ("qwen3-vl-embedding-2b".into(), PanIndexMeta { dim: 2048, count: 42279 }),
                ("dinov3-vith16plus-s512-clsmean".into(), PanIndexMeta { dim: 2560, count: 42957 }),
                ("siglip2-so400m-patch14-384".into(), PanIndexMeta { dim: 1152, count: 42957 }),
            ]),
        };
        let names_full: Vec<String> = client
            .active_indexes_for_store(&full_8b)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert!(names_full.contains(&"qwen3-vl-embedding-8b".to_string()));
        assert!(!names_full.contains(&"qwen3-vl-embedding-2b".to_string()));

        // Case 2: Legacy soul store mid-backfill (20% 8B, 100% 2B) keeps 2B active until 8B >= 80%.
        let mid_backfill = PanStoreMeta {
            org: "alpha".into(),
            store: "alice".into(),
            slug: "alpha/alice".into(),
            dim: 4096,
            count: 10000,
            indexes: HashMap::from([
                ("qwen3-vl-embedding-8b".into(), PanIndexMeta { dim: 4096, count: 2000 }),
                ("qwen3-vl-embedding-2b".into(), PanIndexMeta { dim: 2048, count: 10000 }),
                ("dinov3-vith16plus-s512-clsmean".into(), PanIndexMeta { dim: 2560, count: 10000 }),
            ]),
        };
        let names_mid: Vec<String> = client
            .active_indexes_for_store(&mid_backfill)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert!(!names_mid.contains(&"qwen3-vl-embedding-8b".to_string()));
        assert!(names_mid.contains(&"qwen3-vl-embedding-2b".to_string()));

        // Case 3: New post-cutover store (100% 8B, 0% 2B) works cleanly with zero 2B vectors.
        let post_cutover = PanStoreMeta {
            org: "alpha".into(),
            store: "bob".into(),
            slug: "alpha/bob".into(),
            dim: 4096,
            count: 500,
            indexes: HashMap::from([
                ("qwen3-vl-embedding-8b".into(), PanIndexMeta { dim: 4096, count: 500 }),
                ("dinov3-vith16plus-s512-clsmean".into(), PanIndexMeta { dim: 2560, count: 500 }),
            ]),
        };
        let names_post: Vec<String> = client
            .active_indexes_for_store(&post_cutover)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(
            names_post,
            vec!["qwen3-vl-embedding-8b".to_string(), "dinov3-vith16plus-s512-clsmean".to_string()]
        );
    }
}
