//! HTTP-backed vector pool & freshness sync against `pand`.
//!
//! Never opens `.pan/_ignore/hnsw/` files directly (avoiding stale views and
//! index/keymap rename races). Instead:
//!   - Startup bulk-loads `GET /pan/{org}/{store}/embeddings?index=...&format=f16`
//!     and records each store's `X-Pan-Snapshot` cursor and vector count, plus
//!     the full `pan:isRejected true` exclusion set.
//!   - Lazy throttled refresh on `/queue` checks `GET /pan/stores` (~13 ms),
//!     pulls `?since=<X-Pan-Snapshot>&format=f16` only for stores whose count
//!     changed, and refreshes the full `pan:isRejected true` set (catching both
//!     external `subtexture-ui` rejects and un-rejects).

use half::f16;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

pub const DEFAULT_INDEX_NAME: &str = "qwen3-vl-embedding-2b";
pub const DEFAULT_DIM: usize = 2048;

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
pub struct PoolItem {
    pub image_iri: String,
    pub media_id: String,
    pub pan_store: String,
}

#[derive(Clone, Debug, Default)]
pub struct RefreshSummary {
    pub stores_checked: usize,
    pub stores_updated: usize,
    pub vectors_added: usize,
    pub rejected_count: usize,
}

struct PoolState {
    dim: usize,
    items: Vec<PoolItem>,
    iri_to_idx: HashMap<String, usize>,
    store_indices: HashMap<String, Vec<usize>>,
    /// Contiguous L2-normalized `f16` matrix (`items.len() * dim`).
    f16_matrix: Vec<f16>,
    /// Per-store `X-Pan-Snapshot` RFC3339 cursor from last `/embeddings` fetch.
    store_snapshots: HashMap<String, String>,
    /// Per-store vector count seen in `GET /pan/stores`.
    store_counts: HashMap<String, usize>,
    /// Pan image IRIs marked `pan:isRejected true`.
    rejected: HashSet<String>,
    /// Last time `refresh_if_stale` ran.
    last_refresh: Option<Instant>,
    /// True once initial startup hydration completes.
    ready: bool,
}

pub struct VectorPool {
    index_name: String,
    state: RwLock<PoolState>,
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

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

/// Discover soul/store folders from `~/.config/pan/config.yml` (used by `punctumd`
/// to make sure `7r1pl3f0rc3/goodlux` is mounted as a Punctum store).
pub fn discover_pan_stores_from_config() -> Vec<PanStoreDir> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let cfg_path = home.join(".config/pan/config.yml");
    let Ok(raw) = fs::read_to_string(&cfg_path) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_yaml::from_str::<PanConfigYml>(&raw) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in parsed.stores {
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
        out.push(PanStoreDir {
            org,
            store,
            root: path,
        });
    }
    out
}

/// Parse `pand`'s binary `format=f16` stream:
/// repeated `[u8 id_len][bare_id UTF-8][dim little-endian f16s]`.
pub fn parse_f16_stream(bytes: &[u8], dim: usize) -> anyhow::Result<Vec<(String, Vec<f16>)>> {
    if dim == 0 {
        anyhow::bail!("dim must be > 0");
    }
    let vec_bytes = dim * 2;
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut tmp = vec![0.0_f32; dim];

    while pos < bytes.len() {
        let id_len = bytes[pos] as usize;
        pos += 1;
        if pos + id_len + vec_bytes > bytes.len() {
            anyhow::bail!("truncated f16 embedding record at byte offset {pos}");
        }
        let id = std::str::from_utf8(&bytes[pos..pos + id_len])?.to_string();
        pos += id_len;

        for (i, chunk) in bytes[pos..pos + vec_bytes].chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            tmp[i] = f16::from_bits(bits).to_f32();
        }
        pos += vec_bytes;
        l2_normalize_in_place(&mut tmp);
        let normed: Vec<f16> = tmp.iter().map(|&x| f16::from_f32(x)).collect();
        out.push((id, normed));
    }
    Ok(out)
}

impl VectorPool {
    pub fn new(index_name: impl Into<String>) -> Self {
        Self {
            index_name: index_name.into(),
            state: RwLock::new(PoolState {
                dim: DEFAULT_DIM,
                items: Vec::new(),
                iri_to_idx: HashMap::new(),
                store_indices: HashMap::new(),
                f16_matrix: Vec::new(),
                store_snapshots: HashMap::new(),
                store_counts: HashMap::new(),
                rejected: HashSet::new(),
                last_refresh: None,
                ready: false,
            }),
        }
    }

    #[cfg(test)]
    pub fn from_synthetic(entries: Vec<(String, String, Vec<f32>)>) -> Self {
        let dim = entries.first().map(|e| e.2.len()).unwrap_or(8);
        let mut items = Vec::with_capacity(entries.len());
        let mut iri_to_idx = HashMap::with_capacity(entries.len());
        let mut store_indices: HashMap<String, Vec<usize>> = HashMap::new();
        let mut matrix = Vec::with_capacity(entries.len() * dim);

        for (i, (iri, pan_store, mut v)) in entries.into_iter().enumerate() {
            l2_normalize_in_place(&mut v);
            for x in v {
                matrix.push(f16::from_f32(x));
            }
            let media_id = iri.rsplit('/').next().unwrap_or(&iri).to_string();
            iri_to_idx.insert(iri.clone(), i);
            store_indices.entry(pan_store.clone()).or_default().push(i);
            items.push(PoolItem {
                image_iri: iri,
                media_id,
                pan_store,
            });
        }

        Self {
            index_name: DEFAULT_INDEX_NAME.into(),
            state: RwLock::new(PoolState {
                dim,
                items,
                iri_to_idx,
                store_indices,
                f16_matrix: matrix,
                store_snapshots: HashMap::new(),
                store_counts: HashMap::new(),
                rejected: HashSet::new(),
                last_refresh: Some(Instant::now()),
                ready: true,
            }),
        }
    }

    pub fn len(&self) -> usize {
        self.state.read().map(|s| s.items.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dim(&self) -> usize {
        self.state.read().map(|s| s.dim).unwrap_or(DEFAULT_DIM)
    }

    pub fn is_matrix_ready(&self) -> bool {
        self.state.read().map(|s| s.ready).unwrap_or(false)
    }

    pub fn pan_store_count(&self) -> usize {
        self.state
            .read()
            .map(|s| s.store_indices.len())
            .unwrap_or(0)
    }

    pub fn is_rejected(&self, iri: &str) -> bool {
        self.state
            .read()
            .ok()
            .is_some_and(|s| s.rejected.contains(iri))
    }

    pub fn mark_rejected(&self, iri: &str) {
        if let Ok(mut s) = self.state.write() {
            s.rejected.insert(iri.to_string());
        }
    }

    pub fn rejected_count(&self) -> usize {
        self.state.read().map(|s| s.rejected.len()).unwrap_or(0)
    }

    pub fn resolve_media_id_to_iri(&self, media_id: &str) -> Option<String> {
        let s = self.state.read().ok()?;
        s.items
            .iter()
            .find(|it| it.media_id == media_id)
            .map(|it| it.image_iri.clone())
    }

    pub fn get_vector(&self, idx: usize) -> Option<Vec<f32>> {
        let s = self.state.read().ok()?;
        let start = idx.checked_mul(s.dim)?;
        let slice = s.f16_matrix.get(start..start + s.dim)?;
        Some(slice.iter().map(|x| x.to_f32()).collect())
    }

    pub fn get_vector_by_iri(&self, iri: &str) -> Option<Vec<f32>> {
        let s = self.state.read().ok()?;
        let &idx = s.iri_to_idx.get(iri)?;
        let start = idx.checked_mul(s.dim)?;
        let slice = s.f16_matrix.get(start..start + s.dim)?;
        Some(slice.iter().map(|x| x.to_f32()).collect())
    }

    pub fn snapshot_items(&self) -> (usize, Vec<PoolItem>, HashMap<String, Vec<usize>>, HashSet<String>) {
        let Ok(s) = self.state.read() else {
            return (DEFAULT_DIM, Vec::new(), HashMap::new(), HashSet::new());
        };
        (
            s.dim,
            s.items.clone(),
            s.store_indices.clone(),
            s.rejected.clone(),
        )
    }

    pub fn dot_all(&self, weights: &[f32]) -> Option<Vec<f32>> {
        let s = self.state.read().ok()?;
        if weights.len() != s.dim {
            return None;
        }
        let n = s.items.len();
        let dim = s.dim;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let row = &s.f16_matrix[i * dim..(i + 1) * dim];
            let mut acc = 0.0_f32;
            for (&a, &b) in row.iter().zip(weights.iter()) {
                acc += a.to_f32() * b;
            }
            out.push(acc);
        }
        Some(out)
    }

    /// Lazy, throttled sync against `pand`:
    ///   1. Checks `GET /pan/stores` (~13 ms) for per-store index counts.
    ///   2. For any store with a changed count (or initial load), fetches
    ///      `GET /pan/{org}/{store}/embeddings?index=...[&since=<snapshot>]&format=f16`.
    ///   3. Refreshes the full `pan:isRejected true` set (~13 ms/store), catching
    ///      both external `subtexture-ui` rejects and un-rejects.
    pub fn refresh_if_stale(self: &Arc<Self>, pan_url: &str, min_interval_secs: u64) -> RefreshSummary {
        {
            let Ok(s) = self.state.read() else {
                return RefreshSummary::default();
            };
            if min_interval_secs > 0 {
                if let Some(last) = s.last_refresh {
                    if last.elapsed() < Duration::from_secs(min_interval_secs) {
                        return RefreshSummary::default();
                    }
                }
            }
        }

        let base = pan_url.trim_end_matches('/');
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());

        let stores_url = format!("{base}/pan/stores");
        let Ok(resp) = client.get(&stores_url).timeout(Duration::from_secs(10)).send() else {
            return RefreshSummary::default();
        };
        let Ok(pan_stores) = resp.json::<Vec<PanStoreApiRow>>() else {
            return RefreshSummary::default();
        };

        let (prev_counts, prev_snapshots): (HashMap<String, usize>, HashMap<String, String>) = {
            let Ok(s) = self.state.read() else {
                return RefreshSummary::default();
            };
            (s.store_counts.clone(), s.store_snapshots.clone())
        };

        let mut summary = RefreshSummary {
            stores_checked: pan_stores.len(),
            ..Default::default()
        };
        let mut active_slugs = Vec::new();

        for st in &pan_stores {
            let Some(info) = st.indexes.get(&self.index_name) else {
                continue;
            };
            if info.count == 0 {
                continue;
            }
            let slug = format!("{}/{}", st.org, st.store);
            active_slugs.push(slug.clone());

            let prev_count = prev_counts.get(&slug).copied().unwrap_or(0);
            if prev_count == info.count && prev_snapshots.contains_key(&slug) {
                continue;
            }

            let mut url = format!(
                "{base}/pan/{}/{}/embeddings?index={}&format=f16",
                st.org, st.store, self.index_name
            );
            if let Some(cursor) = prev_snapshots.get(&slug) {
                if prev_count > 0 && info.count > prev_count {
                    let enc = serde_urlencoded::to_string([("since", cursor.as_str())])
                        .unwrap_or_default();
                    if !enc.is_empty() {
                        url.push('&');
                        url.push_str(&enc);
                    }
                }
            }

            let Ok(er) = client.get(&url).send() else {
                continue;
            };
            if !er.status().is_success() {
                continue;
            }
            let dim = er
                .headers()
                .get("x-pan-dim")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if info.dim > 0 { info.dim } else { DEFAULT_DIM });
            let snapshot = er
                .headers()
                .get("x-pan-snapshot")
                .and_then(|v| v.to_str().ok())
                .map(String::from);
            let Ok(bytes) = er.bytes() else {
                continue;
            };
            let Ok(records) = parse_f16_stream(&bytes, dim) else {
                continue;
            };

            if let Ok(mut s) = self.state.write() {
                if s.items.is_empty() && dim > 0 {
                    s.dim = dim;
                }
                if dim == s.dim {
                    let mut added = 0usize;
                    for (media_id, vec_f16) in records {
                        let image_iri = format!(
                            "https://repolex.ai/{}/{}/pan/Image/{}",
                            st.org, st.store, media_id
                        );
                        if let Some(&existing_idx) = s.iri_to_idx.get(&image_iri) {
                            let row_dim = s.dim;
                            let start = existing_idx * row_dim;
                            s.f16_matrix[start..start + row_dim].copy_from_slice(&vec_f16);
                        } else {
                            let new_idx = s.items.len();
                            s.iri_to_idx.insert(image_iri.clone(), new_idx);
                            s.store_indices.entry(slug.clone()).or_default().push(new_idx);
                            s.f16_matrix.extend_from_slice(&vec_f16);
                            s.items.push(PoolItem {
                                image_iri,
                                media_id,
                                pan_store: slug.clone(),
                            });
                            added += 1;
                        }
                    }
                    summary.vectors_added += added;
                    summary.stores_updated += 1;
                    s.store_counts.insert(slug.clone(), info.count);
                    if let Some(snap) = snapshot {
                        s.store_snapshots.insert(slug.clone(), snap);
                    }
                }
            }
        }

        // Refresh full `pan:isRejected true` set (~13 ms/store) to catch both new rejects and un-rejects.
        let mut fresh_rejected = HashSet::new();
        let query = "PREFIX pan: <https://repolex.ai/ontology/pan/> SELECT ?img WHERE { ?img pan:isRejected true . }";
        for slug in &active_slugs {
            let url = format!("{base}/pan/{slug}/sparql");
            let Ok(resp) = client
                .post(&url)
                .header("Content-Type", "application/sparql-query")
                .body(query)
                .timeout(Duration::from_secs(10))
                .send()
            else {
                continue;
            };
            let Ok(v) = resp.json::<serde_json::Value>() else {
                continue;
            };
            if let Some(bindings) = v.pointer("/results/bindings").and_then(|b| b.as_array()) {
                for row in bindings {
                    if let Some(iri) = row.pointer("/img/value").and_then(|s| s.as_str()) {
                        fresh_rejected.insert(iri.to_string());
                    }
                }
            }
        }

        if let Ok(mut s) = self.state.write() {
            if !active_slugs.is_empty() {
                s.rejected = fresh_rejected;
            }
            summary.rejected_count = s.rejected.len();
            s.last_refresh = Some(Instant::now());
            s.ready = true;
        }

        summary
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_f16_stream_roundtrip() {
        let mut buf = Vec::new();
        let id = "abc12345";
        buf.push(id.len() as u8);
        buf.extend_from_slice(id.as_bytes());
        for v in [3.0_f32, 4.0_f32, 0.0_f32, 0.0_f32] {
            buf.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
        }
        let parsed = parse_f16_stream(&buf, 4).expect("parse f16");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "abc12345");
        assert!((parsed[0].1[0].to_f32() - 0.6).abs() < 1e-2);
        assert!((parsed[0].1[1].to_f32() - 0.8).abs() < 1e-2);
    }
}
