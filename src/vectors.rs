//! Direct read-only vector pool over Pan's on-disk `qwen3-vl-embedding-2b`
//! `usearch` HNSW indexes (`<repo>/.pan/_ignore/hnsw/qwen3-vl-embedding-2b/`).
//!
//! Reading `keymap.json` + mmap'ing `index.usearch` via `usearch::Index::view`
//! loads 147,604+ image addresses in ~200 ms with zero HTTP stall against `pand`,
//! and hydrates a contiguous `f16` matrix in the background (~580 MB RAM) so
//! full-pool probe rescoring runs in ~100 ms on Apple Silicon.

use half::f16;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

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
    pub store_idx: usize,
    pub usearch_key: u64,
}

struct ViewedStore {
    index: Index,
    dim: usize,
}

// `usearch::Index` is thread-safe for read-only `view` + `get`.
unsafe impl Send for ViewedStore {}
unsafe impl Sync for ViewedStore {}

pub struct VectorPool {
    pub dim: usize,
    pub items: Vec<PoolItem>,
    pub iri_to_idx: HashMap<String, usize>,
    pub store_indices: HashMap<String, Vec<usize>>,
    viewed: Vec<ViewedStore>,
    /// Optional contiguous L2-normalized `f16` matrix (`items.len() * dim`),
    /// populated asynchronously in the background for sub-150ms full-pool scoring.
    f16_matrix: RwLock<Option<Vec<f16>>>,
    /// Pan image IRIs marked `pan:isRejected true` — excluded from `/queue` slates
    /// and purged from taste probe training so broken renders never corrupt aesthetic scores.
    rejected: RwLock<HashSet<String>>,
}

#[derive(Deserialize)]
struct PanConfigYml {
    #[serde(default)]
    stores: Vec<String>,
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

/// Discover Pan store folders from `~/.config/pan/config.yml` (matching `pand`).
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
        // `~/.pan` is the standalone `default/default` store; soul folders are `.../<org>/<store>`.
        if path.file_name().and_then(|s| s.to_str()) == Some(".pan") {
            out.push(PanStoreDir {
                org: "default".into(),
                store: "default".into(),
                root: path,
            });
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

fn hnsw_dir_for_store(store: &PanStoreDir, index_name: &str) -> PathBuf {
    if store.root.file_name().and_then(|s| s.to_str()) == Some(".pan") {
        store.root.join("_ignore/hnsw").join(index_name)
    } else {
        store.root.join(".pan/_ignore/hnsw").join(index_name)
    }
}

impl VectorPool {
    /// Open all Pan stores' `qwen3-vl-embedding-2b` `usearch` indexes read-only (`view`).
    pub fn open(stores: &[PanStoreDir], index_name: &str) -> Self {
        let mut items = Vec::new();
        let mut iri_to_idx = HashMap::new();
        let mut store_indices: HashMap<String, Vec<usize>> = HashMap::new();
        let mut viewed = Vec::new();
        let mut dim = DEFAULT_DIM;

        for st in stores {
            let dir = hnsw_dir_for_store(st, index_name);
            let idx_path = dir.join("index.usearch");
            let map_path = dir.join("keymap.json");
            if !idx_path.exists() || !map_path.exists() {
                continue;
            }
            let Ok(map_raw) = fs::read_to_string(&map_path) else {
                continue;
            };
            let Ok(keymap): Result<HashMap<String, u64>, _> = serde_json::from_str(&map_raw) else {
                continue;
            };
            if keymap.is_empty() {
                continue;
            }
            let opts = IndexOptions {
                dimensions: DEFAULT_DIM,
                metric: MetricKind::Cos,
                quantization: ScalarKind::F32,
                connectivity: 16,
                expansion_add: 128,
                expansion_search: 64,
                multi: false,
            };
            let Ok(index) = Index::new(&opts) else {
                continue;
            };
            let Some(path_str) = idx_path.to_str() else {
                continue;
            };
            if let Err(e) = index.view(path_str) {
                eprintln!("punctumd: could not view {}: {e}", idx_path.display());
                continue;
            }
            let store_dim = index.dimensions();
            if store_dim == 0 {
                continue;
            }
            dim = store_dim;
            let store_idx = viewed.len();
            viewed.push(ViewedStore {
                index,
                dim: store_dim,
            });
            let slug = st.slug();
            let entry_vec = store_indices.entry(slug.clone()).or_default();
            for (media_id, key) in keymap {
                let image_iri = format!(
                    "https://repolex.ai/{}/{}/pan/Image/{}",
                    st.org, st.store, media_id
                );
                let global_idx = items.len();
                iri_to_idx.insert(image_iri.clone(), global_idx);
                entry_vec.push(global_idx);
                items.push(PoolItem {
                    image_iri,
                    media_id,
                    pan_store: slug.clone(),
                    store_idx,
                    usearch_key: key,
                });
            }
        }

        Self {
            dim,
            items,
            iri_to_idx,
            store_indices,
            viewed,
            f16_matrix: RwLock::new(None),
            rejected: RwLock::new(HashSet::new()),
        }
    }

    /// Build an in-memory synthetic `VectorPool` for unit tests without touching disk.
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
                store_idx: 0,
                usearch_key: i as u64,
            });
        }

        Self {
            dim,
            items,
            iri_to_idx,
            store_indices,
            viewed: Vec::new(),
            f16_matrix: RwLock::new(Some(matrix)),
            rejected: RwLock::new(HashSet::new()),
        }
    }

    pub fn is_rejected(&self, iri: &str) -> bool {
        self.rejected
            .read()
            .ok()
            .is_some_and(|set| set.contains(iri))
    }

    pub fn mark_rejected(&self, iri: &str) {
        if let Ok(mut set) = self.rejected.write() {
            set.insert(iri.to_string());
        }
    }

    pub fn rejected_count(&self) -> usize {
        self.rejected.read().map(|s| s.len()).unwrap_or(0)
    }

    /// Query `pand` SPARQL across every indexed Pan store for `pan:isRejected true`
    /// and populate `self.rejected`. Fast (~100 ms total across all stores).
    pub fn load_rejected_from_pan(&self, pan_url: &str) -> usize {
        let client = reqwest::blocking::Client::new();
        let base = pan_url.trim_end_matches('/');
        let query = "PREFIX pan: <https://repolex.ai/ontology/pan/> SELECT ?img WHERE { ?img pan:isRejected true . }";
        let mut total = 0usize;
        for slug in self.store_indices.keys() {
            let url = format!("{base}/pan/{slug}/sparql");
            let Ok(resp) = client
                .post(&url)
                .header("Content-Type", "application/sparql-query")
                .body(query)
                .timeout(std::time::Duration::from_secs(10))
                .send()
            else {
                continue;
            };
            let Ok(v) = resp.json::<serde_json::Value>() else {
                continue;
            };
            if let Some(bindings) = v.pointer("/results/bindings").and_then(|b| b.as_array()) {
                if let Ok(mut set) = self.rejected.write() {
                    for row in bindings {
                        if let Some(iri) = row.pointer("/img/value").and_then(|s| s.as_str()) {
                            if set.insert(iri.to_string()) {
                                total += 1;
                            }
                        }
                    }
                }
            }
        }
        total
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn is_matrix_ready(&self) -> bool {
        self.f16_matrix.read().ok().is_some_and(|g| g.is_some())
    }

    /// Fetch an L2-normalized `f32` vector for item `idx` (from `f16` matrix if hydrated,
    /// otherwise directly from the mmap'd `usearch::Index`).
    pub fn get_vector(&self, idx: usize) -> Option<Vec<f32>> {
        if idx >= self.items.len() {
            return None;
        }
        if let Ok(guard) = self.f16_matrix.read() {
            if let Some(mat) = guard.as_ref() {
                let start = idx * self.dim;
                let slice = mat.get(start..start + self.dim)?;
                return Some(slice.iter().map(|x| x.to_f32()).collect());
            }
        }
        let item = &self.items[idx];
        let vs = self.viewed.get(item.store_idx)?;
        let mut buf = vec![0.0_f32; vs.dim];
        let count = vs.index.get(item.usearch_key, &mut buf).ok()?;
        if count == 0 {
            return None;
        }
        l2_normalize_in_place(&mut buf);
        Some(buf)
    }

    pub fn get_vector_by_iri(&self, iri: &str) -> Option<Vec<f32>> {
        let &idx = self.iri_to_idx.get(iri)?;
        self.get_vector(idx)
    }

    /// Hydrate the contiguous L2-normalized `f16` matrix once (run in a background thread).
    pub fn hydrate_f16_matrix(self: &Arc<Self>) {
        if self.items.is_empty() || self.is_matrix_ready() {
            return;
        }
        let start = std::time::Instant::now();
        let mut mat = vec![f16::ZERO; self.items.len() * self.dim];
        let mut buf = vec![0.0_f32; self.dim];
        let mut ok_count = 0usize;
        for (i, item) in self.items.iter().enumerate() {
            let Some(vs) = self.viewed.get(item.store_idx) else {
                continue;
            };
            if vs.dim != self.dim {
                continue;
            }
            if vs.index.get(item.usearch_key, &mut buf).unwrap_or(0) > 0 {
                l2_normalize_in_place(&mut buf);
                let dst = &mut mat[i * self.dim..(i + 1) * self.dim];
                for (d, &s) in dst.iter_mut().zip(buf.iter()) {
                    *d = f16::from_f32(s);
                }
                ok_count += 1;
            }
        }
        if let Ok(mut guard) = self.f16_matrix.write() {
            *guard = Some(mat);
        }
        eprintln!(
            "punctumd: hydrated {ok_count}/{} {} vectors ({:.1} MB f16) in {:.2}s",
            self.items.len(),
            DEFAULT_INDEX_NAME,
            (self.items.len() * self.dim * 2) as f64 / (1024.0 * 1024.0),
            start.elapsed().as_secs_f64()
        );
    }

    /// Dot product of item `idx` against `weights` (`len == self.dim`), using the
    /// hydrated `f16` matrix when available.
    pub fn dot_all(&self, weights: &[f32]) -> Option<Vec<f32>> {
        if weights.len() != self.dim {
            return None;
        }
        let guard = self.f16_matrix.read().ok()?;
        let mat = guard.as_ref()?;
        let n = self.items.len();
        let dim = self.dim;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let row = &mat[i * dim..(i + 1) * dim];
            let mut acc = 0.0_f32;
            for (&a, &b) in row.iter().zip(weights.iter()) {
                acc += a.to_f32() * b;
            }
            out.push(acc);
        }
        Some(out)
    }

    pub fn cosine_between(&self, a: usize, b: usize) -> f32 {
        let Some(va) = self.get_vector(a) else {
            return 0.0;
        };
        let Some(vb) = self.get_vector(b) else {
            return 0.0;
        };
        dot(&va, &vb)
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
