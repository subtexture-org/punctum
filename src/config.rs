//! Daemon configuration for `punctumd`, matching `horaed` / `pand` conventions.
//! Reads `~/.config/punctum/config.toml` when present; defaults work out of the box.
//!
//! Pluggable embedding setup: override `[[embeddings]]` in `config.toml` to swap
//! or add any named Pan vector index without recompiling `punctumd`.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DEFAULT_PRIMARY_INDEX: &str = "qwen3-vl-embedding-2b";
pub const DEFAULT_DINO_INDEX: &str = "dinov3-vith16plus-s512-clsmean";
pub const DEFAULT_COLOR_LIGHT_INDEX: &str = "color-light-craft-v1";
pub const DEFAULT_POSE_DEPTH_INDEX: &str = "pose-depth-geo-v1";
pub const DEFAULT_BUFFALO_PRIMARY_INDEX: &str = "buffalo-l-primary-v1";
pub const DEFAULT_FACE_AFFECT_INDEX: &str = "face-affect-v1";

/// One named Pan vector index participating in Punctum's additive linear probe.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbeddingSpec {
    /// Exact Pan index name (must match `GET /pan/stores` -> `indexes.<name>`).
    pub index: String,
    /// Minimum fraction `[0.0, 1.0]` of a store's primary-index images that must
    /// be embedded in this index before Punctum includes it in that store's
    /// `POST /pan/{org}/{store}/score` call (prevents dropping un-backfilled
    /// images while a backfill is still running).
    #[serde(default = "default_min_coverage")]
    pub min_coverage: f64,
    /// Optional per-index L2 regularization override (defaults to `0.08`).
    #[serde(default)]
    pub l2_lambda: Option<f32>,
    /// When `true`, images missing a vector in this index are still scored with
    /// zero contribution from this index, and each ensemble head learns a
    /// `present_bias` added only when the vector is present (for sparse signals
    /// such as faces or people).
    #[serde(default)]
    pub optional: bool,
    /// When `true`, vectors are stored RAW in `pand` (not L2-normalized);
    /// `punctumd` fetches them without L2 normalization, standardizes per
    /// feature during fitting, and folds `(mean, std)` into the exported
    /// weights and bias before calling `pand` `POST /score`.
    #[serde(default)]
    pub raw: bool,
}

fn default_min_coverage() -> f64 {
    0.80
}

pub fn default_embeddings() -> Vec<EmbeddingSpec> {
    vec![
        EmbeddingSpec {
            index: DEFAULT_PRIMARY_INDEX.into(),
            min_coverage: 0.0,
            l2_lambda: None,
            optional: false,
            raw: false,
        },
        EmbeddingSpec {
            index: DEFAULT_DINO_INDEX.into(),
            min_coverage: 0.80,
            l2_lambda: None,
            optional: false,
            raw: false,
        },
        EmbeddingSpec {
            index: DEFAULT_COLOR_LIGHT_INDEX.into(),
            min_coverage: 0.05,
            l2_lambda: Some(0.15),
            optional: true,
            raw: true,
        },
        EmbeddingSpec {
            index: DEFAULT_POSE_DEPTH_INDEX.into(),
            min_coverage: 0.05,
            l2_lambda: Some(0.15),
            optional: true,
            raw: true,
        },
        EmbeddingSpec {
            index: DEFAULT_BUFFALO_PRIMARY_INDEX.into(),
            min_coverage: 0.05,
            l2_lambda: Some(0.12),
            optional: true,
            raw: true,
        },
        EmbeddingSpec {
            index: DEFAULT_FACE_AFFECT_INDEX.into(),
            min_coverage: 0.01,
            l2_lambda: Some(0.20),
            optional: true,
            raw: true,
        },
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_syrinx_url")]
    pub syrinx_url: String,
    #[serde(default = "default_pan_url")]
    pub pan_url: String,
    #[serde(default = "default_identity")]
    pub identity: String,
    #[serde(default = "default_embeddings")]
    pub embeddings: Vec<EmbeddingSpec>,
}

fn default_port() -> u16 {
    7406
}

fn default_syrinx_url() -> String {
    "http://127.0.0.1:7405".into()
}

fn default_pan_url() -> String {
    "http://127.0.0.1:7401".into()
}

fn default_identity() -> String {
    "subtexture".into()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            port: default_port(),
            syrinx_url: default_syrinx_url(),
            pan_url: default_pan_url(),
            identity: default_identity(),
            embeddings: default_embeddings(),
        }
    }
}

pub fn config_path() -> PathBuf {
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        let sub = paths.subtexture_app_config_file("punctum");
        if sub.exists() || paths.is_subtexture_installed() {
            return sub;
        }
        return paths.app_config_file("punctum");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| ".".into());
    home.join(".config/punctum/config.toml")
}

pub fn load() -> anyhow::Result<Config> {
    let path = config_path();
    if !path.exists() {
        return Ok(Config::default());
    }
    let text = std::fs::read_to_string(&path)?;
    let mut cfg: Config = toml::from_str(&text)?;
    if cfg.embeddings.is_empty() {
        cfg.embeddings = default_embeddings();
    }
    Ok(cfg)
}
