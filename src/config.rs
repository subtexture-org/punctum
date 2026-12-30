//! Daemon configuration for `punctumd`, matching Subtexture stack conventions.
//!
//! Resolves `~/.config/subtexture/punctum/config.toml` via [`tessera::SubtexturePaths`]
//! (falling back to `~/.config/punctum/config.toml` and built-in defaults) and reads
//! shared `[ports]` (`punctum`, `pan`, `iris`, `syrinx`) from global
//! `~/.config/subtexture/config.toml` whenever explicit CLI or service config URLs
//! are not overridden.
//!
//! Pluggable embedding setup: override `[[embeddings]]` in `config.toml` to swap
//! or add any named Pan vector index without recompiling `punctumd`.

use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const DEFAULT_PORT: u16 = 7404;
pub const DEFAULT_SYRINX_PORT: u16 = 7400;
pub const DEFAULT_PAN_PORT: u16 = 7403;
pub const DEFAULT_IRIS_PORT: u16 = 7406;

pub const DEFAULT_PRIMARY_INDEX: &str = "qwen3-vl-embedding-8b";
pub const DEFAULT_QWEN8B_INDEX: &str = "qwen3-vl-embedding-8b";
pub const DEFAULT_QWEN2B_INDEX: &str = "qwen3-vl-embedding-2b";
pub const DEFAULT_DINO_INDEX: &str = "dinov3-vith16plus-s512-clsmean";
pub const DEFAULT_SIGLIP2_INDEX: &str = "siglip2-so400m-patch14-384";
pub const DEFAULT_TOPIQ_NR_INDEX: &str = "topiq-nr";
pub const DEFAULT_COLOR_LIGHT_INDEX: &str = "color-light-craft-v1";
pub const DEFAULT_POSE_DEPTH_INDEX: &str = "pose-depth-geo-v1";
pub const DEFAULT_BUFFALO_PRIMARY_INDEX: &str = "buffalo-l-primary-v1";
pub const DEFAULT_FACE_AFFECT_INDEX: &str = "face-affect-v1";

/// One named Pan vector index participating in Punctum's additive linear probe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
            index: DEFAULT_QWEN8B_INDEX.into(),
            min_coverage: 0.80,
            l2_lambda: None,
            optional: false,
            raw: false,
        },
        EmbeddingSpec {
            index: DEFAULT_QWEN2B_INDEX.into(),
            min_coverage: 0.80,
            l2_lambda: None,
            optional: true,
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
            index: DEFAULT_SIGLIP2_INDEX.into(),
            min_coverage: 0.80,
            l2_lambda: None,
            optional: true,
            raw: false,
        },
        EmbeddingSpec {
            index: DEFAULT_TOPIQ_NR_INDEX.into(),
            min_coverage: 0.80,
            l2_lambda: Some(0.15),
            optional: true,
            raw: true,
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliOverrides {
    pub config_file: Option<PathBuf>,
    pub port: Option<u16>,
    pub syrinx_url: Option<String>,
    pub pan_url: Option<String>,
    pub iris_url: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_syrinx_url")]
    pub syrinx_url: String,
    #[serde(default = "default_pan_url")]
    pub pan_url: String,
    #[serde(default = "default_iris_url")]
    pub iris_url: String,
    #[serde(default = "default_identity")]
    pub identity: String,
    #[serde(default = "default_embeddings")]
    pub embeddings: Vec<EmbeddingSpec>,
    #[serde(default)]
    pub consensus: crate::consensus::ConsensusConfig,
}

fn default_port() -> u16 {
    DEFAULT_PORT
}

fn default_syrinx_url() -> String {
    format!("http://127.0.0.1:{DEFAULT_SYRINX_PORT}")
}

fn default_pan_url() -> String {
    format!("http://127.0.0.1:{DEFAULT_PAN_PORT}")
}

fn default_iris_url() -> String {
    format!("http://127.0.0.1:{DEFAULT_IRIS_PORT}")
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
            iris_url: default_iris_url(),
            identity: default_identity(),
            embeddings: default_embeddings(),
            consensus: crate::consensus::ConsensusConfig::default(),
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RawOwnConfig {
    port: Option<u16>,
    syrinx_url: Option<String>,
    pan_url: Option<String>,
    iris_url: Option<String>,
    identity: Option<String>,
    embeddings: Option<Vec<EmbeddingSpec>>,
    consensus: Option<crate::consensus::ConsensusConfig>,
    daemons: BTreeMap<String, String>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RawGlobalConfig {
    ports: BTreeMap<String, u16>,
}

fn read_optional_toml<T: Default + for<'de> Deserialize<'de>>(path: &Path) -> anyhow::Result<T> {
    match std::fs::read_to_string(path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("cannot parse TOML configuration at {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(e).with_context(|| format!("cannot read {}", path.display())),
    }
}

/// Resolve the active `punctum` service configuration file for `paths`:
/// prefers `~/.config/subtexture/punctum/config.toml` when present, falls back
/// to an existing `~/.config/punctum/config.toml` during migration or standalone
/// operation, and otherwise returns the canonical Subtexture or standalone path.
pub fn config_path_for(paths: &tessera::SubtexturePaths) -> PathBuf {
    let sub = paths.subtexture_app_config_file("punctum");
    if sub.exists() {
        return sub;
    }
    let legacy = paths.home_dir().join(".config/punctum/config.toml");
    if legacy.exists() {
        return legacy;
    }
    let standalone = paths.app_config_file("punctum");
    if standalone.exists() {
        return standalone;
    }
    if paths.is_subtexture_installed() {
        sub
    } else {
        standalone
    }
}

pub fn config_path() -> PathBuf {
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        return config_path_for(&paths);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| ".".into());
    home.join(".config/punctum/config.toml")
}

impl Config {
    /// Load configuration from explicit `own_file` and `global_file` paths with
    /// optional command-line overrides.
    pub fn from_files(
        own_file: &Path,
        global_file: Option<&Path>,
        cli: &CliOverrides,
    ) -> anyhow::Result<Self> {
        let own_path = cli.config_file.as_deref().unwrap_or(own_file);
        let own: RawOwnConfig = read_optional_toml(own_path)?;
        let global: RawGlobalConfig = match global_file {
            Some(p) => read_optional_toml(p)?,
            None => RawGlobalConfig::default(),
        };

        let port = cli
            .port
            .or(own.port)
            .or_else(|| global.ports.get("punctum").copied())
            .unwrap_or(DEFAULT_PORT);

        let pan_url = cli
            .pan_url
            .clone()
            .or(own.pan_url)
            .or_else(|| own.daemons.get("pan").cloned())
            .or_else(|| {
                global
                    .ports
                    .get("pan")
                    .map(|p| format!("http://127.0.0.1:{p}"))
            })
            .unwrap_or_else(default_pan_url);

        let iris_url = cli
            .iris_url
            .clone()
            .or(own.iris_url)
            .or_else(|| own.daemons.get("iris").cloned())
            .or_else(|| {
                global
                    .ports
                    .get("iris")
                    .map(|p| format!("http://127.0.0.1:{p}"))
            })
            .unwrap_or_else(default_iris_url);

        let syrinx_url = cli
            .syrinx_url
            .clone()
            .or(own.syrinx_url)
            .or_else(|| own.daemons.get("syrinx").cloned())
            .or_else(|| {
                global
                    .ports
                    .get("syrinx")
                    .map(|p| format!("http://127.0.0.1:{p}"))
            })
            .unwrap_or_else(default_syrinx_url);

        let identity = own.identity.unwrap_or_else(default_identity);
        let embeddings = match own.embeddings {
            Some(list) if !list.is_empty() => list,
            _ => default_embeddings(),
        };
        let consensus = own.consensus.unwrap_or_default();

        Ok(Self {
            port,
            syrinx_url,
            pan_url,
            iris_url,
            identity,
            embeddings,
            consensus,
        })
    }

    /// Load configuration using an explicit [`tessera::SubtexturePaths`] root and
    /// optional command-line overrides.
    pub fn load_for_paths(
        paths: &tessera::SubtexturePaths,
        cli: &CliOverrides,
    ) -> anyhow::Result<Self> {
        let own = config_path_for(paths);
        let global = paths.global_config_file();
        Self::from_files(&own, Some(&global), cli)
    }
}

pub fn load_with_cli(cli: &CliOverrides) -> anyhow::Result<Config> {
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        return Config::load_for_paths(&paths, cli);
    }
    let own = config_path();
    Config::from_files(&own, None, cli)
}

pub fn load() -> anyhow::Result<Config> {
    load_with_cli(&CliOverrides::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtexture_paths_and_global_ports_resolve_with_precedence() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let paths = tessera::SubtexturePaths::for_home(tmp.path());

        // 1. No files at all -> built-in defaults.
        let base = Config::load_for_paths(&paths, &CliOverrides::default()).unwrap();
        assert_eq!(base.port, 7404);
        assert_eq!(base.pan_url, "http://127.0.0.1:7403");
        assert_eq!(base.iris_url, "http://127.0.0.1:7406");
        assert_eq!(base.syrinx_url, "http://127.0.0.1:7400");

        // 2. Global ~/.config/subtexture/config.toml [ports] sets punctum, pan, iris.
        std::fs::create_dir_all(paths.subtexture_config_dir()).unwrap();
        std::fs::write(
            paths.global_config_file(),
            "auth_mode = \"permissive\"\n[ports]\npunctum = 7506\npan = 7501\niris = 1315\nsyrinx = 7505\n",
        )
        .unwrap();
        let from_ports = Config::load_for_paths(&paths, &CliOverrides::default()).unwrap();
        assert_eq!(from_ports.port, 7506);
        assert_eq!(from_ports.pan_url, "http://127.0.0.1:7501");
        assert_eq!(from_ports.iris_url, "http://127.0.0.1:1315");
        assert_eq!(from_ports.syrinx_url, "http://127.0.0.1:7505");

        // 3. Legacy ~/.config/punctum/config.toml still works as fallback when subtexture/punctum/config.toml is absent.
        let legacy_dir = tmp.path().join(".config/punctum");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        std::fs::write(
            legacy_dir.join("config.toml"),
            "port = 7606\npan_url = \"http://127.0.0.1:7601\"\n",
        )
        .unwrap();
        let from_legacy = Config::load_for_paths(&paths, &CliOverrides::default()).unwrap();
        assert_eq!(from_legacy.port, 7606);
        assert_eq!(from_legacy.pan_url, "http://127.0.0.1:7601");
        assert_eq!(from_legacy.iris_url, "http://127.0.0.1:1315");

        // 4. ~/.config/subtexture/punctum/config.toml wins over legacy file and global [ports].
        std::fs::create_dir_all(paths.subtexture_app_config_dir("punctum")).unwrap();
        std::fs::write(
            paths.subtexture_app_config_file("punctum"),
            "port = 7706\niris_url = \"http://10.0.0.5:1215\"\n",
        )
        .unwrap();
        let from_sub = Config::load_for_paths(&paths, &CliOverrides::default()).unwrap();
        assert_eq!(from_sub.port, 7706);
        assert_eq!(from_sub.pan_url, "http://127.0.0.1:7501");
        assert_eq!(from_sub.iris_url, "http://10.0.0.5:1215");

        // 5. Explicit CLI overrides win over everything.
        let cli = CliOverrides {
            config_file: None,
            port: Some(7806),
            pan_url: Some("http://127.0.0.1:7801".into()),
            iris_url: Some("http://127.0.0.1:1815".into()),
            syrinx_url: None,
        };
        let from_cli = Config::load_for_paths(&paths, &cli).unwrap();
        assert_eq!(from_cli.port, 7806);
        assert_eq!(from_cli.pan_url, "http://127.0.0.1:7801");
        assert_eq!(from_cli.iris_url, "http://127.0.0.1:1815");
    }
}
