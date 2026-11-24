//! Daemon configuration for `punctumd`, matching `horaed` / `pand` conventions.
//! Reads `~/.config/punctum/config.toml` when present; defaults work out of the box.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
        }
    }
}

pub fn config_path() -> PathBuf {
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
    let cfg: Config = toml::from_str(&text)?;
    Ok(cfg)
}
