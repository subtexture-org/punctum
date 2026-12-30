//! `punctum` — standalone non-verbal preference engine for Subtexture.
//!
//! Compiles in `ontology/punctum.ttl` and `ontology/subtexture.ttl` so `calamus`
//! builds its OWL 2 QL rewrite index from the ontology alone (never from data).

use std::path::PathBuf;

pub mod compass;
pub mod config;
pub mod consensus;
pub mod http;
pub mod model;
pub mod probe;
pub mod service_token;
pub mod store;
pub mod vectors;

/// Punctum's own ontology, compiled in.
pub const PUNCTUM_TTL: &str = include_str!("../ontology/punctum.ttl");

/// Shared Subtexture base ontology (`subtexture-org/subtexture/ontology/subtexture.ttl`).
pub const SUBTEXTURE_TTL: &str = include_str!("../ontology/subtexture.ttl");

pub const SUBTEXTURE_NS: &str = "https://subtexture.org/ontology/subtexture/";

/// Build the `calamus` OWL 2 QL query rewrite index from `subtexture.ttl` + `punctum.ttl`.
pub fn query_index() -> Result<calamus::Index, String> {
    calamus::Index::from_turtle(&[SUBTEXTURE_TTL, PUNCTUM_TTL], &[SUBTEXTURE_NS])
        .map_err(|e| format!("ontology would not index: {e}"))
}

pub fn state_dir() -> PathBuf {
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        return paths.app_state_dir("punctum");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| ".".into());
    home.join(".local/state/punctum")
}

pub fn pid_file() -> PathBuf {
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        if paths.is_subtexture_installed() {
            return paths.pid_file("punctumd");
        }
    }
    state_dir().join("punctumd.pid")
}

pub fn log_file() -> PathBuf {
    if let Ok(paths) = tessera::SubtexturePaths::from_env() {
        if paths.is_subtexture_installed() {
            return paths.log_file("punctumd");
        }
    }
    state_dir().join("punctumd.log")
}

pub fn krea2_bridge_file() -> PathBuf {
    state_dir().join("krea2-compass-bridge.json")
}

pub fn dit_bridge_file() -> PathBuf {
    state_dir().join("krea2-dit-bridge.json")
}

pub fn text_bridge_file() -> PathBuf {
    state_dir().join("text-compass-bridge.json")
}

pub fn rerank_bridge_file() -> PathBuf {
    state_dir().join("rerank-compass-bridge.json")
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_ontology_indexes() {
        super::query_index().expect("subtexture.ttl + punctum.ttl build a calamus index");
    }
}
