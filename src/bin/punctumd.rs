//! `punctumd` — the Punctum daemon (port `7406`).
//! Discovers squad folders from Syrinx `GET /squad` (matching `horaed` and `raveld`),
//! opens each soul's `.punctum/_ignore/` store, and serves the Subtexture HTTP surface.

use std::path::PathBuf;
use std::sync::Arc;

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("punctumd: {e:#}");
        std::process::exit(1);
    }
}

async fn run() -> anyhow::Result<()> {
    let cfg = punctum::config::load()?;
    let index = punctum::query_index().map_err(anyhow::Error::msg)?;
    let (properties, classes) = index.len();
    eprintln!(
        "punctumd {} (pid {}): query index built: {properties} properties and {classes} classes",
        env!("CARGO_PKG_VERSION"),
        std::process::id()
    );

    let entries = squad_entries(&cfg.syrinx_url).await?;
    let mut stores = Vec::new();
    for (org, name, folder) in entries {
        match punctum::store::PunctumStore::open(&org, &name, &folder) {
            Ok(s) => stores.push(Arc::new(s)),
            Err(e) => eprintln!("punctumd: {org}/{name} ({}) not opened: {e:#}", folder.display()),
        }
    }
    if stores.is_empty() {
        anyhow::bail!("no store opened from Syrinx squad list at {}", cfg.syrinx_url);
    }

    let keyring = match cfg.identity.as_str() {
        "off" => tessera::Keyring::Off,
        "subtexture" => {
            let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
            tessera::Keyring::subtexture_in_home(&home)
        }
        other => anyhow::bail!("identity = {other:?}: expected \"subtexture\" or \"off\""),
    };
    eprintln!("punctumd: identity {}", keyring.provider_name());

    let app = Arc::new(punctum::http::App {
        stores,
        index,
        keyring,
        started: punctum::store::now(),
        pan_url: cfg.pan_url,
    });
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", cfg.port)).await?;
    eprintln!("punctumd: listening on http://127.0.0.1:{}", cfg.port);
    axum::serve(listener, punctum::http::router(app))
        .with_graceful_shutdown(async {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("signal");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {},
                _ = term.recv() => {},
            }
            eprintln!("punctumd: stopping");
        })
        .await?;
    Ok(())
}

async fn squad_entries(syrinx: &str) -> anyhow::Result<Vec<(String, String, PathBuf)>> {
    let url = format!("{}/squad", syrinx.trim_end_matches('/'));
    let v: serde_json::Value = tokio::task::spawn_blocking(move || -> anyhow::Result<serde_json::Value> {
        let resp = reqwest::blocking::Client::new()
            .get(&url)
            .timeout(std::time::Duration::from_secs(10))
            .send()?
            .error_for_status()?
            .json()?;
        Ok(resp)
    })
    .await??;
    let list = v
        .get("squad")
        .and_then(|s| s.as_array())
        .ok_or_else(|| anyhow::anyhow!("no squad list in Syrinx response"))?;
    let mut out = Vec::new();
    for item in list {
        let Some(folder_str) = item.get("folder").and_then(|f| f.as_str()) else { continue };
        let folder = PathBuf::from(folder_str);
        let name = item
            .get("squaddie")
            .or_else(|| item.get("username"))
            .and_then(|u| u.as_str())
            .map(String::from)
            .or_else(|| folder.file_name().and_then(|n| n.to_str()).map(String::from));
        let org = item
            .get("squad")
            .or_else(|| item.get("org"))
            .and_then(|o| o.as_str())
            .map(String::from)
            .or_else(|| {
                folder
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(String::from)
            });
        if let (Some(o), Some(n)) = (org, name) {
            out.push((o, n, folder));
        }
    }
    Ok(out)
}
