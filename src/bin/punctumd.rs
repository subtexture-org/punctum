//! `punctumd` — the Punctum daemon (port `7406`).
//! Discovers stores from Syrinx `GET /squad` unioned with `stores.toml` and Pan's
//! store configuration, opens each store's `.punctum/_ignore/` Oxigraph + `.nq`
//! ledger, connects to `pand` over HTTP, and serves `:7406`.

use punctum::vectors::{discover_pan_stores_from_config, PanClient, PanStoreDir};
use std::collections::HashSet;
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

    let mut seen_slugs: HashSet<String> = HashSet::new();
    let mut all_dirs: Vec<PanStoreDir> = Vec::new();

    if let Ok(squad) = squad_entries(&cfg.syrinx_url).await {
        for (org, name, folder) in squad {
            let slug = format!("{org}/{name}");
            if seen_slugs.insert(slug) {
                all_dirs.push(PanStoreDir {
                    org,
                    store: name,
                    root: folder,
                });
            }
        }
    } else {
        eprintln!("punctumd: Syrinx squad list unavailable at {}; falling back to pan config", cfg.syrinx_url);
    }

    let pan_stores = discover_pan_stores_from_config();
    for ps in &pan_stores {
        if ps.org == "default" {
            continue;
        }
        if seen_slugs.insert(ps.slug()) {
            all_dirs.push(ps.clone());
        }
    }
    // Standalone fallback: when running outside a squad with no non-default stores,
    // accept `default/*` stores or initialize `~/.pan` as `default/default`.
    if all_dirs.is_empty() {
        for ps in &pan_stores {
            if seen_slugs.insert(ps.slug()) {
                all_dirs.push(ps.clone());
            }
        }
        if all_dirs.is_empty() {
            if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
                let standalone_root = home.join(".pan");
                if standalone_root.exists() {
                    all_dirs.push(PanStoreDir {
                        org: "default".into(),
                        store: "default".into(),
                        root: standalone_root,
                    });
                }
            }
        }
    }

    let mut stores = Vec::new();
    for dir in &all_dirs {
        match punctum::store::PunctumStore::open(&dir.org, &dir.store, &dir.root) {
            Ok(s) => stores.push(Arc::new(s)),
            Err(e) => eprintln!(
                "punctumd: {} ({}) not opened: {e:#}",
                dir.slug(),
                dir.root.display()
            ),
        }
    }
    if stores.is_empty() {
        anyhow::bail!("no store opened from Syrinx or ~/.config/pan/config.yml");
    }

    // Zero local vector matrix: all vectors live in `pand` and are accessed on demand
    // via `POST /pan/{org}/{store}/vectors` and `POST /pan/{org}/{store}/score`.
    let pan = Arc::new(PanClient::new(&cfg.pan_url, cfg.embeddings.clone()));
    {
        let pan_bg = Arc::clone(&pan);
        let stores_bg = stores.clone();
        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let pan_stores = pan_bg.refresh_stores(0);
            let total: usize = pan_stores.iter().map(|s| s.count).sum();
            let configured: Vec<&str> = pan_bg
                .embeddings()
                .iter()
                .map(|e| e.index.as_str())
                .collect();
            eprintln!(
                "punctumd: connected to pand ({} images across {} Pan store(s), configured embeddings: [{}], zero local vector copy) in {:.2}s",
                total,
                pan_stores.len(),
                configured.join(", "),
                start.elapsed().as_secs_f64()
            );
            for st in &stores_bg {
                let count = st.trials_log.read().map(|l| l.len()).unwrap_or(0);
                if count >= 3 {
                    if let Err(e) = st.retrain_via_pan(&pan_bg) {
                        eprintln!("punctumd: startup retrain for {} failed: {e:#}", st.store_slug());
                    }
                }
            }
        });
    }

    let keyring = match cfg.identity.as_str() {
        "off" => tessera::Keyring::Off,
        "subtexture" => tessera::Keyring::subtexture_default().unwrap_or_else(|_| {
            let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
            tessera::Keyring::subtexture_in_home(&home)
        }),
        other => anyhow::bail!("identity = {other:?}: expected \"subtexture\" or \"off\""),
    };
    eprintln!("punctumd: identity {}", keyring.provider_name());

    let app = Arc::new(punctum::http::App {
        stores,
        pan,
        index,
        keyring,
        started: punctum::store::now(),
        pan_url: cfg.pan_url,
        port: cfg.port,
        telemetry: punctum::http::Telemetry2h::new(),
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
            .timeout(std::time::Duration::from_secs(5))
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
            .get("name")
            .or_else(|| item.get("squaddie"))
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
