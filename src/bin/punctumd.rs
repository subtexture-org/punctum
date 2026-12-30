//! `punctumd` — the Punctum daemon (port `7404`).
//! Discovers stores from Syrinx `GET /squad` unioned with `stores.toml` and Pan's
//! store configuration, opens each store's `.punctum/_ignore/` Oxigraph + `.nq`
//! ledger, connects to `pand` over HTTP, and serves `:7404`.

use punctum::config::CliOverrides;
use punctum::service_token::ServiceToken;
use punctum::vectors::{discover_pan_stores_from_config, PanClient, PanStoreDir};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

fn parse_cli_args() -> anyhow::Result<CliOverrides> {
    let mut cli = CliOverrides::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--port requires a port number"))?;
                cli.port = Some(raw.parse()?);
            }
            "--pan-url" => {
                cli.pan_url = Some(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--pan-url requires a URL"))?,
                );
            }
            "--iris-url" => {
                cli.iris_url = Some(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--iris-url requires a URL"))?,
                );
            }
            "--syrinx-url" => {
                cli.syrinx_url = Some(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--syrinx-url requires a URL"))?,
                );
            }
            "--config" => {
                cli.config_file = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--config requires a file path"))?,
                ));
            }
            other => anyhow::bail!(
                "unknown argument {other:?}; usage: punctumd [--config <path>] [--port <u16>] [--pan-url <url>] [--iris-url <url>] [--syrinx-url <url>]"
            ),
        }
    }
    Ok(cli)
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("punctumd: {e:#}");
        std::process::exit(1);
    }
}

async fn run() -> anyhow::Result<()> {
    let cli = parse_cli_args()?;
    let cfg = punctum::config::load_with_cli(&cli)?;
    let service_token = Arc::new(ServiceToken::punctumd());
    let index = punctum::query_index().map_err(anyhow::Error::msg)?;
    let (properties, classes) = index.len();
    eprintln!(
        "punctumd {} (pid {}): query index built: {properties} properties and {classes} classes",
        env!("CARGO_PKG_VERSION"),
        std::process::id()
    );

    let mut seen_slugs: HashSet<String> = HashSet::new();
    let mut all_dirs: Vec<PanStoreDir> = Vec::new();

    if let Ok(squad) = squad_entries(&cfg.syrinx_url, &service_token).await {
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

    let judges_dir = punctum::state_dir().join("judges");
    let mut store_roots: HashMap<(String, String), PathBuf> = HashMap::new();
    let mut stores = Vec::new();
    for dir in &all_dirs {
        match punctum::store::PunctumStore::open(&dir.org, &dir.store, &dir.root) {
            Ok(s) => {
                store_roots.insert((dir.org.clone(), dir.store.clone()), dir.root.clone());
                stores.push(Arc::new(s));
                // Discover existing `<squaddie>-on-<substrate>` judge profiles inside `.punctum/_ignore/substrates/`.
                let sub_root = dir.root.join(".punctum/_ignore/substrates");
                if let Ok(entries) = std::fs::read_dir(&sub_root) {
                    for entry in entries.flatten() {
                        if !entry.path().is_dir() {
                            continue;
                        }
                        let Some(sub_name) = entry.file_name().to_str().map(String::from) else {
                            continue;
                        };
                        let full_name = format!("{}-on-{sub_name}", dir.store);
                        if punctum::store::parse_substrate_store_name(&full_name).is_none() {
                            continue;
                        }
                        match punctum::store::PunctumStore::open_substrate(
                            &dir.org,
                            &full_name,
                            &dir.store,
                            &dir.root,
                            entry.path(),
                        ) {
                            Ok(ss) => stores.push(Arc::new(ss)),
                            Err(e) => eprintln!(
                                "punctumd: {}/{full_name} not opened: {e:#}",
                                dir.org
                            ),
                        }
                    }
                }
            }
            Err(e) => eprintln!(
                "punctumd: {} ({}) not opened: {e:#}",
                dir.slug(),
                dir.root.display()
            ),
        }
    }
    // Discover existing standalone judges under `judges_dir/<org>/<store>/` and custom-rooted
    // entries persisted in `judges_dir/stores.json`.
    let mut mounted_keys: std::collections::HashSet<(String, String)> = stores
        .iter()
        .map(|s| (s.org.clone(), s.name.clone()))
        .collect();
    for reg in punctum::store::load_registered_judges(&judges_dir) {
        if !punctum::store::is_safe_slug(&reg.org) || !punctum::store::is_safe_slug(&reg.store) {
            continue;
        }
        if !mounted_keys.insert((reg.org.clone(), reg.store.clone())) {
            continue;
        }
        match punctum::store::PunctumStore::open_substrate(
            &reg.org,
            &reg.store,
            &reg.store,
            &reg.root,
            reg.root.clone(),
        ) {
            Ok(js) => stores.push(Arc::new(js)),
            Err(e) => eprintln!("punctumd: {}/{} not opened: {e:#}", reg.org, reg.store),
        }
    }
    if let Ok(orgs) = std::fs::read_dir(&judges_dir) {
        for org_entry in orgs.flatten() {
            if !org_entry.path().is_dir() {
                continue;
            }
            let Some(org_name) = org_entry.file_name().to_str().map(String::from) else {
                continue;
            };
            if !punctum::store::is_safe_slug(&org_name) {
                continue;
            }
            if let Ok(judges) = std::fs::read_dir(org_entry.path()) {
                for j_entry in judges.flatten() {
                    if !j_entry.path().is_dir() {
                        continue;
                    }
                    let Some(j_name) = j_entry.file_name().to_str().map(String::from) else {
                        continue;
                    };
                    if !punctum::store::is_safe_slug(&j_name) {
                        continue;
                    }
                    if !mounted_keys.insert((org_name.clone(), j_name.clone())) {
                        continue;
                    }
                    let data_dir = j_entry.path();
                    match punctum::store::PunctumStore::open_substrate(
                        &org_name,
                        &j_name,
                        &j_name,
                        &data_dir,
                        data_dir.clone(),
                    ) {
                        Ok(js) => stores.push(Arc::new(js)),
                        Err(e) => eprintln!("punctumd: {org_name}/{j_name} not opened: {e:#}"),
                    }
                }
            }
        }
    }
    if stores.is_empty() {
        anyhow::bail!("no store opened from Syrinx or ~/.config/pan/config.yml");
    }

    // Zero local vector matrix: all vectors live in `pand` and are accessed on demand
    // via `POST /pan/{org}/{store}/vectors` and `POST /pan/{org}/{store}/score`.
    let pan = Arc::new(
        PanClient::new(&cfg.pan_url, cfg.embeddings.clone())
            .with_iris_url(&cfg.iris_url)
            .with_consensus(cfg.consensus.clone())
            .with_service_token(Arc::clone(&service_token)),
    );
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
                    let cached_scores = st.scores.read().map(|m| m.len()).unwrap_or(0);
                    if cached_scores == 0 {
                        if let Err(e) = st.retrain_via_pan(&pan_bg) {
                            eprintln!(
                                "punctumd: startup retrain for {} failed: {e:#}",
                                st.store_slug()
                            );
                        }
                    } else if let Err(e) = st.ensure_probes_for_axis(&pan_bg, "punctum") {
                        eprintln!(
                            "punctumd: startup probe fit for {} failed: {e:#}",
                            st.store_slug()
                        );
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
    let auth_mode = punctum::http::AuthModeCache::from_env();
    eprintln!(
        "punctumd: identity {}, auth_mode {}",
        keyring.provider_name(),
        auth_mode.current().as_str()
    );

    let krea2_bridge_path = punctum::krea2_bridge_file();
    let loaded_bridge = match punctum::compass::Krea2CompassBridge::load_from_path(&krea2_bridge_path) {
        Ok(Some(b)) => {
            eprintln!(
                "punctumd: loaded Krea2 compass bridge {} ({} taps, source {})",
                b.bridge_digest,
                b.taps.len(),
                b.source_store
            );
            Some(Arc::new(b))
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!(
                "punctumd: ignoring unreadable Krea2 bridge at {}: {e}",
                krea2_bridge_path.display()
            );
            None
        }
    };

    let dit_bridge_path = punctum::dit_bridge_file();
    let loaded_dit_bridge =
        match punctum::compass::Krea2CompassBridge::load_from_path(&dit_bridge_path) {
            Ok(Some(b)) => {
                eprintln!(
                    "punctumd: loaded Krea2 DiT S_vis shell bridge {} ({} blocks, source {})",
                    b.bridge_digest,
                    b.taps.len(),
                    b.source_store
                );
                Some(Arc::new(b))
            }
            Ok(None) => None,
            Err(e) => {
                eprintln!(
                    "punctumd: ignoring unreadable DiT shell bridge at {}: {e}",
                    dit_bridge_path.display()
                );
                None
            }
        };

    let text_bridge_path = punctum::text_bridge_file();
    let loaded_text_bridge = match punctum::compass::Krea2CompassBridge::load_from_path(&text_bridge_path) {
        Ok(Some(b)) => {
            eprintln!(
                "punctumd: loaded Text compass bridge {} ({} taps, source {})",
                b.bridge_digest,
                b.taps.len(),
                b.source_store
            );
            Some(Arc::new(b))
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!(
                "punctumd: ignoring unreadable Text bridge at {}: {e}",
                text_bridge_path.display()
            );
            None
        }
    };

    let rerank_bridge_path = punctum::rerank_bridge_file();
    let loaded_rerank_bridge =
        match punctum::compass::Krea2CompassBridge::load_from_path(&rerank_bridge_path) {
            Ok(Some(b)) => {
                eprintln!(
                    "punctumd: loaded Rerank compass bridge {} ({} taps, source {})",
                    b.bridge_digest,
                    b.taps.len(),
                    b.source_store
                );
                Some(Arc::new(b))
            }
            Ok(None) => None,
            Err(e) => {
                eprintln!(
                    "punctumd: ignoring unreadable Rerank bridge at {}: {e}",
                    rerank_bridge_path.display()
                );
                None
            }
        };

    let app = Arc::new(punctum::http::App {
        stores: RwLock::new(stores),
        store_roots,
        judges_dir,
        pan,
        index,
        keyring,
        auth_mode,
        started: punctum::store::now(),
        pan_url: cfg.pan_url,
        port: cfg.port,
        telemetry: punctum::http::Telemetry2h::new(),
        krea2_bridge: RwLock::new(loaded_bridge),
        krea2_bridge_path,
        dit_bridge: RwLock::new(loaded_dit_bridge),
        dit_bridge_path,
        text_bridge: RwLock::new(loaded_text_bridge),
        text_bridge_path,
        rerank_bridge: RwLock::new(loaded_rerank_bridge),
        rerank_bridge_path,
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

async fn squad_entries(
    syrinx: &str,
    service_token: &Arc<ServiceToken>,
) -> anyhow::Result<Vec<(String, String, PathBuf)>> {
    let url = format!("{}/squad", syrinx.trim_end_matches('/'));
    let st = Arc::clone(service_token);
    let v: serde_json::Value = tokio::task::spawn_blocking(move || -> anyhow::Result<serde_json::Value> {
        let client = reqwest::blocking::Client::new();
        let token = st.get();
        let mut req = client.get(&url).timeout(std::time::Duration::from_secs(5));
        if let Some(ref tok) = token {
            req = req.bearer_auth(tok);
        }
        let mut resp = req.send()?;
        if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
            if let Some(fresh) = st.refresh_on_401(token.as_deref()) {
                resp = client
                    .get(&url)
                    .timeout(std::time::Duration::from_secs(5))
                    .bearer_auth(&fresh)
                    .send()?;
            }
        }
        let body = resp.error_for_status()?.json()?;
        Ok(body)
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
