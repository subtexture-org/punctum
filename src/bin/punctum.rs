//! `punctum` — CLI for daemon lifecycle (`start | stop | status`) and
//! sovereign A/B preference sittings (`next | pick | axes`).
//!
//! Every A/B sitting records to a substrate-qualified judge store
//! (`<org>/<squaddie>-on-<substrate>` via `--substrate <name>`, or an explicit
//! `--judge <org/base-on-substrate>` for unembodied base-model controls),
//! sampling straight 2-up duels across the whole Pan corpus by default.

use image::imageops::FilterType;
use image::{GenericImageView, Rgb, RgbImage};
use punctum::config::CliOverrides;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const TARGET_HEIGHT: u32 = 512;
const HEADER_HEIGHT: u32 = 38;
const DIVIDER_WIDTH: u32 = 16;
const BORDER_PAD: u32 = 10;
const RECENT_CAP: usize = 60;

fn running_pid() -> Option<u32> {
    let pid: u32 = fs::read_to_string(punctum::pid_file())
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let alive = Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    alive.then_some(pid)
}

fn start() -> Result<(), String> {
    if let Some(pid) = running_pid() {
        println!("punctumd already running (pid {pid})");
        return Ok(());
    }
    fs::create_dir_all(punctum::state_dir()).map_err(|e| e.to_string())?;
    let log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(punctum::log_file())
        .map_err(|e| e.to_string())?;
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let daemon = me.with_file_name("punctumd");
    let mut cmd = Command::new(&daemon);
    cmd.stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    #[cfg(unix)]
    cmd.process_group(0);
    let child = cmd
        .spawn()
        .map_err(|e| format!("could not start {}: {e}", daemon.display()))?;
    fs::write(punctum::pid_file(), child.id().to_string()).map_err(|e| e.to_string())?;
    println!(
        "punctumd started (pid {}), log at {}",
        child.id(),
        punctum::log_file().display()
    );
    Ok(())
}

fn stop() -> Result<(), String> {
    let Some(pid) = running_pid() else {
        println!("punctumd is not running");
        let _ = fs::remove_file(punctum::pid_file());
        return Ok(());
    };
    Command::new("kill")
        .arg(pid.to_string())
        .status()
        .map_err(|e| e.to_string())?;
    for _ in 0..50 {
        if running_pid().is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if running_pid().is_some() {
        Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status()
            .map_err(|e| e.to_string())?;
    }
    let _ = fs::remove_file(punctum::pid_file());
    println!("punctumd stopped (pid {pid})");
    Ok(())
}

fn status() -> Result<(), String> {
    match running_pid() {
        Some(pid) => println!(
            "punctumd running (pid {pid}), log at {}",
            punctum::log_file().display()
        ),
        None => println!("punctumd is not running"),
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
struct JudgeOpts {
    substrate: Option<String>,
    judge: Option<String>,
    axis: String,
    pan_store: Option<String>,
    set_id: Option<String>,
    owner: bool,
    out: Option<PathBuf>,
    flag: Option<String>,
    json: bool,
}

fn parse_judge_opts(args: &[String]) -> Result<(JudgeOpts, Vec<String>), String> {
    let mut opts = JudgeOpts {
        axis: "punctum".to_string(),
        ..Default::default()
    };
    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--substrate" | "-s" => {
                i += 1;
                opts.substrate = Some(
                    args.get(i)
                        .ok_or("--substrate requires a model/substrate slug")?
                        .trim()
                        .to_ascii_lowercase(),
                );
            }
            "--judge" | "-j" => {
                i += 1;
                opts.judge = Some(
                    args.get(i)
                        .ok_or("--judge requires <org/store>")?
                        .trim()
                        .to_string(),
                );
            }
            "--axis" | "-a" => {
                i += 1;
                opts.axis = args
                    .get(i)
                    .ok_or("--axis requires an axis slug")?
                    .trim()
                    .to_ascii_lowercase();
            }
            "--pan-store" => {
                i += 1;
                opts.pan_store = Some(
                    args.get(i)
                        .ok_or("--pan-store requires <org/store>")?
                        .trim()
                        .to_string(),
                );
            }
            "--set" => {
                i += 1;
                opts.set_id = Some(
                    args.get(i)
                        .ok_or("--set requires a set id")?
                        .trim()
                        .to_string(),
                );
            }
            "--out" | "-o" => {
                i += 1;
                opts.out = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires a file path")?,
                ));
            }
            "--flag" => {
                i += 1;
                opts.flag = Some(
                    args.get(i)
                        .ok_or("--flag requires a short note")?
                        .trim()
                        .to_string(),
                );
            }
            "--owner" => opts.owner = true,
            "--json" => opts.json = true,
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag: {flag}"));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    Ok((opts, positional))
}

fn find_repo_identity() -> Option<(String, String)> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let candidate = dir.join(".lex/repo.yml");
        if candidate.exists() {
            let text = fs::read_to_string(&candidate).ok()?;
            let yml: serde_yaml::Value = serde_yaml::from_str(&text).ok()?;
            let org = yml
                .get("squad")
                .or_else(|| yml.get("org"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| {
                    dir.parent()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .map(String::from)
                })?;
            let name = yml
                .get("username")
                .or_else(|| yml.get("squaddie"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| dir.file_name().and_then(|n| n.to_str()).map(String::from))
                .or_else(|| {
                    yml.get("name")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                })?;
            return Some((org, name));
        }
        if !dir.pop() {
            return None;
        }
    }
}

fn resolve_judge(opts: &JudgeOpts) -> Result<(String, String), String> {
    if let Some(ref j) = opts.judge {
        let (org, store) = j
            .split_once('/')
            .ok_or_else(|| format!("--judge must be <org/store>, got {j:?}"))?;
        if org.is_empty() || store.is_empty() {
            return Err(format!("--judge must be <org/store>, got {j:?}"));
        }
        return Ok((org.to_string(), store.to_string()));
    }
    let Some(ref substrate) = opts.substrate else {
        return Err(
            "specify --substrate <model> (records as <squaddie>-on-<model>) or --judge <org/base-on-model>"
                .to_string(),
        );
    };
    let (org, soul) = find_repo_identity().ok_or(
        "could not find .lex/repo.yml in this directory or its parents; pass --judge <org/squaddie-on-substrate>",
    )?;
    let full = format!("{soul}-on-{substrate}");
    if punctum::store::parse_substrate_store_name(&full).is_none() {
        return Err(format!(
            "invalid substrate slug {substrate:?}; use lowercase letters, digits, '-', '_' or '.'"
        ));
    }
    Ok((org, full))
}

fn obtain_token(owner: bool) -> Result<String, String> {
    if !owner {
        if let Ok(tok) = std::env::var("SUBTEXTURE_TOKEN") {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_string());
            }
        }
    }
    let mut cmd = Command::new("git");
    cmd.args(["lex", "identity", "token"]);
    if owner {
        cmd.arg("--owner");
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run `git lex identity token`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "`git lex identity token{}` failed: {}",
            if owner { " --owner" } else { "" },
            stderr.trim()
        ));
    }
    let tok = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if tok.is_empty() {
        return Err("`git lex identity token` returned an empty token".to_string());
    }
    Ok(tok)
}

fn sanitize_slug(org: &str, store: &str) -> String {
    format!("{org}_{store}")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ActiveCandidate {
    image_id: String,
    media_id: String,
    slot_index: usize,
    #[serde(default)]
    prior_score: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ActiveDuel {
    org: String,
    judge: String,
    axis: String,
    axis_title: String,
    axis_prompt: String,
    #[serde(default)]
    sampling_strategy: Option<String>,
    candidates: Vec<ActiveCandidate>,
    started_at_ms: i64,
    image_path: String,
}

fn active_duel_path(org: &str, judge: &str) -> PathBuf {
    punctum::state_dir().join(format!("active-duel-{}.json", sanitize_slug(org, judge)))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferedSlate {
    #[serde(default)]
    sampling_strategy: Option<String>,
    candidates: Vec<ActiveCandidate>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SlateBuffer {
    axis: String,
    #[serde(default)]
    pan_store: Option<String>,
    #[serde(default)]
    set_id: Option<String>,
    slates: VecDeque<BufferedSlate>,
}

fn queue_buffer_path(org: &str, judge: &str) -> PathBuf {
    punctum::state_dir().join(format!("queue-{}.json", sanitize_slug(org, judge)))
}

fn load_queue_buffer(org: &str, judge: &str) -> Option<SlateBuffer> {
    let text = fs::read_to_string(queue_buffer_path(org, judge)).ok()?;
    serde_json::from_str(&text).ok()
}

fn save_queue_buffer(org: &str, judge: &str, buf: &SlateBuffer) {
    let _ = fs::create_dir_all(punctum::state_dir());
    if let Ok(text) = serde_json::to_string_pretty(buf) {
        let _ = fs::write(queue_buffer_path(org, judge), text);
    }
}

fn recent_ids_path(org: &str, judge: &str) -> PathBuf {
    punctum::state_dir().join(format!("recent-{}.json", sanitize_slug(org, judge)))
}

fn load_recent(org: &str, judge: &str) -> VecDeque<String> {
    let p = recent_ids_path(org, judge);
    fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str::<VecDeque<String>>(&s).ok())
        .unwrap_or_default()
}

fn save_recent(org: &str, judge: &str, ids: &VecDeque<String>) {
    let _ = fs::create_dir_all(punctum::state_dir());
    if let Ok(text) = serde_json::to_string_pretty(ids) {
        let _ = fs::write(recent_ids_path(org, judge), text);
    }
}

/// 5x7 crisp bitmap font for the two labels `A` and `B`.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [
            0b01110,
            0b10001,
            0b10001,
            0b11111,
            0b10001,
            0b10001,
            0b10001,
        ],
        'B' => [
            0b11110,
            0b10001,
            0b10001,
            0b11110,
            0b10001,
            0b10001,
            0b11110,
        ],
        _ => [0; 7],
    }
}

fn draw_glyph(canvas: &mut RgbImage, ch: char, cx: u32, top_y: u32, scale: u32, color: Rgb<u8>) {
    let rows = glyph_5x7(ch);
    let glyph_w = 5 * scale;
    let start_x = cx.saturating_sub(glyph_w / 2);
    for (r, bits) in rows.iter().enumerate() {
        for c in 0..5u32 {
            if (bits >> (4 - c)) & 1 == 1 {
                for dy in 0..scale {
                    for dx in 0..scale {
                        let px = start_x + c * scale + dx;
                        let py = top_y + (r as u32) * scale + dy;
                        if px < canvas.width() && py < canvas.height() {
                            canvas.put_pixel(px, py, color);
                        }
                    }
                }
            }
        }
    }
}

fn stitch_side_by_side(bytes_a: &[u8], bytes_b: &[u8], out_path: &Path) -> Result<(), String> {
    let img_a = image::load_from_memory(bytes_a)
        .map_err(|e| format!("failed to decode candidate A image: {e}"))?;
    let img_b = image::load_from_memory(bytes_b)
        .map_err(|e| format!("failed to decode candidate B image: {e}"))?;

    let resize_to_h = |im: image::DynamicImage| -> RgbImage {
        let (w, h) = im.dimensions();
        let new_w = (((w as f64) * (TARGET_HEIGHT as f64) / (h.max(1) as f64)).round() as u32)
            .clamp(64, 1024);
        im.resize_exact(new_w, TARGET_HEIGHT, FilterType::Lanczos3)
            .to_rgb8()
    };

    let ra = resize_to_h(img_a);
    let rb = resize_to_h(img_b);
    let total_w = BORDER_PAD + ra.width() + DIVIDER_WIDTH + rb.width() + BORDER_PAD;
    let total_h = HEADER_HEIGHT + TARGET_HEIGHT + BORDER_PAD;

    let bg = Rgb([24, 24, 27]);
    let fg = Rgb([244, 244, 245]);
    let mut canvas = RgbImage::from_pixel(total_w, total_h, bg);

    let ax0 = BORDER_PAD;
    let bx0 = BORDER_PAD + ra.width() + DIVIDER_WIDTH;
    image::imageops::overlay(&mut canvas, &ra, ax0 as i64, HEADER_HEIGHT as i64);
    image::imageops::overlay(&mut canvas, &rb, bx0 as i64, HEADER_HEIGHT as i64);

    draw_glyph(&mut canvas, 'A', ax0 + ra.width() / 2, 8, 3, fg);
    draw_glyph(&mut canvas, 'B', bx0 + rb.width() / 2, 8, 3, fg);

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    canvas
        .save(out_path)
        .map_err(|e| format!("failed to write stitched duel PNG {}: {e}", out_path.display()))?;
    Ok(())
}

fn fetch_thumbnail(
    client: &reqwest::blocking::Client,
    pan_url: &str,
    media_id: &str,
    image_iri: &str,
    token: &str,
) -> Result<Vec<u8>, String> {
    let base = pan_url.trim_end_matches('/');
    let store_q = punctum::vectors::parse_pan_image_iri(image_iri)
        .map(|(org, st, _)| format!("&store={org}/{st}"))
        .unwrap_or_default();
    let store_q_only = punctum::vectors::parse_pan_image_iri(image_iri)
        .map(|(org, st, _)| format!("?store={org}/{st}"))
        .unwrap_or_default();
    let thumb_url = format!("{base}/pan/media/{media_id}?thumbnail=true{store_q}");
    let resp = client
        .get(&thumb_url)
        .bearer_auth(token)
        .send()
        .map_err(|e| format!("Pan media fetch failed for {media_id}: {e}"))?;
    if resp.status().is_success() {
        return resp
            .bytes()
            .map(|b| b.to_vec())
            .map_err(|e| format!("failed reading media bytes for {media_id}: {e}"));
    }
    // Fallback to full media if thumbnail isn't ready yet.
    let full_url = format!("{base}/pan/media/{media_id}{store_q_only}");
    let resp2 = client
        .get(&full_url)
        .bearer_auth(token)
        .send()
        .map_err(|e| format!("Pan fallback media fetch failed for {media_id}: {e}"))?;
    if !resp2.status().is_success() {
        return Err(format!(
            "Pan refused media {media_id} with HTTP {}",
            resp2.status()
        ));
    }
    resp2
        .bytes()
        .map(|b| b.to_vec())
        .map_err(|e| format!("failed reading fallback media bytes for {media_id}: {e}"))
}

fn cmd_axes(args: &[String]) -> Result<(), String> {
    let (opts, _) = parse_judge_opts(args)?;
    let (org, judge) = resolve_judge(&opts)?;
    let token = obtain_token(opts.owner)?;
    let cfg = punctum::config::load_with_cli(&CliOverrides::default()).map_err(|e| e.to_string())?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let url = format!("http://127.0.0.1:{}/punctum/{org}/{judge}/axes", cfg.port);
    let resp = client
        .get(&url)
        .bearer_auth(&token)
        .send()
        .map_err(|e| format!("punctumd request failed: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().unwrap_or_default();
        return Err(format!("GET {url} returned {code}: {body}"));
    }
    let val: Value = resp.json().map_err(|e| e.to_string())?;
    if opts.json {
        println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
        return Ok(());
    }
    println!("Judge: {org}/{judge}");
    if let Some(axes) = val.get("axes").and_then(|v| v.as_array()) {
        for ax in axes {
            let slug = ax.get("slug").and_then(|v| v.as_str()).unwrap_or("?");
            let title = ax.get("title").and_then(|v| v.as_str()).unwrap_or(slug);
            let prompt = ax.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            let trials = ax.get("trials").and_then(|v| v.as_u64()).unwrap_or(0);
            let cv = ax
                .get("cvAccuracy")
                .and_then(|v| v.as_f64())
                .map(|c| format!("  cv={:.1}%", c * 100.0))
                .unwrap_or_default();
            println!("  {slug:<20} {trials:>5} trials{cv}  — {title}: {prompt}");
        }
    }
    Ok(())
}

fn cmd_next(args: &[String]) -> Result<(), String> {
    let (opts, _) = parse_judge_opts(args)?;
    let (org, judge) = resolve_judge(&opts)?;
    let token = obtain_token(opts.owner)?;
    let cfg = punctum::config::load_with_cli(&CliOverrides::default()).map_err(|e| e.to_string())?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;
    let punctum_base = format!("http://127.0.0.1:{}", cfg.port);

    // Fetch axis metadata so we show the exact question (and auto-provision the judge store on first run).
    let axes_url = format!("{punctum_base}/punctum/{org}/{judge}/axes");
    let axes_resp = client
        .get(&axes_url)
        .bearer_auth(&token)
        .send()
        .map_err(|e| format!("punctumd /axes failed: {e}"))?;
    if !axes_resp.status().is_success() {
        let code = axes_resp.status();
        let body = axes_resp.text().unwrap_or_default();
        return Err(format!("GET {axes_url} returned {code}: {body}"));
    }
    let axes_val: Value = axes_resp.json().map_err(|e| e.to_string())?;
    let axis_obj = axes_val
        .get("axes")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            arr.iter()
                .find(|a| a.get("slug").and_then(|s| s.as_str()) == Some(opts.axis.as_str()))
        })
        .ok_or_else(|| format!("unknown axis {:?}", opts.axis))?;
    let axis_title = axis_obj
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or(&opts.axis)
        .to_string();
    let axis_prompt = axis_obj
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    // Pop from MMR-diversified local 10-slate buffer when it matches axis/scope; otherwise refill.
    let mut buf = load_queue_buffer(&org, &judge).filter(|b| {
        b.axis == opts.axis && b.pan_store == opts.pan_store && b.set_id == opts.set_id
    });
    let next_slate = buf.as_mut().and_then(|b| b.slates.pop_front());
    let chosen_slate = if let Some(s) = next_slate {
        if let Some(ref b) = buf {
            save_queue_buffer(&org, &judge, b);
        }
        s
    } else {
        let recent = load_recent(&org, &judge);
        let mut query: Vec<(String, String)> = vec![
            ("format".into(), "duel".into()),
            ("limit".into(), "10".into()),
            ("axis".into(), opts.axis.clone()),
        ];
        if let Some(ref ps) = opts.pan_store {
            query.push(("panStore".into(), ps.clone()));
        }
        if let Some(ref set_id) = opts.set_id {
            query.push(("setId".into(), set_id.clone()));
        }
        if !recent.is_empty() {
            let joined: Vec<&str> = recent.iter().map(String::as_str).collect();
            query.push(("excludeIds".into(), joined.join(",")));
        }

        let q_url = format!("{punctum_base}/punctum/{org}/{judge}/queue");
        let q_resp = client
            .get(&q_url)
            .query(&query)
            .bearer_auth(&token)
            .send()
            .map_err(|e| format!("punctumd /queue failed: {e}"))?;
        if !q_resp.status().is_success() {
            let code = q_resp.status();
            let body = q_resp.text().unwrap_or_default();
            return Err(format!("GET {q_url} returned {code}: {body}"));
        }
        let q_val: Value = q_resp.json().map_err(|e| e.to_string())?;
        let slates_arr = q_val
            .get("slates")
            .and_then(|v| v.as_array())
            .ok_or("punctumd returned no duel slates")?;
        let mut parsed: VecDeque<BufferedSlate> = VecDeque::new();
        for slate in slates_arr {
            let Some(cands_arr) = slate.get("candidates").and_then(|v| v.as_array()) else {
                continue;
            };
            if cands_arr.len() < 2 {
                continue;
            }
            let mut candidates = Vec::with_capacity(2);
            let mut ok = true;
            for (idx, c) in cands_arr.iter().take(2).enumerate() {
                let Some(image_id) = c.get("imageId").and_then(|v| v.as_str()) else {
                    ok = false;
                    break;
                };
                let media_id = image_id
                    .trim_end_matches('/')
                    .rsplit('/')
                    .next()
                    .unwrap_or(image_id)
                    .to_string();
                let slot_index = c
                    .get("slotIndex")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or(idx);
                let prior_score = c.get("priorScore").and_then(|v| v.as_f64());
                candidates.push(ActiveCandidate {
                    image_id: image_id.to_string(),
                    media_id,
                    slot_index,
                    prior_score,
                });
            }
            if ok && candidates.len() == 2 {
                parsed.push_back(BufferedSlate {
                    sampling_strategy: slate
                        .get("samplingStrategy")
                        .and_then(|v| v.as_str())
                        .map(String::from),
                    candidates,
                });
            }
        }
        let first = parsed
            .pop_front()
            .ok_or("punctumd returned no valid 2-up duel slates")?;
        save_queue_buffer(
            &org,
            &judge,
            &SlateBuffer {
                axis: opts.axis.clone(),
                pan_store: opts.pan_store.clone(),
                set_id: opts.set_id.clone(),
                slates: parsed,
            },
        );
        first
    };
    let candidates = chosen_slate.candidates;

    let bytes_a = fetch_thumbnail(
        &client,
        &cfg.pan_url,
        &candidates[0].media_id,
        &candidates[0].image_id,
        &token,
    )?;
    let bytes_b = fetch_thumbnail(
        &client,
        &cfg.pan_url,
        &candidates[1].media_id,
        &candidates[1].image_id,
        &token,
    )?;

    let out_path = opts.out.unwrap_or_else(|| {
        punctum::state_dir().join(format!("duel-{}.png", sanitize_slug(&org, &judge)))
    });
    stitch_side_by_side(&bytes_a, &bytes_b, &out_path)?;

    let active = ActiveDuel {
        org: org.clone(),
        judge: judge.clone(),
        axis: opts.axis.clone(),
        axis_title: axis_title.clone(),
        axis_prompt: axis_prompt.clone(),
        sampling_strategy: chosen_slate.sampling_strategy,
        candidates,
        started_at_ms: now_epoch_ms(),
        image_path: out_path.display().to_string(),
    };
    fs::create_dir_all(punctum::state_dir()).map_err(|e| e.to_string())?;
    fs::write(
        active_duel_path(&org, &judge),
        serde_json::to_string_pretty(&active).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "judge": format!("{org}/{judge}"),
                "axis": active.axis,
                "title": active.axis_title,
                "prompt": active.axis_prompt,
                "imagePath": active.image_path,
            }))
            .unwrap_or_default()
        );
    } else {
        println!("Judge:  {org}/{judge}");
        println!("Axis:   {} — {}", active.axis_title, active.axis_prompt);
        println!("Image:  {}", active.image_path);
        let flag = if let Some(ref sub) = opts.substrate {
            format!("--substrate {sub}")
        } else {
            format!("--judge {org}/{judge}")
        };
        let owner_flag = if opts.owner { " --owner" } else { "" };
        println!("Pick:   punctum pick A|B|both|none|skip {flag}{owner_flag}");
    }
    Ok(())
}

fn cmd_pick(args: &[String]) -> Result<(), String> {
    let (opts, pos) = parse_judge_opts(args)?;
    let choice_raw = pos
        .first()
        .ok_or("usage: punctum pick <A|B|both|none|skip> (--substrate <model> | --judge <org/store>)")?
        .trim()
        .to_ascii_lowercase();
    let (org, judge) = resolve_judge(&opts)?;
    let active_path = active_duel_path(&org, &judge);
    let active_text = fs::read_to_string(&active_path).map_err(|_| {
        format!("no active duel for {org}/{judge}; run `punctum next` first")
    })?;
    let active: ActiveDuel = serde_json::from_str(&active_text).map_err(|e| e.to_string())?;

    let (outcome, winner_id, label) = match choice_raw.as_str() {
        "a" | "left" | "0" => (
            "selected",
            Some(active.candidates[0].image_id.clone()),
            "A",
        ),
        "b" | "right" | "1" => (
            "selected",
            Some(active.candidates[1].image_id.clone()),
            "B",
        ),
        "both" | "all" | "equal" | "up" => ("all", None, "both"),
        "none" | "neither" | "down" => ("none", None, "none"),
        "skip" | "skipped" => ("skipped", None, "skip"),
        other => {
            return Err(format!(
                "invalid choice {other:?}; expected A, B, both, none, or skip"
            ))
        }
    };

    let decision_ms = (now_epoch_ms() - active.started_at_ms).clamp(1, 3_600_000);
    let cands_json: Vec<Value> = active
        .candidates
        .iter()
        .map(|c| {
            let mut obj = json!({
                "imageId": c.image_id,
                "slotIndex": c.slot_index,
            });
            if let Some(ps) = c.prior_score {
                obj["priorScore"] = json!(ps);
            }
            obj
        })
        .collect();
    let mut body = json!({
        "axisId": active.axis,
        "trialFormat": "duel",
        "trialOutcome": outcome,
        "candidates": cands_json,
        "decisionMilliseconds": decision_ms,
    });
    if let Some(ref w) = winner_id {
        body["winnerId"] = json!(w);
    }
    if let Some(ref strat) = active.sampling_strategy {
        body["samplingStrategy"] = json!(strat);
    }

    let token = obtain_token(opts.owner)?;
    let cfg = punctum::config::load_with_cli(&CliOverrides::default()).map_err(|e| e.to_string())?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let url = format!("http://127.0.0.1:{}/punctum/{org}/{judge}/trials", cfg.port);
    let resp = client
        .post(&url)
        .bearer_auth(&token)
        .json(&body)
        .send()
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let text = resp.text().unwrap_or_default();
        return Err(format!("POST {url} returned {code}: {text}"));
    }
    let resp_val: Value = resp.json().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&active_path);

    if let Some(ref reason) = opts.flag {
        if !reason.is_empty() {
            let _ = fs::create_dir_all(punctum::state_dir());
            let flag_path = punctum::state_dir().join("review-flags.jsonl");
            let entry = json!({
                "timestamp": chrono::Utc::now().to_rfc3339(),
                "judge": format!("{org}/{judge}"),
                "axis": active.axis,
                "outcome": outcome,
                "reason": reason,
                "candidates": active.candidates.iter().map(|c| &c.image_id).collect::<Vec<_>>(),
            });
            if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&flag_path) {
                use std::io::Write;
                let _ = writeln!(f, "{}", entry);
            }
        }
    }

    let mut recent = load_recent(&org, &judge);
    for c in &active.candidates {
        recent.push_back(c.media_id.clone());
        while recent.len() > RECENT_CAP {
            recent.pop_front();
        }
    }
    save_recent(&org, &judge, &recent);

    if opts.json {
        println!("{}", serde_json::to_string_pretty(&resp_val).unwrap_or_default());
    } else {
        let trial_id = resp_val
            .get("trial")
            .and_then(|t| t.get("id"))
            .and_then(|v| v.as_str())
            .or_else(|| resp_val.get("id").and_then(|v| v.as_str()))
            .unwrap_or("saved");
        println!(
            "Recorded {label} on {} ({org}/{judge}, {decision_ms}ms) [{trial_id}]",
            active.axis
        );
    }
    Ok(())
}

fn cmd_store(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let mut owner = false;
    let mut json_out = false;
    let mut custom_path: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--owner" => owner = true,
            "--json" => json_out = true,
            "--path" => {
                i += 1;
                let p = rest.get(i).ok_or("--path requires a directory")?;
                custom_path = Some(PathBuf::from(p));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag for `punctum store`: {flag}"));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    let cfg = punctum::config::load_with_cli(&CliOverrides::default()).map_err(|e| e.to_string())?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let base = format!("http://127.0.0.1:{}", cfg.port);
    let token = obtain_token(owner).ok();

    match sub {
        "list" => {
            let mut req = client.get(format!("{base}/punctum/stores"));
            if let Some(ref t) = token {
                req = req.bearer_auth(t);
            }
            let resp = req
                .send()
                .map_err(|e| format!("punctumd /stores failed: {e}"))?;
            if !resp.status().is_success() {
                let code = resp.status();
                let body = resp.text().unwrap_or_default();
                return Err(format!("GET /punctum/stores returned {code}: {body}"));
            }
            let val: Value = resp.json().map_err(|e| e.to_string())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
                return Ok(());
            }
            if let Some(arr) = val.as_array() {
                for s in arr {
                    let org = s.get("org").and_then(|v| v.as_str()).unwrap_or("?");
                    let st = s.get("store").and_then(|v| v.as_str()).unwrap_or("?");
                    let trials = s
                        .get("as_of")
                        .and_then(|a| a.get("trials"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let folder = s.get("folder").and_then(|v| v.as_str()).unwrap_or("");
                    println!("{org}/{st:<34} {trials:>5} trials  {folder}");
                }
            }
            Ok(())
        }
        "add" => {
            let slug = positional
                .first()
                .ok_or("usage: punctum store add <org/store> [--path <DIR>] [--owner] [--json]")?;
            let (org, store) = slug
                .split_once('/')
                .ok_or_else(|| format!("expected <org/store>, got {slug:?}"))?;
            let mut body = json!({ "org": org, "store": store });
            if let Some(p) = custom_path {
                let abs = if p.is_absolute() {
                    p
                } else {
                    std::env::current_dir()
                        .map_err(|e| e.to_string())?
                        .join(p)
                };
                body["root"] = json!(abs);
            }
            let mut req = client.post(format!("{base}/punctum/stores")).json(&body);
            if let Some(ref tok) = token {
                req = req.bearer_auth(tok);
            }
            let resp = req
                .send()
                .map_err(|e| format!("POST /punctum/stores failed: {e}"))?;
            if !resp.status().is_success() {
                let code = resp.status();
                let txt = resp.text().unwrap_or_default();
                return Err(format!("POST /punctum/stores returned {code}: {txt}"));
            }
            let val: Value = resp.json().map_err(|e| e.to_string())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
            } else {
                let created = val.get("created").and_then(|v| v.as_bool()).unwrap_or(false);
                let folder = val.get("folder").and_then(|v| v.as_str()).unwrap_or("");
                println!(
                    "{} {org}/{store}  {folder}",
                    if created { "Added" } else { "Already mounted" }
                );
            }
            Ok(())
        }
        "remove" => {
            let slug = positional
                .first()
                .ok_or("usage: punctum store remove <org/store> [--owner] [--json]")?;
            let (org, store) = slug
                .split_once('/')
                .ok_or_else(|| format!("expected <org/store>, got {slug:?}"))?;
            let mut req = client.delete(format!("{base}/punctum/stores/{org}/{store}"));
            if let Some(ref tok) = token {
                req = req.bearer_auth(tok);
            }
            let resp = req
                .send()
                .map_err(|e| format!("DELETE /punctum/stores/{org}/{store} failed: {e}"))?;
            if !resp.status().is_success() {
                let code = resp.status();
                let txt = resp.text().unwrap_or_default();
                return Err(format!("DELETE /punctum/stores/{org}/{store} returned {code}: {txt}"));
            }
            let val: Value = resp.json().map_err(|e| e.to_string())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
            } else {
                let removed = val.get("removed").and_then(|v| v.as_bool()).unwrap_or(false);
                println!(
                    "{} {org}/{store}",
                    if removed { "Removed" } else { "Not mounted" }
                );
            }
            Ok(())
        }
        _ => Err(
            "usage: punctum store list [--json] | punctum store add <org/store> [--path <DIR>] [--owner] [--json] | punctum store remove <org/store> [--owner] [--json]".to_string(),
        ),
    }
}

fn print_usage() {
    eprintln!(
        "usage:\n  \
         punctum start | stop | status\n  \
         punctum store list [--json] | add <org/store> [--path <DIR>] [--owner] [--json] | remove <org/store> [--owner] [--json]\n  \
         punctum axes (--substrate <model> | --judge <org/store>) [--owner] [--json]\n  \
         punctum next (--substrate <model> | --judge <org/store>) [--axis <slug>] [--pan-store <org/store>] [--set <id>] [--owner] [--out <file>] [--json]\n  \
         punctum pick <A|B|both|none|skip> (--substrate <model> | --judge <org/store>) [--flag <note>] [--owner] [--json]"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let result = match cmd {
        "start" => start(),
        "stop" => stop(),
        "status" => status(),
        "store" => cmd_store(rest),
        "axes" => cmd_axes(rest),
        "next" => cmd_next(rest),
        "pick" => cmd_pick(rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        _ => {
            print_usage();
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("punctum: {e}");
        std::process::exit(1);
    }
}
