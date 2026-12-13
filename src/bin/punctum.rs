//! `punctum` — command-line control (`punctum start | stop | status`),
//! matching `horae`'s lifecycle conventions.

use std::fs;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};

fn running_pid() -> Option<u32> {
    let pid: u32 = fs::read_to_string(punctum::pid_file()).ok()?.trim().parse().ok()?;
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
        std::thread::sleep(std::time::Duration::from_millis(100));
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
        Some(pid) => println!("punctumd running (pid {pid}), log at {}", punctum::log_file().display()),
        None => println!("punctumd is not running"),
    }
    Ok(())
}

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let result = match cmd.as_str() {
        "start" => start(),
        "stop" => stop(),
        "status" => status(),
        _ => {
            eprintln!("usage: punctum start | stop | status");
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("punctum: {e}");
        std::process::exit(1);
    }
}
