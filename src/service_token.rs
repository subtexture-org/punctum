//! Cached outbound service token (`git lex identity token --service punctumd`).
//!
//! Mints and caches a short-lived Subtexture service token in memory for 10 minutes,
//! refreshes at most once on an upstream `401 Unauthorized` response, and returns
//! `None` silently when no grant exists so `permissive` installations work unchanged.

use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Service identifier passed to `git lex identity token --service`.
pub const DEFAULT_SERVICE_NAME: &str = "punctumd";

/// In-memory service token cache lifetime (10 minutes).
pub const SERVICE_TOKEN_TTL: Duration = Duration::from_secs(600);

type TokenFetcher = Box<dyn Fn() -> Option<String> + Send + Sync>;

/// Thread-safe, bounded-TTL cache for `punctumd`'s outbound `Bearer` service token.
pub struct ServiceToken {
    ttl: Duration,
    fetcher: TokenFetcher,
    cache: Mutex<Option<(Instant, Option<String>)>>,
}

impl ServiceToken {
    /// Create a service token cache invoking `git lex identity token --service punctumd`.
    pub fn punctumd() -> Self {
        Self::for_service(DEFAULT_SERVICE_NAME)
    }

    /// Create a service token cache invoking `git lex identity token --service <service>`.
    pub fn for_service(service: impl Into<String>) -> Self {
        let service = service.into();
        Self::with_fetcher(SERVICE_TOKEN_TTL, move || {
            fetch_git_lex_service_token(&service)
        })
    }

    /// Create an inert token source that always returns `None` without spawning subprocesses.
    pub fn none() -> Self {
        Self::with_fetcher(SERVICE_TOKEN_TTL, || None)
    }

    /// Construct a service token cache with a custom TTL and mint closure.
    pub fn with_fetcher(
        ttl: Duration,
        fetcher: impl Fn() -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            ttl,
            fetcher: Box::new(fetcher),
            cache: Mutex::new(None),
        }
    }

    /// Return the active cached service token, minting one if the cache is empty or expired.
    pub fn get(&self) -> Option<String> {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, ref cached)) = *guard {
            if at.elapsed() < self.ttl {
                return cached.clone();
            }
        }
        let fresh = (self.fetcher)();
        *guard = Some((Instant::now(), fresh.clone()));
        fresh
    }

    /// Refresh the cached token once after an upstream `401 Unauthorized` response.
    ///
    /// If another caller already refreshed the cached value away from `rejected_token`,
    /// returns that newer token without invoking the mint command a second time.
    /// Returns `None` if no grant exists or if the newly minted token matches `rejected_token`.
    pub fn refresh_on_401(&self, rejected_token: Option<&str>) -> Option<String> {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, Some(ref current))) = *guard {
            if at.elapsed() < self.ttl && Some(current.as_str()) != rejected_token {
                return Some(current.clone());
            }
        }
        let fresh = (self.fetcher)();
        *guard = Some((Instant::now(), fresh.clone()));
        fresh.filter(|tok| Some(tok.as_str()) != rejected_token)
    }
}

fn fetch_git_lex_service_token(service: &str) -> Option<String> {
    let output = Command::new("git")
        .args(["lex", "identity", "token", "--service", service])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let token = String::from_utf8(output.stdout).ok()?.trim().to_string();
    if token.is_empty() || token.chars().any(char::is_whitespace) {
        return None;
    }
    Some(token)
}
