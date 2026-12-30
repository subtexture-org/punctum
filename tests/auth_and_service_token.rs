use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ed25519_dalek::{Signer, SigningKey};
use half::f16;
use punctum::http::{App, AuthModeCache, Telemetry2h};
use punctum::model::{CandidateSlot, TrialFormat, TrialOutcome};
use punctum::service_token::ServiceToken;
use punctum::store::{now, PunctumStore};
use punctum::vectors::PanClient;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn sign_jwt(signing_key: &SigningKey, header_json: &Value, claims_json: &Value) -> String {
    let h = URL_SAFE_NO_PAD.encode(serde_json::to_vec(header_json).unwrap());
    let p = URL_SAFE_NO_PAD.encode(serde_json::to_vec(claims_json).unwrap());
    let signing_input = format!("{h}.{p}");
    let sig = signing_key.sign(signing_input.as_bytes());
    let s = URL_SAFE_NO_PAD.encode(sig.to_bytes());
    format!("{signing_input}.{s}")
}

struct IdentityFixture {
    squad: &'static str,
    user: &'static str,
    kid: String,
    subject: String,
    signing_key: SigningKey,
    x_b64: String,
}

impl IdentityFixture {
    fn new(seed_byte: u8, squad: &'static str, user: &'static str, hex_char: char) -> Self {
        let signing_key = SigningKey::from_bytes(&[seed_byte; 32]);
        let x_b64 = URL_SAFE_NO_PAD.encode(signing_key.verifying_key().to_bytes());
        let kid = std::iter::repeat_n(hex_char, 40).collect::<String>();
        let subject = format!("https://subtexture.org/{squad}/{user}/soul/Soul/{user}");
        Self {
            squad,
            user,
            kid,
            subject,
            signing_key,
            x_b64,
        }
    }

    fn jwk_entry(&self) -> Value {
        json!({
            "kty": "OKP",
            "crv": "Ed25519",
            "alg": "EdDSA",
            "use": "sig",
            "kid": self.kid,
            "x": self.x_b64,
            "sub": self.subject,
        })
    }

    fn plain_token(&self) -> String {
        let now = now_secs();
        sign_jwt(
            &self.signing_key,
            &json!({ "alg": "EdDSA", "typ": "JWT", "kid": self.kid }),
            &json!({
                "sub": self.subject,
                "aud": "subtexture",
                "iat": now,
                "exp": now + 3600,
            }),
        )
    }

    fn service_token_and_grant(
        &self,
        service_seed: u8,
        service_name: &str,
        jti: &str,
        scope: &str,
    ) -> (String, Value) {
        let now = now_secs();
        let svc_key = SigningKey::from_bytes(&[service_seed; 32]);
        let svc_x = URL_SAFE_NO_PAD.encode(svc_key.verifying_key().to_bytes());
        let grant_exp = now + 30 * 86_400;

        let grant_jwt = sign_jwt(
            &self.signing_key,
            &json!({ "alg": "EdDSA", "typ": "grant+jwt", "kid": self.kid }),
            &json!({
                "jti": jti,
                "iss": self.subject,
                "sub": self.subject,
                "aud": "subtexture",
                "service": service_name,
                "scope": scope,
                "iat": now,
                "exp": grant_exp,
                "cnf": {
                    "jwk": {
                        "kty": "OKP",
                        "crv": "Ed25519",
                        "x": svc_x,
                    }
                }
            }),
        );

        let outer_jwt = sign_jwt(
            &svc_key,
            &json!({ "alg": "EdDSA", "typ": "JWT" }),
            &json!({
                "iss": format!("service:{service_name}"),
                "sub": self.subject,
                "aud": "subtexture",
                "act": { "sub": service_name },
                "grant": grant_jwt,
                "iat": now,
                "exp": now + 3600,
            }),
        );

        let grant_record = json!({
            "jti": jti,
            "grantor": self.kid,
            "service": service_name,
            "scope": scope,
            "x": svc_x,
            "issued": now,
            "expires": grant_exp,
        });

        (outer_jwt, grant_record)
    }
}

async fn spawn_server(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test listener");
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn permissive_vs_enforced_auth_gates_and_stores_redaction() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("home");
    let paths = tessera::SubtexturePaths::for_home(&home);
    std::fs::create_dir_all(paths.identity_dir()).unwrap();

    let alice = IdentityFixture::new(11, "alpha", "alice", 'a');
    let bob = IdentityFixture::new(22, "alpha", "bob", 'b');
    let mallory = IdentityFixture::new(33, "beta", "mallory", 'c');
    let host_owner = IdentityFixture::new(44, "alpha", "hostowner", 'd');

    let (pan_only_svc_tok, pan_only_grant) =
        alice.service_token_and_grant(55, "viewer", "grant-pan-only", "pan:read");
    let (read_only_svc_tok, read_only_grant) =
        alice.service_token_and_grant(66, "reader", "grant-punctum-read", "punctum:read");
    let (rw_svc_tok, rw_grant) = alice.service_token_and_grant(
        77,
        "ui",
        "grant-punctum-rw",
        "punctum:read punctum:write",
    );

    std::fs::write(
        paths.jwks_file(),
        serde_json::to_string_pretty(&json!({
            "keys": [
                alice.jwk_entry(),
                bob.jwk_entry(),
                mallory.jwk_entry(),
                host_owner.jwk_entry(),
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        paths.identity_dir().join("grants.json"),
        serde_json::to_string_pretty(&json!({
            "grants": [pan_only_grant, read_only_grant, rw_grant]
        }))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        paths.identity_dir().join("owner.json"),
        serde_json::to_string_pretty(&json!({
            "owner": host_owner.subject,
            "genesis": host_owner.kid,
            "since": 1_700_000_000_u64,
        }))
        .unwrap(),
    )
    .unwrap();

    // Store 1: alpha/alice (private in .lex/repo.yml).
    let alice_dir = tmp.path().join("repos/alpha/alice");
    std::fs::create_dir_all(alice_dir.join(".lex")).unwrap();
    std::fs::write(
        alice_dir.join(".lex/repo.yml"),
        format!(
            "squad: {}\nusername: {}\ngenesis_sha: {}\nvisibility: private\n",
            alice.squad, alice.user, alice.kid
        ),
    )
    .unwrap();
    let alice_store = Arc::new(PunctumStore::open("alpha", "alice", &alice_dir).unwrap());

    // Store 2: alpha/bob (shared with alpha squad in .lex/repo.yml).
    let bob_dir = tmp.path().join("repos/alpha/bob");
    std::fs::create_dir_all(bob_dir.join(".lex")).unwrap();
    std::fs::write(
        bob_dir.join(".lex/repo.yml"),
        format!(
            "squad: {}\nusername: {}\ngenesis_sha: {}\nvisibility: shared\nreadable_by:\n  - https://subtexture.org/alpha\n",
            bob.squad, bob.user, bob.kid
        ),
    )
    .unwrap();
    let bob_store = Arc::new(PunctumStore::open("alpha", "bob", &bob_dir).unwrap());

    let pan = Arc::new(
        PanClient::new("http://127.0.0.1:9", vec![])
            .with_service_token(Arc::new(ServiceToken::none())),
    );
    let keyring = tessera::Keyring::subtexture_at(paths.jwks_file());
    let auth_mode = AuthModeCache::for_paths_with_ttl(paths.clone(), Duration::from_millis(1));

    let mut store_roots = HashMap::new();
    store_roots.insert(("alpha".into(), "alice".into()), alice_dir.clone());
    store_roots.insert(("alpha".into(), "bob".into()), bob_dir.clone());
    let judges_dir = tmp.path().join("judges");

    let app = Arc::new(App {
        stores: RwLock::new(vec![Arc::clone(&alice_store), Arc::clone(&bob_store)]),
        store_roots,
        judges_dir,
        pan,
        index: punctum::query_index().unwrap(),
        keyring,
        auth_mode,
        started: now(),
        pan_url: "http://127.0.0.1:9".into(),
        port: 0,
        telemetry: Telemetry2h::new(),
        krea2_bridge: RwLock::new(None),
        krea2_bridge_path: tmp.path().join("krea2-compass-bridge.json"),
        dit_bridge: RwLock::new(None),
        dit_bridge_path: tmp.path().join("krea2-dit-bridge.json"),
        text_bridge: RwLock::new(None),
        text_bridge_path: tmp.path().join("text-compass-bridge.json"),
        rerank_bridge: RwLock::new(None),
        rerank_bridge_path: tmp.path().join("rerank-compass-bridge.json"),
    });

    let base_url = spawn_server(punctum::http::router(Arc::clone(&app))).await;
    let http = reqwest::Client::new();

    // 1. Default (missing config.toml) -> Permissive mode.
    let health: Value = http
        .get(format!("{base_url}/punctum/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["authMode"], "permissive");
    assert_eq!(health["version"], "0.3.0");

    // Anonymous read & trial write succeed in Permissive mode.
    let resp = http
        .get(format!("{base_url}/punctum/alpha/alice/axes"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let trial_body = json!({
        "axisId": "punctum",
        "trialFormat": "duel",
        "trialOutcome": "selected",
        "candidates": [
            { "imageId": "https://subtexture.org/alpha/alice/pan/Image/img-0001", "slotIndex": 0 },
            { "imageId": "https://subtexture.org/alpha/alice/pan/Image/img-0002", "slotIndex": 1 }
        ],
        "winnerId": "https://subtexture.org/alpha/alice/pan/Image/img-0001",
        "decisionMilliseconds": 920
    });
    let resp = http
        .post(format!("{base_url}/punctum/alpha/alice/trials"))
        .json(&trial_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);

    // Cross-store authenticated write by bob to alice's store is 403 even in Permissive mode.
    let resp = http
        .post(format!("{base_url}/punctum/alpha/alice/trials"))
        .bearer_auth(bob.plain_token())
        .json(&trial_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // In Permissive mode, /punctum/stores includes `folder` and `graphs[]` for all stores.
    let stores_perm: Vec<Value> = http
        .get(format!("{base_url}/punctum/stores"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stores_perm.len(), 2);
    assert!(stores_perm[0].get("folder").is_some());
    assert_eq!(
        stores_perm[0]["graphs"][0]["graph"],
        "https://subtexture.org/alpha/alice/punctum/NamedGraph/trials"
    );
    assert_eq!(stores_perm[0]["graphs"][0]["kind"], "trials");
    assert_eq!(stores_perm[0]["graphs"][0]["visibility"], "private");
    assert_eq!(stores_perm[1]["graphs"][0]["visibility"], "shared");
    assert_eq!(
        stores_perm[1]["graphs"][0]["readableBy"][0],
        "https://subtexture.org/alpha"
    );

    // 2. Malformed auth_mode in config.toml MUST fail closed to Enforced!
    std::fs::write(paths.global_config_file(), "auth_mode = \"enforce_typo\"\n").unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;
    let health_bad: Value = http
        .get(format!("{base_url}/punctum/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health_bad["authMode"], "enforced");
    let anon_on_bad = http
        .get(format!("{base_url}/punctum/alpha/alice/axes"))
        .send()
        .await
        .unwrap();
    assert_eq!(anon_on_bad.status(), StatusCode::UNAUTHORIZED);

    // 3. Explicit Enforced mode.
    std::fs::write(paths.global_config_file(), "auth_mode = \"enforced\"\n").unwrap();
    tokio::time::sleep(Duration::from_millis(5)).await;

    // Meta / OpenAPI routes stay open (200) without a token.
    for open_path in [
        "/punctum/health",
        "/punctum/whoami",
        "/punctum/stores",
        "/openapi.json",
        "/punctum/api-docs/openapi.json",
    ] {
        let r = http
            .get(format!("{base_url}{open_path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK, "expected 200 on {open_path}");
    }

    // Anonymous caller gets 401 + WWW-Authenticate on all store read and write routes.
    for read_path in [
        "/punctum/alpha/alice/axes",
        "/punctum/alpha/alice/status",
        "/punctum/alpha/alice/queue",
        "/punctum/alpha/alice/wins",
        "/punctum/alpha/alice/sparql?query=SELECT%20*%20WHERE%20%7B%20%3Fs%20%3Fp%20%3Fo%20%7D%20LIMIT%201",
    ] {
        let r = http
            .get(format!("{base_url}{read_path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED, "{read_path}");
        let www = r
            .headers()
            .get(header::WWW_AUTHENTICATE)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(www.contains("Bearer"), "{www}");
    }

    for write_path in [
        "/punctum/alpha/alice/trials",
        "/punctum/alpha/alice/reject",
        "/punctum/alpha/alice/rescore",
        "/punctum/alpha/alice/score-text",
    ] {
        let r = http
            .post(format!("{base_url}{write_path}"))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED, "{write_path}");
        assert!(r.headers().get(header::WWW_AUTHENTICATE).is_some());
    }

    // Outsider mallory gets 403 on both private alpha/alice and squad-shared alpha/bob.
    let mallory_tok = mallory.plain_token();
    for path in ["/punctum/alpha/alice/axes", "/punctum/alpha/bob/axes"] {
        let r = http
            .get(format!("{base_url}{path}"))
            .bearer_auth(&mallory_tok)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::FORBIDDEN, "{path}");
    }
    let r = http
        .post(format!("{base_url}/punctum/alpha/alice/trials"))
        .bearer_auth(&mallory_tok)
        .json(&trial_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);

    // A percent-encoded spelling of a store's name reaches the handler
    // decoded, while the gate sees it as written and finds no such store.
    // The gate then judges the name as a private store nobody here owns, so
    // no token opens it: not an outsider's, not a squadmate's who may read
    // the plain spelling, and not a write.
    let bob_tok_for_spelling = bob.plain_token();
    for path in [
        "/punctum/alpha/al%69ce/axes",
        "/punctum/alph%61/alice/axes",
        "/punctum/alpha/al%69ce/wins",
        "/punctum/alpha/al%69ce/sparql?query=SELECT%20*%20WHERE%20%7B%20%3Fs%20%3Fp%20%3Fo%20%7D%20LIMIT%201",
    ] {
        for tok in [&mallory_tok, &bob_tok_for_spelling] {
            let r = http
                .get(format!("{base_url}{path}"))
                .bearer_auth(tok)
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::FORBIDDEN, "{path}");
        }
        let r = http.get(format!("{base_url}{path}")).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED, "{path}");
    }
    let r = http
        .post(format!("{base_url}/punctum/alpha/al%69ce/trials"))
        .bearer_auth(&mallory_tok)
        .json(&trial_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);

    // Squadmate bob gets 403 on private alpha/alice trials (/wins), 200 on squad-shared landscape (/axes),
    // and 0 leaked trials via /sparql (thanks to tessera::permitted_graphs scoping default + named graphs);
    // alice gets 200 reading shared alpha/bob and 403 writing alpha/bob.
    let bob_tok = bob.plain_token();
    let alice_tok = alice.plain_token();
    assert_eq!(
        http.get(format!("{base_url}/punctum/alpha/alice/wins"))
            .bearer_auth(&bob_tok)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        http.get(format!("{base_url}/punctum/alpha/alice/axes"))
            .bearer_auth(&bob_tok)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    let bob_sparql_on_alice: Value = http
        .get(format!(
            "{base_url}/punctum/alpha/alice/sparql?query=SELECT%20(COUNT(%3Ft)%20AS%20%3Fn)%20WHERE%20%7B%20%3Ft%20a%20punctum%3ATrial%20%7D"
        ))
        .bearer_auth(&bob_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        bob_sparql_on_alice["results"]["bindings"][0]["n"]["value"]
            .as_str()
            .unwrap(),
        "0"
    );
    assert_eq!(
        http.get(format!("{base_url}/punctum/alpha/bob/axes"))
            .bearer_auth(&alice_tok)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        http.post(format!("{base_url}/punctum/alpha/bob/trials"))
            .bearer_auth(&alice_tok)
            .json(&trial_body)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );

    // Service token scope enforcement (RFC 6750 insufficient_scope).
    let r = http
        .get(format!("{base_url}/punctum/alpha/alice/axes"))
        .bearer_auth(&pan_only_svc_tok)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    let www = r
        .headers()
        .get(header::WWW_AUTHENTICATE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(
        www.contains("insufficient_scope") && www.contains("punctum:read"),
        "{www}"
    );

    // Service token with punctum:read passes GET /axes, fails POST /trials with insufficient_scope punctum:write.
    assert_eq!(
        http.get(format!("{base_url}/punctum/alpha/alice/axes"))
            .bearer_auth(&read_only_svc_tok)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    let r = http
        .post(format!("{base_url}/punctum/alpha/alice/trials"))
        .bearer_auth(&read_only_svc_tok)
        .json(&trial_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::FORBIDDEN);
    let www_write = r
        .headers()
        .get(header::WWW_AUTHENTICATE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(
        www_write.contains("insufficient_scope") && www_write.contains("punctum:write"),
        "{www_write}"
    );

    // Service token with punctum:read + punctum:write succeeds on write!
    assert_eq!(
        http.post(format!("{base_url}/punctum/alpha/alice/trials"))
            .bearer_auth(&rw_svc_tok)
            .json(&trial_body)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CREATED
    );

    // Store owner (alice) and Machine Owner (hostowner) get 200/201 across read and write routes!
    let owner_tok = host_owner.plain_token();
    for tok in [&alice_tok, &owner_tok] {
        assert_eq!(
            http.get(format!("{base_url}/punctum/alpha/alice/status"))
                .bearer_auth(tok)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            http.get(format!(
                "{base_url}/punctum/alpha/alice/sparql?query=SELECT%20(COUNT(%3Ft)%20AS%20%3Fn)%20WHERE%20%7B%20%3Ft%20a%20punctum%3ATrial%20%7D"
            ))
            .bearer_auth(tok)
            .send()
            .await
            .unwrap()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            http.post(format!("{base_url}/punctum/alpha/alice/trials"))
                .bearer_auth(tok)
                .json(&trial_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CREATED
        );
    }

    // 4. GET /punctum/stores folder redaction in Enforced mode:
    // - Anonymous: folder redacted on BOTH stores, graphs[] always present.
    let stores_anon: Vec<Value> = http
        .get(format!("{base_url}/punctum/stores"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stores_anon[0].get("folder").is_none());
    assert!(stores_anon[1].get("folder").is_none());
    assert_eq!(stores_anon[0]["graphs"].as_array().unwrap().len(), 2);
    assert_eq!(stores_anon[1]["graphs"].as_array().unwrap().len(), 2);

    // - Bob (alpha squadmate): folder omitted on private alpha/alice, present on own alpha/bob.
    let stores_bob: Vec<Value> = http
        .get(format!("{base_url}/punctum/stores"))
        .bearer_auth(&bob_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stores_bob[0].get("folder").is_none());
    assert!(stores_bob[1].get("folder").is_some());

    // - Alice (alpha squadmate): folder present on own alpha/alice AND on alpha-shared alpha/bob!
    let stores_alice: Vec<Value> = http
        .get(format!("{base_url}/punctum/stores"))
        .bearer_auth(&alice_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stores_alice[0].get("folder").is_some());
    assert!(stores_alice[1].get("folder").is_some());

    // - Mallory (outsider): folder omitted on BOTH stores.
    let stores_mallory: Vec<Value> = http
        .get(format!("{base_url}/punctum/stores"))
        .bearer_auth(&mallory_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stores_mallory[0].get("folder").is_none());
    assert!(stores_mallory[1].get("folder").is_none());

    // - Host machine owner: folder present on ALL stores.
    let stores_owner: Vec<Value> = http
        .get(format!("{base_url}/punctum/stores"))
        .bearer_auth(&owner_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stores_owner[0].get("folder").is_some());
    assert!(stores_owner[1].get("folder").is_some());

    // 5. Substrate-qualified judge stores (`<squaddie>-on-<substrate>` and `base-on-<substrate>`):
    // - Unauthorized squadmate (bob) is denied BEFORE any directory is created on disk.
    assert_eq!(
        http.post(format!("{base_url}/punctum/alpha/alice-on-model-a/trials"))
            .bearer_auth(&bob_tok)
            .json(&trial_body)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert!(
        !alice_dir.join(".punctum/_ignore/substrates/model-a").exists(),
        "denied request must not create substrate folder on disk"
    );

    // - Store owner (alice) auto-provisions `alpha/alice-on-model-a` and records trials cleanly.
    assert_eq!(
        http.get(format!("{base_url}/punctum/alpha/alice-on-model-a/axes"))
            .bearer_auth(&alice_tok)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        http.post(format!("{base_url}/punctum/alpha/alice-on-model-a/trials"))
            .bearer_auth(&alice_tok)
            .json(&trial_body)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CREATED
    );
    assert!(alice_dir.join(".punctum/_ignore/substrates/model-a").is_dir());

    // - Squadmate (bob) cannot write to `alpha/base-on-model-a`, while host owner can auto-provision it.
    assert_eq!(
        http.post(format!("{base_url}/punctum/alpha/base-on-model-a/trials"))
            .bearer_auth(&bob_tok)
            .json(&trial_body)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        http.post(format!("{base_url}/punctum/alpha/base-on-model-a/trials"))
            .bearer_auth(&owner_tok)
            .json(&trial_body)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CREATED
    );
    assert!(tmp.path().join("judges/alpha/base-on-model-a").is_dir());
}

#[derive(Clone)]
struct MockUpstreamState {
    expected_token: String,
    stores_calls: Arc<AtomicUsize>,
    vectors_calls: Arc<AtomicUsize>,
    reject_calls: Arc<AtomicUsize>,
    embed_calls: Arc<AtomicUsize>,
}

fn require_bearer(headers: &HeaderMap, expected: &str) -> Result<(), Response> {
    let got = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    if got == Some(&format!("Bearer {expected}")) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer realm=\"subtexture\"")],
            Json(json!({ "error": "invalid or missing service token" })),
        )
            .into_response())
    }
}

#[tokio::test]
async fn service_token_caches_refreshes_once_on_401_and_authenticates_pand_and_iris() {
    // 1. Direct unit checks: silent None when no grant exists, plus 10-minute TTL caching.
    let none_calls = Arc::new(AtomicUsize::new(0));
    let nc = Arc::clone(&none_calls);
    let empty_st = ServiceToken::with_fetcher(Duration::from_secs(600), move || {
        nc.fetch_add(1, Ordering::SeqCst);
        None
    });
    assert_eq!(empty_st.get(), None);
    assert_eq!(empty_st.get(), None);
    assert_eq!(none_calls.load(Ordering::SeqCst), 1);

    // 2. Mock upstream serving both `pand` and `iris` endpoints requiring Bearer "fresh-service-token".
    let state = MockUpstreamState {
        expected_token: "fresh-service-token".into(),
        stores_calls: Arc::new(AtomicUsize::new(0)),
        vectors_calls: Arc::new(AtomicUsize::new(0)),
        reject_calls: Arc::new(AtomicUsize::new(0)),
        embed_calls: Arc::new(AtomicUsize::new(0)),
    };

    let mock_router = Router::new()
        .route(
            "/pan/stores",
            get(|State(st): State<MockUpstreamState>, headers: HeaderMap| async move {
                st.stores_calls.fetch_add(1, Ordering::SeqCst);
                if let Err(r) = require_bearer(&headers, &st.expected_token) {
                    return r;
                }
                Json(json!([{
                    "org": "alpha",
                    "store": "alice",
                    "indexes": {
                        "qwen3-vl-embedding-2b": { "dim": 4, "count": 2 }
                    }
                }]))
                .into_response()
            }),
        )
        .route(
            "/pan/{org}/{store}/vectors",
            post(|State(st): State<MockUpstreamState>, headers: HeaderMap| async move {
                st.vectors_calls.fetch_add(1, Ordering::SeqCst);
                if let Err(r) = require_bearer(&headers, &st.expected_token) {
                    return r;
                }
                let mut buf = Vec::new();
                let id = b"img-0001";
                buf.push(id.len() as u8);
                buf.extend_from_slice(id);
                for x in [1.0_f32, 0.0, 0.0, 0.0] {
                    buf.extend_from_slice(&f16::from_f32(x).to_bits().to_le_bytes());
                }
                ([("x-pan-dim", "4")], buf).into_response()
            }),
        )
        .route(
            "/pan/media/{id}/set",
            post(|State(st): State<MockUpstreamState>, headers: HeaderMap| async move {
                st.reject_calls.fetch_add(1, Ordering::SeqCst);
                if let Err(r) = require_bearer(&headers, &st.expected_token) {
                    return r;
                }
                Json(json!({ "ok": true })).into_response()
            }),
        )
        .route(
            "/percept/embed",
            post(|State(st): State<MockUpstreamState>, headers: HeaderMap| async move {
                st.embed_calls.fetch_add(1, Ordering::SeqCst);
                if let Err(r) = require_bearer(&headers, &st.expected_token) {
                    return r;
                }
                Json(json!({
                    "vector": [0.5, 0.5, 0.5, 0.5],
                    "dim": 4
                }))
                .into_response()
            }),
        )
        .route(
            "/percept/embed-8b",
            post(|State(st): State<MockUpstreamState>, headers: HeaderMap| async move {
                st.embed_calls.fetch_add(1, Ordering::SeqCst);
                if let Err(r) = require_bearer(&headers, &st.expected_token) {
                    return r;
                }
                Json(json!({
                    "vector": [0.5, 0.5, 0.5, 0.5],
                    "dim": 4
                }))
                .into_response()
            }),
        )
        .with_state(state.clone());

    let upstream_url = spawn_server(mock_router).await;

    // Fetcher returns "stale-service-token" first, then "fresh-service-token" on refresh.
    let mint_calls = Arc::new(AtomicUsize::new(0));
    let mc = Arc::clone(&mint_calls);
    let service_token = Arc::new(ServiceToken::with_fetcher(
        Duration::from_secs(600),
        move || {
            let n = mc.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                Some("stale-service-token".to_string())
            } else {
                Some("fresh-service-token".to_string())
            }
        },
    ));

    let pan = Arc::new(
        PanClient::new(&upstream_url, vec![])
            .with_iris_url(&upstream_url)
            .with_service_token(Arc::clone(&service_token)),
    );

    let pan_run = Arc::clone(&pan);
    tokio::task::spawn_blocking(move || {
        // First outbound call (`/pan/stores`): sends stale token -> gets 401 -> refreshes once -> succeeds!
        let stores = pan_run.refresh_stores(0);
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0].slug, "alpha/alice");

        // Subsequent calls reuse cached "fresh-service-token" on first attempt with zero extra mints!
        let vecs = pan_run.fetch_vectors_for_index(
            "qwen3-vl-embedding-2b",
            &["https://subtexture.org/alpha/alice/pan/Image/img-0001".to_string()],
        );
        assert_eq!(vecs.len(), 1);

        pan_run
            .reject_media("img-0001", None, None)
            .expect("reject_media with service token");

        let embedded = pan_run
            .embed_text("quiet morning light across stone")
            .expect("iris /percept/embed with service token");
        assert_eq!(embedded, vec![0.5, 0.5, 0.5, 0.5]);
    })
    .await
    .unwrap();

    // Mint closure called exactly twice (initial stale token + single refresh after 401).
    assert_eq!(mint_calls.load(Ordering::SeqCst), 2);
    // `/pan/stores` took 2 HTTP requests (401 + retry 200); the other 3 endpoints succeeded in 1 request each.
    assert_eq!(state.stores_calls.load(Ordering::SeqCst), 2);
    assert_eq!(state.vectors_calls.load(Ordering::SeqCst), 1);
    assert_eq!(state.reject_calls.load(Ordering::SeqCst), 1);
    assert_eq!(state.embed_calls.load(Ordering::SeqCst), 1);

    // Suppress unused import warning on domain types verified above.
    let _ = (
        CandidateSlot {
            image_id: "img-0001".into(),
            slot_index: 0,
            prior_score: None,
        },
        TrialFormat::Duel,
        TrialOutcome::Selected,
    );
}
