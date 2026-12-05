# Punctum

Standalone, local-first, **non-verbal preference engine** for the Subtexture stack (`pan`, `ravel`, `git-lex`, `horae`, `syrinx`).

Roland Barthes separated *studium* (the culturally nameable subject of an image) from *punctum* — the unspoken, pre-verbal detail or tension that pierces a specific viewer before English words exist for it. **Punctum** maps that landscape locally across any Pan media archive (`147,000+` `qwen3-vl-embedding-2b` vectors today, scaling to personal million-photo libraries and multi-squad renders) from effortless single-keystroke choices (`solo` 1-up, `duel` 2-up, `quad` 4-up) — keeping your aesthetic ledger sovereign on your own machine.

## Repository Layout

```text
punctum/
├── Cargo.toml               # Rust workspace crate (`punctum` lib + `punctumd` daemon + `punctum` CLI)
├── README.md                # Overview, quickstart, and Subtexture endpoints
├── ontology/
│   ├── punctum.ttl          # Punctum OWL 2 QL ontology (v0.1.0)
│   └── subtexture.ttl       # Shared Subtexture base ontology (v0.7.0)
├── docs/
│   └── ARCHITECTURE.md      # Math, active gray-zone sampling, prior research, & cross-judge experiments
└── src/
    ├── lib.rs               # Compiled-in ontology + calamus OWL 2 QL query rewrite index
    ├── config.rs            # ~/.config/punctum/config.toml (port 7406, syrinx_url, pan_url, identity)
    ├── model.rs             # Plackett-Luce slates, Bernoulli solo threshold, 2-term decay, velocity
    ├── vectors.rs           # Read-only mmap over Pan's qwen3-vl-embedding-2b usearch indexes + f16 cache
    ├── probe.rs             # 5-head bootstrap L2 linear ensemble + 60/20/20 MMR active slate sampler
    ├── store.rs             # Append-only .nq ledger + Oxigraph + live `SERVICE punctum:score`
    ├── http.rs              # Axum 0.8 + utoipa Swagger UI + tessera bearer auth
    └── bin/
        ├── punctumd.rs      # Always-on daemon (`127.0.0.1:7406`)
        └── punctum.rs       # CLI controller (`punctum start | stop | status`)
```

## Design Pillars

1. **Pan stays pure media; Punctum owns taste:** Pan stores pixels, XMP birth certificates, captions, 13 scene-grammar channels, VLM technical/anatomy critiques, and multimodal vectors. Punctum references images strictly by canonical Pan IRIs (`https://repolex.ai/{squad}/{store}/pan/Image/{id}`).
2. **Graph truth + binary score sidecars + inline SPARQL (`SERVICE punctum:score`):**
   - Immutable `Trial`, `Run`, `Experiment`, `Stimulus`, and `Region` records live in `.punctum/_ignore/trials/*.nq` and Oxigraph (`<punctum/NamedGraph/trials>` = `private`, `<punctum/NamedGraph/landscape>` = `shared`).
   - Ephemeral per-image float scores (`globalScore`, `storePercentile`, `uncertainty`) live in memory/sidecars and join directly inside SPARQL via `SERVICE punctum:score` — zero RocksDB churn across 250k–1M images.
3. **Dual-baseline normalization (`globalScore` + `storePercentile`):** Grades every image and draft prompt both pool-wide (`globalScore`) and within each squaddie's own craft distribution (`storePercentile`) so specialized agents aren't penalized against portrait specialists.
4. **Non-blocking forward advisor (`POST /punctum/{org}/{store}/advise`):** Strictly advisory and ignorable, with explicit **novelty protection** (`uncharted` prompts receive zero rewrite pressure so creative exploration never collapses).
5. **Soul vs. Substrate factorial experiments:** Frozen `Experiment -> Stimulus -> Run -> Trial` batteries replay identical slates across `goodlux`, embodied souls (`s3lk13-on-opus`, `spacegoat-on-opus`), and zero-context `bare-substrate` controls (`baseline-on-opus`).

## HTTP Surface (`127.0.0.1:7406`)

| Method & Route | Purpose |
|---|---|
| `GET /punctum/health` | Daemon status, Pan URL, trial & scored-image counts per store |
| `GET /punctum/whoami` | Caller identity verified via `tessera` |
| `GET /punctum/stores` | Registered `{org}/{store}` Punctum stores |
| `GET /punctum/{org}/{store}/queue` | Active 60/20/20 + MMR slates (`format=solo\|duel\|quad`, `limit`, `panStore`, `setId`) |
| `POST /punctum/{org}/{store}/trials` | Record an immutable `solo` (1-up), `duel` (2-up), or `quad` (4-up) trial |
| `GET /punctum/{org}/{store}/wins` | Winning trials with defeated candidate pairs, decision latency, and live scores (`axis`, `panStore`, `format`, `maxMs`, `sort`, `limit`) |
| `GET\|POST /punctum/{org}/{store}/attribution` | Additive per-channel log-odds breakdown (`scene`, `composition`, `light-color`, `pose-framing`, `identity`, `expression`) for one image or a winner-vs-loser duel |
| `POST /punctum/{org}/{store}/reject` | Mark a broken render `pan:isRejected true` in `pand`, purge it from `/queue` without recording a taste trial, and return a fresh replacement slate |
| `POST /punctum/{org}/{store}/advise` | Non-blocking pre-render prompt check with novelty protection |
| `GET\|POST /punctum/{org}/{store}/sparql` | Read-only SPARQL (rewritten via `calamus`) + `SERVICE punctum:score` |
| `GET /punctum/swagger-ui` | Live OpenAPI / Swagger documentation |

## Build & Test

```bash
cargo test
cargo build --release
```
