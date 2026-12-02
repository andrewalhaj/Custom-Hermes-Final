# Status

For each section of [CONTRIBUTING.md](CONTRIBUTING.md), [ARCHITECTURE.md](ARCHITECTURE.md) and
[OPERATIONS.md](OPERATIONS.md): what is done and what is left. Nothing else belongs here. The three guides
describe the whole design and say nothing about progress; this file is the only place that does.

Update it in the pull request that changes what it says. Issue numbers here are this repository's. No
secrets and no deployment identifiers go in it.

Last updated: 2026-12-02.

## ARCHITECTURE.md

| Section | Done | Left |
|---|---|---|
| 1. Overview: one plugin, loaded twice | `custom_build/` with its manifest; `register()` hands Hermes the redaction patterns on both loads and the memory provider on the provider load only; CI loads it through Hermes v0.23.1's ordinary discovery and its memory-provider loader, and fails a manifest without `kind: standalone` (#61, #67, #103) | The rest of what `register()` is to register: the hooks and the skills |
| 2. The memory-provider contract | The provider, which recalls by words before each turn (#143) and offers two tools, `store_fact` (#130) and `search_memory` (#134). `prefetch()` searches on a thread started through Hermes's `spawn_context_thread`, waits for it at most the 6-second recall deadline whatever the store does, and tells the turn a failed recall by its code. The boundary wrapper around each of its methods: a crash is recorded as `unhandled`, then `prefetch()` returns a "recall failed" note and any other method re-raises (#103); the crash's row is written through a connection the wrapper opens and closes (#121). The project key: a SHA-256 digest of the repository's normalised `origin`, for a directory or for the active session's workspace, resolved in the guide's order; an origin that cannot be keyed raises (#110); the tool writes it with each fact (#130), and the search reads by it: a session in a project reads its own facts and those with no project, a session with no project only those (#134) | The rest: local state, the built-in memory mirror and session end. The wrapper's rows for the guards and the action query. |
| 3. Retrieval (3.1 to 3.8) | Of the write path (3.3): the first entrance, a fact the agent stores on purpose, through the forced redaction and the pattern filter, whose values are in `custom_build/write_path.toml`, into `memory.facts` (#130). Of retrieval (3.4): the search by words, any of the query's words, ranked with `ts_rank_cd`, 5 results, under the 6-second recall deadline, through the `search_memory` tool (#134). Of delivery (3.5): every message that is not blank is searched, and its notes are given to the turn labelled as notes and not instructions, each with its basis and the date it was stored (#143). Of embedding (3.2): the client for the `local` route, an Ollama on this machine or the one `ollama_url` names: the build it serves and a vector of 2,560 numbers for each text, sent directly and never through a proxy, with `embed.unavailable` and `embed.model_mismatch` raised by code; run once against a real Ollama with the pinned model (#146) | The rest of the write path: the mirror, extraction, digests, the judge and its queue, and the one store function with the identical-text check and superseding, so a fact can be stored twice until then. The rest of embedding: nothing calls the client yet, no vector is stored, and a machine's build is not checked against the store's (slice 6, part B); the hosted route, which the maintainer left out on 2026-12-02; the query instruction. The search by meaning with fusion, the judge's rerank and the recency term, the rest of delivery (the action query, widening for past work and open work, the slot rules, a note's origin and the date it was last verified), the rest of the defaults, the eval set: no eval-set numbers exist for the word search, which is the first version of recall. A search that finds nothing is not recorded as `empty` yet. The `search_memory` tool's deadline is the store's own statement limit, so a store or a network that stops answering altogether does not bound a tool call yet (#122); `prefetch()` has its own bound |
| 4.1 Design rules | Followed by every migration that exists | Applies to each later migration |
| 4.2 Schema | `facts` with explicit facts only (`id`, `body`, `basis`, `project`, `source`, `session_id`, `created_at`); `events` in full, without its two indexes; `schema_level` (#7). On `facts`, `search_text` and its index (this repository's `0004`, #134) | On `facts`: the hash, kind, origin, turn, vector and lifecycle columns, and its other indexes. `transcript_chunks`. The two `events` indexes. The two search functions |
| 4.3 Access and migrations | Schema not exposed through the Data API. `memory_agent`: select and insert on facts and events, each insert only under the login's own name; select on the level (#7, #25). Row level security on every table. The store level, set by each migration, with its test. `memory_maintenance`, which no login joins, and `memory.retain_events()`, which it owns and only the role that applied the migration may run, tested on a throwaway Postgres, as a role with CREATEROLE alone too (#84) | Updates on `facts` for the lifecycle. Retention of session chunks, with their table. Retention's `pg_cron` job, which a maintainer schedules once `0003` is applied (#88). The viewer role. Closing or keeping the `set role` route into `memory_agent` (#70). The plugin's own level number, and the test that fails a plugin whose number is not the newest migration's |
| 5. Guards (5.1 to 5.6) | The settings module: it reads the build's two settings through Hermes v0.23.1 and names each one that is missing or unusable, for a caller to record as `config.missing` (#87). It reads where the embedding model's Ollama is the same way (#146) | The four guards, the startup check and the per-turn settings check, which are to call the settings module, the provider's check that the guards loaded with its serving-process test, the heartbeat's bypass check |
| 6.1 The failure catalog | The catalog with every code, a severity for each failure code, and `SHOWN_IN_TURN`, which holds the codes a failed recall tells a turn: `unhandled`, `db.auth`, `db.unreachable` and `recall.timeout` (#143); a test holds the catalog to the guide's table (#61). The recording helper, which takes only codes in the catalog, and the test that every handler in the plugin emits a catalog code (#67). The boundary wrapper, for the memory provider's methods, with its sanitized diagnostic (#103). The store connection the recorder writes through, which records `db.auth` or `db.unreachable` when the store cannot be opened (#121). `db.query`, when the store rejects the tool's insert (#130). `recall.timeout`, when the store has not answered a search by its deadline (#134) | The job wrapper (#68). The boundary wrapper for the guards and the action query. `db.behind`, with the startup check; until then a store behind the build's migrations is a crash at the first search |
| 6.2 Where a failure appears | The `events` table (#7). The helper logs each event as one line, at WARNING or above for a failed or degraded result, and writes its row; a row that cannot be written is logged locally as `events.write_failed` (#67). The boundary wrapper calls the helper for a crash in a provider method, and a crash in `prefetch()` puts a note in the turn (#103); its `events` row is written when the store answers (#121). A failed save is answered to the agent with its code (#130), and a failed recall is told to the turn with its code (#143) | Every other notice in the turn. The daily failure report (#69). |
| 6.3 Absence checks | Nothing | The job-health check and the heartbeat (#69) |
| 7. Logging | The Supabase key patterns, forced redaction of every text value before it is logged or stored, and the one helper (#67) | A key that directly follows a word character is left whole by Hermes's redactor (#82). Redaction of what is sent off the host, with the code that sends it |

## CONTRIBUTING.md

Sections 1 to 7 and 9 are rules and reference: there is nothing in them to build. Section 8 is the part
with work in it.

| Section 8 guard | Done | Left |
|---|---|---|
| Lint over the whole repository | In CI, with its probes | Nothing |
| Formatting | In the pre-commit hook and in CI: `ruff format --check` at 120 columns over Python files and the Python examples in the guides. CI also refuses a comment or a setting that narrows it (#96, #100) | Nothing |
| Broad-handler check | In CI; its list names the boundary wrapper, and a test runs the step over the failure module (#103) | The job wrapper named in it (#68), by attribute name or another way (#53) |
| Suppression ban | In CI | Nothing |
| Type check | In CI: pyright in strict mode over `custom_build/`, with its failing cases, and the suppression ban refuses a comment that silences it (#97) | Nothing |
| Tests in CI | In CI, with a throwaway Postgres 17 and Hermes v0.23.1 | Nothing |
| Independent review on every pull request | In CI, not a required check. The summary's size cap counts what is written, fences included (#44) | Nothing |
| Actions pinned to a commit | Tested | Nothing |
| Instruction-file contract | Tested | Nothing |
| Plugin validation | Doctor, the ordinary load with its failing cases, the `kind: standalone` case among them, and the provider-loader load (#61, #103) | Nothing |
| Failure-catalog test | The catalog is held to the guide (#61). A test fails a handler in the plugin that emits no catalog code, and the helper's own handlers are each driven by a test (#67) | Nothing checks that a new handler gets a test that drives it; that rests on review |
| Secret-leak test | A fake key in any text field the helper writes reaches neither the log line nor the stored row (#67) | A key that directly follows a letter, a digit, `-` or `_`, which Hermes's redactor leaves whole (#82). The same test for an outgoing request, with the code that sends one |
| Secret scan | Pre-commit hook and CI | Nothing |
| Branch protection on `main` (8.1) | On | Nothing |
| Allow-list `.gitignore` | Tested in both directions | Nothing |
| Separate database roles | `memory_agent`, with its refusals tested on all three tables, and a store test run that fails without a database (#7, #57). `memory_maintenance`, with its refusals tested: nothing on facts or the level, no event but retention's own success, and no machine's login may run retention (#84) | The maintenance role is on the Supabase project only once `0003` is applied (#88) |
| Dependency audit (8.2) | Hermes's pins carry hashes and CI requires them (#63). `pip-audit` runs in CI over the environment the tests ran in, and a moved pin fails the job (#5) | Whether a package the audit cannot look up should fail it, and what to do about an advisory that cannot be fixed (#85) |

## OPERATIONS.md

| Section | Done | Left |
|---|---|---|
| 1. Deployment values | The settings module can read `<machine-name>` from the profile's `config.yaml` (#87); the memory provider reads it to name the machine when it records a crash (#103). It can read the `embedding` and `ollama_url` settings too (#146) | No host sets any of them. The plugin reads none of the others yet, and nothing reads `<model-digest>`: the build is read from the Ollama, and checking it against the store's is slice 6, part B |
| 2. Where it runs | Nothing | No host runs this repository's build |
| 3. Machine setup | Of item 1: the build reaches an Ollama directly, never through a proxy, and the `ollama_url` setting names one on another machine (#146) | The rest, including the check of the Ollama's build against the store's, and a login in `memory_agent` for each agent host. No plugin release of this repository has been installed and tested (item 6) |
| 4. Scheduled jobs | `pg_cron` is installed on the Supabase project, with no job scheduled. Retention's function is in migration `0003`, run under no `pg_cron` yet (#84) | All of them: retention's `pg_cron` job, which a maintainer schedules once `0003` is applied (#88); the report, the job-health check and the heartbeat (#69). The report of the write gate's "always" answers, with the write gate |
| 5. Upgrading Hermes | Hermes v0.23.1 pinned in CI from its own lock file (#61) | Nothing until the next Hermes version |
| 6. Plugins from outside this repository | Nothing | Nothing is installed anywhere yet |
| 7. Applying a migration | `0001` and `0002` applied to the Supabase project on 2026-11-29; the store level there is 2 (#13) | `0003` (#88), then `0004` (#134), then each later migration |
| 8. Deploying to an agent host | Nothing | `scripts/deploy.py` and the first deployment |
