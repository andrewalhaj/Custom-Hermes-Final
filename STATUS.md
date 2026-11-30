# Status

What is built, what is applied where, and what comes next. The rules and the design are in
[CONTRIBUTING.md](CONTRIBUTING.md), [ARCHITECTURE.md](ARCHITECTURE.md) and [OPERATIONS.md](OPERATIONS.md);
those three describe the whole design, including parts that are not built yet, and say nothing about
progress. This file is the only place that does.

Update this file in the pull request that changes what it says. Issue and pull request numbers here are
this repository's. No secrets and no deployment identifiers go in it.

Last updated: 2026-11-29.

## Milestones

| # | Milestone | State |
|---|---|---|
| 1 | One explicit fact saved and recalled in a new Hermes session, with a named failure visible to the user and the operator when the store is unavailable | In progress |
| 2 | Extraction, reranking, the guard hooks and deployment to an agent host, each as its own change | Not started |

### Milestone 1, piece by piece

| Piece | State | Where |
|---|---|---|
| The store's tables and the agent role | Built and applied | #7, #25 |
| The failure catalog | Built | #61 |
| The recording helper with forced redaction | Not built | #67 |
| A memory provider that saves and recalls one explicit fact | Not built | no issue yet |
| The named failure shown in the turn when the store is down | Not built | no issue yet; needs #67 |

## What is built

### Repository checks (CONTRIBUTING.md section 8)

In place and running in CI on every pull request: the lint and its probes, the broad-handler check, the
suppression ban, the tests, the secret scan, pinned actions, the instruction-file contract, the allow-list
`.gitignore`, and the independent review job. Branch protection on `main` is on.

Not in place yet:

| Guard | Waits on | Issue |
|---|---|---|
| Failure-catalog test over handlers | The first handler that emits a code | #5 |
| Secret-leak test | The recording helper | #5, #67 |
| Dependency audit | A maintainer's decision; Hermes's pins are installed without hashes | #5, #63 |
| The `kind: standalone` case of the plugin load test | A memory provider: until the plugin defines one, Hermes reads it as standalone with or without the line, so the case cannot fail | #62 |
| The memory-provider loader half of the plugin load test | A memory provider | #62 |
| Separate database role for maintenance | The retention migration | no issue yet |

### The memory store (ARCHITECTURE.md section 4)

- `migrations/0001_memory_store.sql` (#7): the `memory` schema; `facts` holding explicit facts only, with no
  vectors; `events` without its two indexes; `schema_level`; the group role `memory_agent`, which reads and
  inserts and nothing else, and inserts events only under its own login's name.
- `migrations/0002_memory_facts_own_source.sql` (#25): facts are inserted only under the login's own name
  too. The store level is 2.

Not built, each to arrive as a forward migration with the code that uses it: vectors and the search
functions, the fact lifecycle columns, session chunks, the two `events` indexes, `memory_maintenance` and
retention, and the viewer role.

### The plugin (ARCHITECTURE.md sections 1, 6 and 7)

- `custom_build/` exists with a manifest and a `register()` that registers nothing (#61).
- `custom_build/failures.py` holds the catalog of ARCHITECTURE.md 6.1: every code, a severity for each
  failure code, and `SHOWN_IN_TURN`, which is empty because no code that runs in a turn is written.
  `tests/test_failures.py` holds the catalog to the guide's table.
- CI installs Hermes v0.23.1 and loads the plugin through it.

Not built:

| Part | Issue |
|---|---|
| The recording helper, forced redaction, and the Supabase key patterns | #67 |
| The boundary wrapper and the job wrapper | #68 |
| The daily failure report, the job-health check and the heartbeat | #69 |
| The memory provider, retrieval, extraction, the digest and the judge (sections 2 and 3) | no issue yet |
| The four guards and the startup check (section 5) | no issue yet |
| Redaction of what is sent off the host | arrives with the code that sends it |

## What is applied and deployed

| Thing | State |
|---|---|
| Migrations `0001` and `0002` | Applied to the Supabase project on 2026-11-29; the store level there is 2 and both tables are empty (#13) |
| The previous build's store on that project | Removed on 2026-11-29, after an export kept by the maintainer (#13) |
| A login for an agent host in `memory_agent` | None yet |
| The plugin on an agent host | Not deployed. No host runs this repository's build |
| Scheduled jobs (OPERATIONS.md section 4) | None |

## Open decisions

| Decision | Issue |
|---|---|
| Whether a login may write rows as `memory_agent` through `set role` | #70 |
| Whether the handler check stays tied to the attribute's name | #53 |
| Whether Hermes's pins are installed with hashes | #63 |

## Known gaps in the guides

- ARCHITECTURE.md 4.3 and OPERATIONS.md section 7 mix this repository's migration numbers with the
  previous repository's (#56).
- Two refusals on `schema_level` and the missing-database check have no test (#57).
