# Turnbook in Rust: replaced one part at a time

Status (2026-11-09): stage 3 is implemented and validated locally behind `core: true`.
Stage 4 remains incomplete; its native sharing prototypes are not a product cutover.
Python remains the default; no push, tag or release was performed. Earlier checkpoints below
retain their historical boundaries; the final stage-3 section records current ownership.

## Why

Measured on the user's 4-core Windows PC (2026-11-04):

- **Startup.** A memory server takes ~7 s before it answers `initialize`: the MCP SDK imports in
  4.4-5.6 s (it loads its client side too), Turnbook's modules in 1.5 s. Codex does not wait for
  a server that is not `required`: its first turn ran with **no Turnbook tools** (no work board,
  no rules), and LongMemEval runs failed the same way ("brain_understand isn't available").
  `required = true` makes Codex wait, but then a broken Turnbook stops Codex from starting.
- **Install.** Python 3.10+, pip/uv and a model download; the plugins need `uvx`. Every step is a
  place a first-time user stops.
- **Per message.** The hook is a fresh Python process per message (~0.1-0.4 s with the service,
  1-2 s without), plus a Python process per app for the memory server (~31 MB each idle).

What Rust does **not** change: the embedding model and the librarian run on onnxruntime (C++),
search on SQLite (C). Their speed and accuracy stay the same; only the glue around them gets
faster (the pure-Python loops of the re-ranker and the pool code: tens to hundreds of ms).

## Shape

Today every app starts `python -m turnbook.mcp_server` (its own store connection, its own
search code) and `turnbook-hook` per message; the capture service (`turnbook-capture run`) holds
the warm index, the embedder and the librarian, and answers the hook's "context" over
`multiprocessing.connection` (pickle: Python only).

Target: **one brain process, thin fronts.**

```
apps ──stdio MCP──► turnbook (Rust, ~5 MB, answers at once) ─┐
apps ──hook──────► turnbook-hook (Rust)                       ├─JSON over 127.0.0.1──► brain service
                                                             ─┘   (token file, user-only)  (the capture
                                                                                            service: store,
                                                                                            index, models)
```

The fronts hold no memory and no model: they answer `initialize` and `tools/list` from the tool
schema shipped inside the binary, and pass `tools/call` and hook requests to the brain service.
One copy of everything heavy, for every app (today each memory server opens the store and may
load its own copies).

## Stages

Each stage ships on its own; the Python it replaces stays as the fallback until removed.

1. **Fronts (this design).** `turnbook` (MCP stdio) and `turnbook-hook` in Rust, talking JSON to
   the Python capture service, which gains a JSON endpoint running the same tool functions it
   imports today. Startup: instant; Codex sees its tools on the first turn without `required`.
2. **Search and store core.** SQLite (rusqlite), word search, the embedder and the librarian on
   onnxruntime (`ort`) with `tokenizers` (the same tokenizer.json files), fusion and re-ranking.
   The brain service moves to Rust; Python keeps capture only.
3. **Capture.** The eight apps' transcript readers, the document and code watchers, masking and
   `<private>` (their tests are the spec: real transcripts in fixtures).
4. **The rest.** Sharing across PCs (sync folder, Postgres hub, encryption), team projects, the
   installer and app configs, `turnbook-view`. Then Python leaves the product; research and
   training stay in Python.

## Stage 1 in detail

**Brain service JSON endpoint (Python, in the capture service).**
- Listens on 127.0.0.1, port and a random token in `~/.turnbook/brain.json`, readable by the user
  only (as `embedder.json` is today). Every request carries the token; anything else is closed.
- Requests are JSON lines: `{"op": "tool", "name": "brain_context", "args": {...}}`,
  `{"op": "hook", "agent": "codex", "event": "UserPromptSubmit", "payload": {...}}`. The answer is
  the tool's structured result, or the hook's app-shaped JSON, exactly what Python returns now.
- Tools run through the same functions `build_server` registers (no second implementation):
  the service builds the server once and calls its tool handlers.
- Deadlines: the hook's 3 s as today; a slow tool is answered "busy, try brain_recall" rather
  than held.

**`turnbook` (Rust, MCP stdio).**
- Answers `initialize` (with the server instructions) and `tools/list` from data embedded at
  build time: a JSON file the Python server writes (`turnbook --dump-tools`), so names,
  descriptions and schemas cannot drift. The user's rules, which the descriptions carry today,
  come from the service on `tools/list` when it is up.
- `tools/call`: forwarded to the service. Service not running: start it (as `ensure_service` does
  now) and wait up to a few seconds; still down: a plain error naming `turnbook-install`.
- Size target: a few MB, no runtime dependency.

**`turnbook-hook` (Rust).** The same arguments as today (`turnbook-hook <agent> <event>
[plugin]`), the same stdout shapes per app. Records for apps without their own transcript
(Gemini CLI, OpenCode) are appended by the binary itself (a file write), so capture never depends
on the service being up; context comes from the service, empty when it is not.

**Packaging.** Built in CI for Windows x64, macOS arm64/x64, Linux x64/arm64. Stage 1 ships the
binaries inside the existing PyPI wheel (as `ruff` and `uv` do), so `pip install turnbook` and the
plugins' `uvx` keep working while Python still runs the brain. A standalone installer comes with
stage 4.

## Proof of sameness

Most product tests drive the server through MCP (`mcp.Client`) or run the hook as a process. They
gain a switch to run against the Rust binaries instead; a stage ships only when the whole suite
passes both ways. Real-app checks as on 2026-11-02/04 (`research/tikitaka_smoke.py`): Codex
continues from "이어서 해줘" on its first turn with no `required`.

## Done (2026-11-04)

- `src/turnbook/brain_service.py`: the JSON endpoint in the capture service, opened before any
  model loads. Mutual HMAC proof (tags "client"/"server", the token never sent), 4 MiB lines,
  10 s per line, 16 connections, 4 writes at once ("not_started" when full, before anything
  runs), an id reserved before it runs and answered once (a lost reply asked again gets the
  first answer). Tools through `server.call_tool` (the SDK's validation and result shape).
  brain-meta.json per store (`db:<path>`), refreshed at start, after brain_remember/forget and
  every minute (a rule saved through the Python server shows too). The capture service's
  embedder lent to it: no second model.
- `native/` (Rust, GNU toolchain): `turnbook-mcp` (475 KB) answers `initialize` in 0.08 s
  (Python ~7 s), tools from brain-meta.json or the schemas built in (dumped from an empty home,
  no build-machine rules or CLIs), a fresh line per call (a kept one was closed while the user
  read), an uncertain write never resent; starts the capture service (TURNBOOK_PYTHON) when
  unreachable, every minute. `turnbook-hook`: records Gemini CLI's turns with `<private>`
  stripped (same results as privacy.py), a reply once, the brain_forget marker; memory and
  SessionStart from the service within 3 s, nothing (at once) without it; silent when the
  installer's hook exists and it is the plugin's copy.
- Installer: registers the native fronts when shipped (`turnbook/bin/`, or TURNBOOK_NATIVE_DIR),
  Python otherwise; either kind of hook recognised as ours (one entry after any rerun).
- Real apps (research/tikitaka_smoke.py --native, no `required`): Codex, told only "이어서
  해줘", claimed the board's tasks Claude left, finished them, ran the tests and kept the
  brain's rule on its first turn. With the Python server it had no Turnbook tools at all.
- Tests: tests/test_brain_service.py, test_native_front.py, test_native_hook.py, test_install.
  CI: .github/workflows/native.yml (Windows, macOS, Linux).

- Fixed after Codex's stage-1 review and the real-app run: a new session's "where it left off"
  read the service's own TURNBOOK_DB, not the store asked about (a new Claude session started
  with no board; now it names the board's tasks with no tool call); the hook's 3 s hold while
  the answer is awaited (on Windows the cloned socket needs its own timeout); the service is
  started from the user's home with the front's Turnbook home made absolute (a project's
  `turnbook.py` is never imported); every app starts it, captured or not; the installer replaces
  a capture service from before the endpoint.

- OpenCode's plugin calls `turnbook-hook opencode recall` when shipped: rules and memory in
  ~0.15 s (research/opencode_native_smoke.py; Python per message took 1-2 s).
- publish.yml: one wheel per platform with `turnbook/bin/` (Windows x64, macOS arm64/x64, Linux
  x64/arm64 static musl) beside the pure wheel (any other platform: the Python fronts). Checked
  locally: a win_amd64 wheel installed into a fresh venv registers the native fronts.

- Gemini CLI for real (research/gemini_native_smoke.py, its own throwaway home): the rule kept,
  the memory used, both sides recorded with `<private>` left out, brain_recall through the Rust
  front.

Left for stage 1 (accepted, same as embedder.json): Windows ACL on brain.json beyond the profile's own.

## Stage 2 cutover (design, 2026-11-04)

One model copy, never two: the Rust core (`turnbook-brain`, native/core) loads the embedder and
the librarian once and the Python capture service stops loading its own.

- `turnbook-brain` listens on 127.0.0.1 with the same handshake as brain.json (HMAC both ways,
  JSON lines), its port and token in `~/.turnbook/core.json` (user-only). Ops: `embed` (texts,
  query or passage: unit vectors), `rank` (the librarian's scores), `context` (the hook's
  packet). Per store it keeps the pieces (topped up by revision, rebuilt when a turn was
  forgotten) and the vector cache (read again when index.json changes, as Python does).
- The Python capture service, with `"core": true` in ~/.turnbook/config.json: starts
  `turnbook-brain`, its embedder encodes through the core (the cache stays Python's: it still
  embeds new turns and writes them), brain_service's `context` and the librarian's `rank` go to
  the core. Core down or older: everything as today (Python's own model).
- Off by default until a week of real use; then on; then stage 3.

Built (2026-11-04): `src/turnbook/core.py` starts the core (stdin kept open: it ends with the
service), LocalEmbedder.CORE encodes through it (a backlog in fours, so a question never waits
behind a 32-text chunk: the core runs one encode at a time), the librarian's scores and the
capture service's packet come from it, Python's librarian is not loaded beside it. Checked on
a throwaway home (research/core_mode_check.py, 6/6): 40 turns embedded with no model in the
Python process, the librarian's scores, the packet equal to Python's, Python taking over when
the core is gone. publish.yml builds turnbook-brain into each platform wheel (SQLite compiled
in; on Linux a glibc 2.35 build, since it loads onnxruntime at run time, so those wheels are
tagged manylinux_2_35); native.yml runs the word-search and re-ranker checks on three systems.
Real apps on the core (research/tikitaka_smoke.py --native --core, 11-04 night): the rule
saved, a new Claude session told where the work stood with no tool call, Codex finishing the
board's tasks from "이어서 해줘" with the rule kept, Claude handing Codex the review: 4 of 4.
Memory: the core process with the model loaded 203 MB; the same model in a Python process adds
233 MB to it. One copy instead of two is the saving, not the language.

Session start and rules in the core (11-05, `session.rs`): hook.left_off and user_rules ported
(rules replaced, withdrawn, project-only; the board's open tasks; the folder's last session
across apps, Windows spellings and POSIX paths): 8 of 8 packets and the rules line the same
(research/rust_session_check.py). The native hook asks core.json first, brain.json after: with
"core": true no Python runs on a message or a session start. Real run (11-05, tikitaka --core):
a new Claude session told the board's tasks from the core alone; Codex finished them (once it
did not open with the rule, though the instructions carried it: seen before only as model
variance); Claude's `codex exec` waited for a permission the headless run cannot give. `chrono` crashed the core at start
on this PC's GNU build (its Windows imports): the local time comes from --utc-offset instead.

### Tool cutover working tree (2026-11-05, Codex; commit gate pending)

- `brain_work_status`: `research/rust_tools_check.py` checks the SDK text and structured result
  byte-for-byte on a disposable store (empty board, folder tasks, open_elsewhere, rules, task
  names, relative/normalised paths). Missing/old board schemas defer to Python for migration;
  malformed SDK argument types also defer instead of changing validation errors.
- The MCP front asks core.json for schema-declared reads, then brain.json on any failure.
  Writes go straight to Python, retaining the existing uncertain-write protection.
  `tests/test_native_front.py` exercises success, unsupported/other-store/panic/closed replies,
  a missing endpoint and a single write that never reaches the core.
- `recall.rs` ports gather, recent/since/around, assistant answers, scopes, the two time bounds,
  entity history, source neighbours, the recall policy, time-ordered packets and capture
  warnings. Memory rows now include their complete stored/default profiles. Shared-folder/hub
  configurations (including TURNBOOK_CONFIG) return unsupported, leaving shared_sync to Python.
  Unhandled ISO spellings and SDK coercion/error cases also defer to Python. `temporal.rs`
  uses civil-date arithmetic, with leap-day/year-boundary, precision and clock tests, avoiding
  new Windows clock imports.

`research/rust_recall_check.py` compares Korean/English argument combinations and native-front
fallbacks on disposable stores, optionally `--librarian`. Raw memory similarities allow 1e-6
(the existing float32 reduction limit); packet text and other fields must match. With the
librarian, the reference scoring finishes before the core is asked: a core deadline fallback
must equal Python with reordering disabled. The product's 1.5 s limit remains unchanged.

The full-suite/commit gate is **not met in the restricted execution environment**: its
PostgreSQL tests cannot start pg_ctl (`could not create restricted token: error code 87`).
The default pytest temp/cache paths also had access-denied errors; validation uses a fresh
workspace-local temp/cache instead. Do not treat the separate PostgreSQL-free regression run
as the full suite. These changes remain uncommitted until the full suite passes.

Local validation: board 15/15 (14 byte-equal results and schema delegation), recall/context
177/177 without the librarian and 177/177 with it (8 verified deadline fallbacks); core service
7/7; Rust temporal tests 3/3. The PostgreSQL-free regression run passed 282 tests and 10 subtests,
with 13 PostgreSQL-dependent tests explicitly deselected; the 4 native-front tests are included.
The native Rust privacy test and full-repo Ruff also pass; five pre-existing formatting errors
were corrected without changing runtime logic.
After that formatting, the affected service/private-block/native-front checks passed again
(17 tests, 10 subtests).
Comparison logs are under `.turnbook-handoff/rust-validation-20261105/` (ignored local artifacts).

## Stage 2 local write tools (2026-11-05)

- `brain_remember`: local memory/profile rows, canonical SHA-256 fingerprints, fact keys,
  supersession and forgotten-id refusals, recursive secret/private masking. Unsupported SDK
  coercions, old store schemas, uncommon Unicode/ISO paths and oversized JSON numbers defer
  before opening a writer. The checked-in masking patterns are compared with Python's.
- `brain_work`: assign/claim/checkpoint/pause/complete/clear, immediate transactions, revisions,
  assignees, fixed dependencies and dependency revisions/cycles, completion checks, and takeover
  using the owner's captured turn and transcript mtime. Old/malformed boards defer to Python.
- `brain_forget`: the same gather/10 masked candidates, followed by selected-id deletion,
  derived/promoted memories, tombstones, FTS/associative erasure, secure_delete and WAL flushing.
  Staging transcripts, an existing outbox, or pending sharing-deletion jobs defer before erase.

Every shared-folder/Postgres configuration defers all three writes, as does another store.
Only these three writes reach the core through the MCP front. Unsupported/other_store/
not_started means nothing ran and permits Python fallback; a broken reply, panic or unknown
failure after sending a write never resends it. The core retains 512 completed write answers
by request id and refreshes its pieces after each write.

The capture process still owns asynchronous indexing and brain-meta.json. Before remember or
forget the core authenticates its `write_support` capability, then sends `write_maintenance`
after committing; this schedules the existing indexer and metadata refresh without replaying
the tool or loading another model. An old/unavailable capture process makes these writes
unsupported. Work packets need neither maintenance operation.

`research/rust_write_check.py` uses two identical disposable stores and real BrainService
calls/background indexing. It compares every table, including FTS shadows and sqlite_sequence,
and the SDK structured result/text after each sequence. Generated memory ids, save/work/index
timestamps and the two scratch store paths are mapped explicitly. Memory/profile/engram
fingerprints are independently verified before mapping and rehashed after mapping.

Validation: write 78/78 (39,669 row comparisons, all 25 tables), recall 177/177, packet 28/28,
session 8/8, core service 7/7; the requested native-front/native-hook/brain-service pytest run
passed 19 tests. Both release builds and changed-file Ruff pass, every required command exits 0.
Full logs and Korean report: `.turnbook-handoff/rust-write-validation-20261105/report.md`.
Full PostgreSQL regression remains the coordinator's check; no real Turnbook home, push, tag
or release is involved.

## Stage 3 capture, first part (2026-11-05)

This is the initial reader checkpoint. The later stage-3 completion section supersedes its
remaining-Python ownership list.

- Masking/privacy: `redact.rs` now exposes Python's `(text, redaction_count)` and
  `preserve_source`, retaining the stage-2 recursive-write API and explicit Unicode
  refusals. The existing native private-block implementation is shared with capture.
  `research/rust_capture_check.py` reads every string literal in the test fixtures
  (fixtures are inline, not a separate directory) plus deterministic generated keys,
  tokens, passwords, Korean, nested/unclosed private tags and code spans/fences:
  49,272 text/count pairs byte-equal, zero fallbacks on that corpus. The comparison
  driver loads no model and accesses only its supplied fixture text.
  Gate: write 78/78 (39,669 rows), recall 177/177, packet 28/28, session 8/8,
  core service 7/7; automatic-capture/native pytest 17 passed. BelowNormal,
  single-job build and sequential checks; no long evaluation job started.
- Claude Code/Codex readers: `native/core/src/capture.rs` reads complete JSONL lines,
  discovers session/cwd, extracts speech and work summaries, masks text, binds turn ids,
  and computes complete-line/retry cursors. The existing `"core": true` switch and a
  live `LocalEmbedder.CORE` select the authenticated `capture` op; an old/dead core,
  another store, a large plan (2 MiB), unsupported Unicode or JSON forms defer to Python.
  All files are prepared before any effects, so a lost plan cannot duplicate a write.
  `native_capture.py` retains Python's record/FTS/compression, clock normalization,
  sharing publish/forget callbacks, migration cleanup and atomic cursor commit. Folder
  enumeration/baselines and the service loop are still Python; no second model loads.
  The reader checker runs the same inline fixtures against the Python reader and a
  native reader into a scratch clone of the store, comparing every conversation column,
  FTS contents/shadows/token instances, result and cursor after each scan. It also covers
  partial baseline/last lines, growing/truncated files, compressed text, replay and
  forgotten-id reinsertion refusals. Old-release setup scans in two migration fixtures
  run their deliberately monkeypatched Python version; current cleanup is compared.
  Isolated gate: 30 fixture tests, Claude Code 20/Codex 23 paired scans, 2,185
  complete turn/FTS rows equal, including published turns; real authenticated endpoint,
  disabled/dead/old-core and lost-second-plan fallback checked. Write 78/78, recall
  177/177, packet 28/28, session 8/8, core service 7/7; automatic-capture/native
  pytest 21 passed. HOME/USERPROFILE/APPDATA/LOCALAPPDATA are scratch profiles in
  the final gate (see the initial test-isolation gap in docs/review.md).
- Other fixture-backed readers: Cowork and OpenCode reuse the Claude record parser;
  Copilot CLI uses its own session metadata, event ids and untransformed content;
  Cursor extracts user_query and its embedded clock, preserving per-file timestamps
  across passes and Python's restart behavior. Gemini hook records use the Claude
  shape with their own client prefix. All seven requested sources have inline fixtures;
  none of those sources is omitted. Hook records for other clients have no fixture-backed
  port in this stage and stay Python, even when that client's transcript reader is native.
  Python still owns Cowork's cached/long-path file listing, plugin/hook file expiry,
  baselines, migrations and record/erase/publish/FTS/compression callbacks. The document
  and code watchers, capture loop/scheduling and warm-up embedding remain Python.
  Final isolated gate: 12,367 privacy strings equal; masking 49,392 native text/count
  pairs equal and 76 explicit Unicode refusals (19 strings x four options). Reader
  fixtures 57/57; 103 paired scans across the seven sources, 7,739 cumulative full
  turn/FTS row comparisons plus cursor/publish equality. Write 78/78 (39,669 rows),
  recall 177/177, packet 28/28, session 8/8, core service 7/7; requested pytest 21
  passed, both release builds and changed-file Ruff passed. All final checks exit 0.
  Shared native private tags now also match Python's dotted/dotless I and information
  separator whitespace; these cases are included in the final privacy corpus.

## Stage 2 measured (2026-11-04)

research/search_profile.py: the hook's packet (inject.context) on throwaway stores of synthetic
turns, a hashed stand-in embedder (no model: Turnbook's own code only), 40 questions each.

| turns | median | p95 | word search (SQLite FTS) | meaning scan (numpy) | re-ranker (Python) | connections |
|---|---|---|---|---|---|---|
| 5,882 | 104 ms | 134 ms | 21 ms | 29 ms | 29 ms | ~30 ms |
| 55,882 | 278 ms | 325 ms | 154 ms | 68 ms | 26 ms | ~30 ms |

The synthetic text has 36 distinct words, so every turn matches every question: the word
search is its worst case here (the CI run on real LoCoMo + LongMemEval text: 116 ms for the whole
search at 55,882). What grows with the memory is SQLite's BM25 and the numpy product, both C
already; the Python around them (re-ranker, opening the store) stays ~55 ms at any size. Moving
search to Rust takes those ~55 ms off a message the model then answers for seconds: not felt.
Stage 2's reason is the install without Python (stage 4), not speed. The query embedding and the
librarian are onnxruntime in either language.

**First piece: the embedder (native/core).** `ort` 2.0 (load-dynamic: onnxruntime.dll found at
run time) and `tokenizers` (pure Rust, fancy-regex) give the same vectors as LocalEmbedder:
cosine 1.000000 on Korean, English and a 3,000-character text, query and passage prefixes
(research/rust_embed_check.py). Building on the GNU toolchain needs a dlltool for raw-dylib
imports: llvm-ar (from `rustup component add llvm-tools`) copied as llvm-dlltool.exe, passed as
`RUSTFLAGS=-C dlltool=<path>`; CI on MSVC needs none of this.

**Second: the store.** rusqlite on the store Python writes, read-only: the word search's SQL
(FTS5, BM25, Korean prefixes) returns the same turns in the same order
(research/rust_fts_check.py). With no C compiler here, SQLite is Python's own sqlite3.dll
(`native/core/build-local.sh`); releases compile it in (`--features bundled`).

**Third: search by meaning** (`native/core/src/meaning.rs`). The 500-character pieces, the cache
Python keeps beside the store (index.json + float32 rows, rounded through float16 as Python holds
them), the cosine and the best piece per turn: the same turns, order and similarities as
semantic_turns on a store the real model embedded (research/rust_meaning_check.py). An exact tie
between two pieces with the same text goes to the earlier piece (numpy's BLAS breaks it by
rounding noise).

**Fourth: words and the re-ranker** (`text.rs`, `rerank.rs`). search_terms (casefold, Korean
particles off), words_of, and rerank with the shipped weights: 200 of 200 random pools in the
same order, the same terms for Korean, English and mixed questions
(research/rust_rerank_check.py). `[^\W_]` is is_alphanumeric(): the same as Python's except a
few Indic vowel signs.

**Fifth: the librarian** (`librarian.rs`). The same candidate texts (date, who, the excerpt, 800
characters) and the same scores as librarian._score with the round2 int8 model, to the sixth
decimal (research/rust_librarian_check.py).

**Sixth: the hook's whole packet** (`memory.rs`, `packet.rs`). Saved memories (words, then
meaning; one entry per fact with its earlier values), the "stands out" bar, both searches, the
re-ranker, the librarian, the echo check (difflib's ratio, ported with its autojunk), the floors
and build_context_pack: 28 of 28 packets the same text as inject.context in the service, 14
questions (Korean, English, empty, a 1,500-character paste) without and with the librarian
(research/rust_packet_check.py).

## Not decided

- Whether the brain service keeps answering the old pickle protocol for older memory servers
  during the upgrade window (likely yes, one release).
- The hook's own timeout per app once the front is instant (today `within(DEADLINE, ...)`).

## Stage 3 나머지 capture 시도: 검증 실패, 미완료 (2026-11-05)

문서/코드 watcher의 Rust 계획 생성기와 Python 적용 경계를 구현했지만, 확장한 최종
행 비교에서 문서 `happened_at`이 Python과 1 microsecond 달랐다. 같은 행의 fingerprint도
달라졌다. 따라서 이 항목은 실패이며 커밋하지 않았다. 실패한 경로를 활성화한 채로
남기지 않도록 이번 시도의 제품 소스 변경은 복원하고, 전체 초안과 tracked diff를
`.turnbook-handoff/rust-capture-loop-20261105/`에 보존했다.

초기 비교는 23회 paired scan / 전체 테이블 669행 및 manifest/blob/patch 바이트 일치였다.
그 뒤 fixture를 CP949 문서까지 확장한 재검증은 첫 pass의 파일 시각 변환에서 실패했다.
Rust의 nanosecond→double→microsecond 변환과 Python `stat.st_mtime` /
`datetime.fromtimestamp`의 반올림 계약을 먼저 맞춰야 한다. 초기 성공을 최종 성공으로
취급하지 않는다. 새 Python 파일의 Ruff 검사도 18개 오류로 실패했다.

초기 회귀 gate는 capture 57 fixture / 103 paired scan / 7,739행, write 78/78 /
39,669행, recall 177/177, packet 28/28, session 8/8, core service 7/7, 요청 pytest와
문서/코드 pytest 합계 41개를 통과했다. core release 빌드 두 번도 성공했다. 이 결과는
새 watcher의 최종 실패를 대체하지 않는다.

나머지 loop/index/writer/vector-cache 코드는 **연결·빌드·검증하지 않은 초안**이다.
전체 loop/캐시 비교와 `core: true` run_forever 전환은 완료하지 않았다. 이 시도 때문에
기존 Python capture loop가 바뀌지 않았으며, 이전 stage 3 transcript-reader 경계도 그대로다.
공유 폴더/Postgres의 예외 경계를 승인된 구현으로 보고할 단계에도 이르지 못했다.
모든 실행 검증은 HOME, USERPROFILE, APPDATA, LOCALAPPDATA, XDG_CONFIG_HOME,
XDG_DATA_HOME, TURNBOOK_HOME을 빈 임시 폴더로 지정하고 BelowNormal에서 순차 실행했다.
검증 명령과 실패 fixture/시각, 로그, 한국어 상세 보고는 위 handoff 폴더에 있다.

### Stage 3 항목 1 완료: 문서/코드 watcher (2026-11-05 재검증)

위 시도의 문서 시각 결함을 수정했다. `stat`의 float는 정수 초에
`nanoseconds * 1e-9`를 더해 구성하며, datetime 변환은 그 float의 소수 부분만
1e6으로 곱해 ties-to-even 반올림한 뒤 초 넘김을 처리한다. 전체 epoch에 1e6을
곱하거나 nanosecond를 잘라서는 같은 값이 나오지 않는다. 이전 실패 stamp
`1793853673447750500`을 고정 fixture로 포함했다.

`research/rust_watchers_check.py`: CPython과 100,290개 시각 비교 일치(Windows C
runtime이 지원하지 않는 28개는 제외), .5 microsecond 경계/초 넘김/현대 epoch 포함.
24회 paired scan, 전체 테이블 733행과 manifest/blob/patch 바이트가 일치한다.
문서 CP949/BOM/private block/편집/복원/삭제 및 코드 baseline/심볼/diff/랜덤 변경을
검증한다. core가 살아 있고 설정이 `core: true`일 때 계획 생성은 Rust가 맡고,
계획 적용이 시작되기 전의 실패만 기존 Python watcher로 돌아간다.

release 빌드와 기존 capture/write/recall/packet/session/core-service 비교가 모두
exit 0이며, 요청 pytest와 문서/코드 pytest는 41 passed, 변경 Python Ruff도 통과했다.
로그는 `.turnbook-handoff/rust-stage3-finish-20261105/item1-*.log`에 있다.
이 항목의 통과는 아직 연결하지 않은 loop/캐시/콜백/스위치의 통과를 뜻하지 않는다.

### Stage 3 항목 3 완료: capture 저장/삭제 콜백

loop의 선행 의존성인 저장/삭제 콜백을 먼저 분리했다. `capture_writer.rs`는 Python과
같은 정규화/fingerprint/재저장/forgotten-id 거부 및 SQLite/FTS 트랜잭션을 수행한다.
삭제는 기존 core 삭제 경로를 재사용하고 파생 메모리와 associative 인덱스도 지운다.
압축 BLOB의 바이트 일치를 위해 개발 빌드는 C zlib(`TURNBOOK_ZLIB`, 기본 시스템
라이브러리)를 사용하며, bundled 기능은 flate2의 C zlib backend를 선택한다.
이번 검증은 개발 빌드의 C zlib 경로에서 수행했으며 bundled 빌드를 검증했다고
주장하지 않는다.

공유는 `capture_companion.py`와 기존 인증된 BrainService의 `capture_sharing` 연산에
남긴다. 이유는 sealed folder/Postgres transport, offline outbox, durable 삭제 전파를
중복 구현하지 않고 기존 `sharing`/`forget`의 동작을 그대로 재사용하기 위해서다.
로컬 save/delete는 공유 companion 없이 실행 가능하다. companion은 다른 store를 거부한다.

`research/rust_capture_callbacks_check.py`: 19회/전체 919행 일치, 압축 BLOB·FTS
shadow·재저장·tombstone·파생 인덱스 삭제 및 공유 publish/sync/삭제 전파를 통과했다.
기존 6개 비교 스크립트, watcher 비교, Ruff, pytest 41개도 모두 exit 0이다.
로그: `.turnbook-handoff/rust-stage3-finish-20261105/item3-*.log`.

### Stage 3 항목 2 완료: native capture loop와 캐시

core의 인증된 `capture_start`/`capture_status`가 스캔·코드/문서 주기·cursor commit·
associative 색인·경고/상태 쓰기·embedding warm-up을 실행한다. OS 잠금은 기존
Python fasteners와 양방향으로 충돌하며, 중복 실행을 거부한다. BelowNormal/nice 10,
4개 단위 model mutex 양보, backlog 인코딩 시간만큼 쉬기, 512개 batch/10분 recheck,
60초 pull, 코드/문서 주기 및 status 쓰기 억제를 유지한다.

`research/rust_capture_loop_check.py --vectors`는 Python의 실제 유한 `run_forever`와
native 주기 판정을 같은 임시 source/state 경로에서 비교한다. 18회 pass 사이에
추가/편집/삭제/부분 JSONL/만료/forget/quiet 해제/고장 cursor/복구/idle을 포함하여
전체 29,229행과 cursor·상태·경고·산출물이 같다. cache의 key/차원/model/generation과
float32 행 바이트 14개도 정확히 같다. 벡터 비교는 현행 Python core-client writer와
같은 native encoder를 공유한다. 생성 blob 파일 이름과 프로세스/실행 시간은 비교에서
분리한다. `rust_capture_service_check.py`는 실제 core scheduler의 잠금·우선순위·PID
정리·동시 embed를 확인하고 추가로 32행과 실제 캐시 바이트를 비교한다.

캐시 unit은 pacing·4개 단위 encode·미완료 tail 정리·generation fence·부분 batch
재개·손상 prefix 복구를 검증한다. 실제 filesystem `stat` 1,024건도 추가 검증해
100,290개 float/datetime 사례와 함께 일치했다. 기존 6개 비교, callbacks/watcher,
Ruff, pytest 41개도 exit 0. 로그: `rust-stage3-finish-20261105/item2-*.log`.
기존 reader의 명시적 호환 경계와 자동 capture 스위치 연결은 다음 활성화 항목이다.

### Stage 3 항목 4 완료: `core: true`가 실제 loop를 실행

서비스 시작 시 전역 설정의 `core`가 실제 JSON `true`이고 지원하는 core가 있으면
`run_forever`는 native scheduler를 시작하고 완료/재시작만 감독한다. Python의
`run_once`와 embedding loop는 실행하지 않는다. 미설정/false는 기존 Python 경로를
유지하며, 오래되거나 없는 core도 그 경로를 유지한다. 시작 응답이 유실된 경우에는
소유한 child를 종료하고 기다린 뒤 Python으로 돌아간다. 이미 수락한 native loop의
runtime 오류는 두 번째 loop를 시작하지 않는다. migration 재시작은 child 종료와
기존 서비스 잠금 해제 후 수행한다.

현재 경계는 다음과 같다.

- Rust: source 발견/열거, baseline, 문서/코드 watcher, pass/주기/경고/status,
  저장/로컬 삭제/FTS/색인/cursor, warm-up·pacing 및 vector cache 쓰기.
- Python: SDK/설치/model 파일 준비와 과거 reader 호환성을 유지하는 부수효과 없는
  준비·마스킹 adapter. 명시적으로 거부하던 조합 문자/Unicode IGNORECASE/JSON
  surrogate·NaN 입력만 이 경계를 사용한다. 준비 adapter의 store/state writer는
  메모리 내 계획만 수집하며 DB와 cursor를 쓰지 않는다. native pass 외부에서는
  기존의 명시적 fallback 계약을 유지한다.
- 공유 folder/Postgres, 암호화, offline outbox와 삭제 전파는 기존 Python transport다.
  공유 삭제의 local erase+durable 전파 job은 기존 한 트랜잭션을 보존하므로 그 묶음은
  companion에서 실행한다. 로컬만 쓰는 삭제는 core가 수행한다. 이전 reader 프로세스
  검사와 migration 모델 경로 준비도 companion에서 필요할 때만 호출한다.

최종 `rust_capture_loop_check.py --vectors`는 희귀 Unicode/JSON, 문서/코드 마스킹,
과거 cleanup까지 확장한 18 pass의 전체 29,958행과 cache 16개 float32 행/키가 정확히
일치한다. `rust_capture_service_check.py --switch`는 실제 격리 설정 파일의 true와
core 키 미설정을 사용해 native/기존 loop 선택을 확인한다. 요청한 6개 비교는 모두
exit 0이고, 변경 Python Ruff, 요청 pytest와 문서/코드 검사는 51 passed다. 최종
전체 release bins/examples와 cache unit도 exit 0이다. Windows 개발 빌드에서 검증했으며
bundled 빌드와 새 Postgres 통합 실행은 하지 않았다. 보고서와 모든 gate 로그:
`.turnbook-handoff/rust-stage3-finish-20261105/`.

## Stage 4 verification attempt (2026-11-09; uncommitted)

The November 6 stash and sharing-folder drafts were reviewed and the two relevant Rust
integration files restored from the stash without popping it. The Windows raw-read IPC
planner still refuses production authority (`windows_atomic_scope_unproven`). Its socket
and deterministic OS fixtures ran with 21 tested and 8 skipped cases; this proves the
reported fallback/fixture behavior, not successful Windows production folder sharing.

Separate native prototypes implement the persisted HKDF/Fernet format, folder append/read,
record import, cursor/pending updates, tombstones, outbox/staging cleanup and durable deletion
jobs, plus the Postgres table transport through libpq. They are exercised by
`research/rust_sharing_native_check.py` and `research/rust_sharing_pg_check.py`; the scripts
explicitly describe their narrower prototype scope. They are not connected to the product's
sharing companion. A passing prototype comparison therefore does not complete stage 4 item 1
or 2, or authorize an item commit. Drafts and exact gate results are preserved in
`.turnbook-handoff/rust-stage4-20261109/`.

`core: true` still needs Python at run time in these concrete paths:

- `native/src/mcp.rs::start_service` starts `python -m turnbook.capture_cli run`;
  `native_capture.py` supervises the native process through Python `BrainService`.
- `core.py::start` migrates the store and locates/downloads model files and onnxruntime through
  Python. Native writes still ask `BrainService` for `write_support`/`write_maintenance`.
- `capture_compat.rs` asks the Python companion for unsupported preparation, cleanup and
  masking; `capture_loop.rs` also uses it for sharing, packing compatibility and model migration.
- `sharing.py`/`forget.py` still own product folder/PG selection, sealing, queues, propagation,
  history transfer and hub lifecycle/TLS; the new native prototypes do not replace those calls.
- `project_brains.py` and the team/hub CLI remain Python; team projects are not ported.
- `install.py`, startup registrations, model preparation and uninstall remain Python. The
  installed OpenCode plugin still executes `turnbook.inject` through its Python placeholder.
- `turnbook-view`, `turnbook-forget`, `turnbook-hub` and legacy Python console aliases remain
  Python entrypoints. Standalone native installation and viewing have not been implemented.

Python is thus still a product dependency, not confined to research. No stage-4 item is marked
complete or committed by this attempt. The active Step A evaluation and its files were left
untouched; native builds used `-j1`, seven empty temporary profile roots and BelowNormal.

### Stage 4 item 1 product connection (2026-11-09)

The preceding attempt is historical. `sharing_service::Sharing` now owns the configured
folder's publication, full import, tombstones, offline outbox and durable deletion retries.
`capture_loop` calls it directly instead of the Python sharing companion. Core MCP memory
writes publish through it; recall pulls before reading; deletion uses the same native cleanup.
The authenticated `sharing` operation binds its store and destination to trusted settings,
rejects another store and ignores request-supplied roots. The old Windows raw-byte planner
gate is unchanged; the product record importer does not expose raw file reads over IPC.
`rust_sharing_core_check.py` compares the actual controller with the Python reference, while
`rust_sharing_native_check.py` checks the underlying persisted format and failure recovery.
Python remains necessary for startup, maintenance and the other paths listed above; this
item alone does not remove that dependency. PostgreSQL product wiring is the next item.

### Stage 4 item 2 PostgreSQL connection

The same sharing controller now selects folder, PostgreSQL URI, gm1 code or an existing local
PostgreSQL runtime. PG batches use the folder importer with hub-specific sequence cursors and
null marks. Native outbox publication and durable deletion jobs connect with libpq directly.
The native local-host path initializes and starts a cluster, creates the non-superuser personal
role/database, upgrades trust to SCRAM, and reuses its password file on subsequent starts.
Connection codes select a reachable address and save the pinned certificate with verify-ca.
Programs/libpq must be present in the configured runtime or library search path; provisioning
downloads and network-facing team setup are separate from these tested core operations.
The scratch PostgreSQL comparison includes the product controller, a 2,001-row backlog and
native/Python local-host reuse. Model loading was unnecessary for these gates.

### Stage 4 item 3 team ledgers

The core now handles `brain_checkpoint` through native local/PG ledgers, and the MCP front
routes the operation to the core. Per-project keys and the original hub SQL/RLS definitions
remain authoritative. Native ledger methods cover checkpoints, instructions, memberships,
audit, binding, links and migration; `turnbook-hub` covers operator commands and TLS hosting.
The native certificate path uses PostgreSQL's OpenSSL library and fixed-arity key generation
APIs. It does not start Python. Chat-side access changes retain the terminal confirmation
contract. The Python hub CLI delegates when core is enabled and the native binary is shipped.
The publish workflow includes the binary; no publish workflow was run for this work.
The comparison exercises 19 SQLite and 39 PG operations, legacy migration, role revocation,
certificate properties and a live disposable native host with a Python TLS client.

### Stage 4 native installer
`turnbook-install`/`turnbook-uninstall` 네이티브 바이너리는 현재 Python이 지원하는 앱 설정을 작성하고 제거한다. 기존 Python CLI의 패키지·모델·서비스 bootstrap은 별도 잔여 경로이며 앱 설정 동등성 범위에 포함하지 않는다. PostgreSQL 프로그램과 libpq는 SHA256으로 고정한 배포 파일을 Python 없이 준비한다.

### Stage 5 최종 Python 런타임 의존 목록 (2026-11-09)

앞선 시도와 항목별 설명은 진행 이력이다. 현재 상태는 아래 목록을 기준으로 판단한다.

<!-- python-runtime-inventory:start -->
Windows x64의 core=true 네이티브 설치 경로는 Python 없이 전체 인수를 통과했다. Python은 아래의 연구/학습 및 선택적 fallback에만 남는다.

| 범주 | Python이 남는 파일/경로 | 조건 |
| --- | --- | --- |
| `research-training` | `research/rust_no_python_check.py`, `research/rust_*_check.py`, 연구·학습·평가 스크립트, `src/turnbook/understanding.py` | 비교용 Python 참조와 실험/학습이다. understanding은 기본 native tools에 없고 TURNBOOK_UNDERSTAND 실험 플래그에서만 사용한다. |
| `fallback` | `native/src/mcp.rs`, `pyproject.toml`, `src/turnbook/install.py`, `src/turnbook/capture_cli.py`, `src/turnbook/core.py`, `src/turnbook/native_capture.py`, `src/turnbook/opencode_plugin.js` 및 기존 Python 구현 | 바이너리가 없거나 core를 선택하지 않은 환경, 이미 실행 중인 legacy 서버 및 명시적으로 Python/pip console 진입점을 사용하는 경우의 선택적 호환 경로다. 정상적인 core=true 네이티브 설치는 이 경로를 요구하지 않는다. |

서비스 lock/start/supervise/restart, DB bootstrap/migration, 모델 선택·다운로드·경로, 고정 SHA256 ORT 준비, background index와 rules/tools/session metadata, Unicode masking/prepare/cleanup, packing 확인 및 모델 전환 준비, OS autostart와 설치·제거는 Rust에서 수행한다. OpenCode는 설치된 native hook을 호출한다.

`research/rust_python_runtime_check.py`는 이 목록과 소스 호출 경계의 일치만 검사한다. `research/rust_no_python_check.py`는 빈 임시 프로필과 복사한 native 실행 파일/모델/ORT/native DLL, 실제 Python이 없는 PATH, TURNBOOK_PYTHON unset, native 실패 sentinel 및 자식 프로세스 감시 조건에서 설치부터 제거까지 검증한다. 2026-11-09 이 전체 인수가 종료 코드 0으로 통과했으며 Python 실행 실패 sentinel은 시도 기록이 없고 자식 Python 프로세스도 발견되지 않았다. 개발 빌드의 SQLite/zlib도 Python과 무관한 native DLL 파일로 임시 bin에 제공했다. Mac/Linux 실기 실행은 이 Windows PC에서 수행하지 않았다.
<!-- python-runtime-inventory:end -->

### Stage 5 항목 1 완료 (2026-11-09)

- 네이티브 서비스 잠금, start/supervise/restart/stop과 PID 정리를 구현했다. core=true이면 MCP front와 pip capture entrypoint가 네이티브 supervisor를 선택한다.
- benchmark 종료 표식 확인 후 모든 실행을 빈 임시 HOME/USERPROFILE/APPDATA/LOCALAPPDATA/XDG/ TURNBOOK_HOME에서 BelowNormal로 수행했다. core/front release 빌드(-j1), rust_startup_check.py 비교(exit 0), 관련 pytest 30개, Ruff가 통과했다.
- 비교는 Python 서비스 잠금과 상호 배제, 중복 시작 차단, worker 강제 종료 후 재시작과 명시적 restart/stop을 실제 모델로 확인했다. 증거는 .turnbook-handoff/rust-stage5-20261109/item1-*.log에 있다.
- 항목 2~6의 초안과 전체 no-Python 인수 스크립트는 준비했으며 항목별 검증/커밋은 아직 남았다. 위 Stage 4 목록은 최종 인수 통과 후 갱신한다.

### Stage 5 항목 2 완료 (2026-11-09)

- 새/구형 SQLite 스키마와 content_z·work_items 마이그레이션을 네이티브 시작 경로에 연결했다. 모델 preset/환경/파일/구형 메모리 선택, 다운로드·캐시·실패 정리, 분리 tensor symlink 준비를 Rust가 처리한다.
- ORT 1.23.2의 OS/아키텍처별 공식 archive SHA256을 고정하고 Python onnxruntime 패키지 없이 다운로드·추출·재사용한다. 명시적 ORT_DYLIB_PATH와 실행 파일 옆 라이브러리를 우선한다.
- 격리된 BelowNormal 실행에서 release 빌드(-j1), rust_bootstrap_check.py(신규/구형 DB와 48개 모델 선택), rust_model_bootstrap_check.py(HTTP 실패/재시도, 캐시, split tensor, 경로 탈출 거부), rust_ort_check.py(공식 archive와 추출 라이브러리 바이트 동일), 관련 pytest 8개 및 Ruff가 통과했다. 증거: .turnbook-handoff/rust-stage5-20261109/item2-*.log.

### Stage 5 항목 3 완료 (2026-11-09)

- 쓰기 후 인덱싱·vector warmup과 rules/tools 메타데이터 게시를 Rust background worker가 담당한다. live meta/maintenance 상태, folder 상태·reindex, code_activity의 필터·diff·명시적 UNKNOWN 응답을 연결하고 필수 Python write_support/write_maintenance 호출을 제거했다.
- 격리된 BelowNormal release 빌드(-j1), rust_maintenance_check.py 24개 출력 비교, rust_write_check.py 78개 쓰기 순서/39,575개 행/모든 26~27개 SQLite·FTS 테이블 및 독립 fingerprint 검증, 관련 pytest 34개와 Ruff가 통과했다.
- 쓰기 비교는 양쪽의 같은 초기 backlog를 먼저 처리해 temporal edge가 생성되는 순서를 맞춘 뒤 실행했다. Python이 지연 생성하는 빈 optional table은 네이티브 eager bootstrap과 같은 초기 fixture로 만들며 실제 행 차이는 무시하지 않는다. 증거: .turnbook-handoff/rust-stage5-20261109/item3-*.log.

### Stage 5 항목 4 완료 (2026-11-09)

- Unicode 단어/숫자 문자 범위와 Python IGNORECASE/공백/단어 경계, Luhn 숫자 변환을 Rust로 옮겼다. 전체 CPython 문자 범위 snapshot과 경계 전환을 검증하며 반복 정규식은 캐시한다. 캡처 prepare/cleanup, lone surrogate의 '?' 치환, nonfinite JSON metadata, 이전 reader packing 확인, 모델 전환 준비가 네이티브 경로를 사용하고 capture_compat companion 모듈은 제거했다.
- 실제 비교: rust_compatibility_check.py 13,500개 출력/횟수, rust_capture_check.py 49,892개 마스킹 출력과 7,739개 turn/FTS 행, rust_capture_loop_check.py 18회/29,958개 행, --vectors의 16개 float32 cache 행 바이트, rust_write_check.py Unicode 포함 79회/40,200개 행이 일치했다.
- 격리된 BelowNormal release 빌드(-j1), 관련 pytest 29개 및 Ruff가 통과했다. Unicode action 경계 회귀 검사는 효과를 유지하면서 Python fallback이 0회임을 확인하도록 갱신했다. Windows 프로세스 목록은 UTF-8로 읽고 supervisor와 worker를 구분한다. 증거: .turnbook-handoff/rust-stage5-20261109/item4-*.log.

### Stage 5 항목 5 완료 (2026-11-09)

- turnbook-install 기본 경로가 스키마·모델·ORT 준비, OS 로그인 자동 시작 등록과 네이티브 서비스 시작을 수행한다. turnbook-uninstall은 서비스 종료 및 자동 시작 제거를 담당한다. --apps-only/--service-only/--no-start/--skip-model 범위를 구분하며 기존 Python installer는 사용 가능한 네이티브 경로로 위임한다.
- 선택한 TURNBOOK_HOME을 MCP와 hook 설정 및 로그인 실행 인수에 보존한다. Windows Startup shortcut과 Mac LaunchAgent/Linux desktop 등록 구현을 포함하며 이 PC에서는 Windows x64 동작을 검증했다. 네이티브 folder CLI는 새 폴더 암호를 터미널에 반환하고 다른 장치의 암호는 --folder-password-stdin으로 받는다.
- 격리된 BelowNormal release 빌드(-j1), rust_install_check.py의 모든 지원 앱 22개 파일 바이트 동일/반복 설치/외부 설정 보존/제거 비교, rust_install_bootstrap_check.py의 자동 시작 등록·반복 설치·기본 capture config·실제 모델/ORT 파일 준비·no-start·제거 비교, 관련 pytest 15개와 Ruff가 통과했다. 증거: .turnbook-handoff/rust-stage5-20261109/item5-*.log.

### Stage 5 항목 6 및 전체 인수 완료 (2026-11-09)

- OpenCode plugin은 존재하는 native hook을 우선 호출하고, 없을 때만 설정된 Python fallback을 사용할 수 있다. rust_opencode_check.py에서 packet/rules, transcript privacy와 assistant 기록이 기존 경로와 일치하며 native 경로에서 Python inject가 실행되지 않음을 확인했다.
- 최종 검증에서 발견한 Windows background 시작의 pipe handle 상속을 CLI/installer/MCP 경로에서 차단했다. core의 명시적 거부 뒤 같은 core를 두 번 호출하던 fallback 연결과 초기화 중 restart가 supervisor를 종료하던 경합도 수정했다. 쓰기의 응답 유실은 중복 실행하지 않는 기존 규칙을 유지한다.
- rust_no_python_check.py가 빈 프로필, native 실행 파일/모델/ORT/native DLL만 복사한 bin, 실제 Python 없는 PATH, TURNBOOK_PYTHON unset, 실패 sentinel과 자식 프로세스 감시 조건에서 exit 0이었다. 기본 설치의 서비스 시작, piped start/duplicate lock, worker 강제 종료 후 감독 재기동, 초기화 중 명시적 restart, MCP 자동 시작, fake OpenCode capture의 Python 행/fingerprint 동일, hook 및 recall/context/remember/forget/checkpoint/folder/code_activity, 두 번째 빈 프로필의 암호화 공유 import, viewer와 제거를 확인했다. sentinel 자체의 실패/기록을 먼저 검증했고 제품 실행 중 기록/프로세스는 0개였다.
- 마지막 core/front release 빌드(-j1), 관련 pytest 21개, 앱 설정 22개 파일 재비교, Ruff, rust_python_runtime_check.py와 OpenCode 비교가 통과했다. 마지막 전체 인수 프로필은 rust-no-python-ov7gc5c1이며 모든 증거는 .turnbook-handoff/rust-stage5-20261109/item6-*.log에 있다.
- 항목 1~6을 각각 통과 후 커밋했다. 위 inventory의 유효 범주는 research-training/fallback 두 개뿐이며 실사용 메모리/앱 폴더와 다른 worker의 librarian 파일은 수정하지 않았다. push/tag/release는 수행하지 않았다.
