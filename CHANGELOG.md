# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.3] - 2026-12-28

### Added

- **Total Processing** - `/status` shows a Total Processing block. It gives the processing time, the turn count and the token count for this session. It also gives the same totals for all sessions. The save file carries the all-time totals. Pause time is not counted. The line "run time" is now "uptime".
- **MCP status while connecting** - the status bar shows `mcp..` while the MCP servers connect.

### Fixed

- Reasoning text and the answer no longer run together on one line in plain-text mode (`--pretty off`). A blank line and a label always separate them.
- `/model` now gets the model list from the provider before it shows or selects models. This means newly added models can be selected without restarting agent13.
- The MCP connected message no longer shows a backslash before the closing bracket.
- A tool call that misses an argument now names the missing argument and lists the arguments that arrived.
- Cancelling the ask-user panel now ends the turn correctly.
- The Other field in the ask-user panel has a text cursor. You can move the cursor and edit the text. (and paste into it)

### Changed

- The command tool is now named `run_command`. This is less confusing for smaller models based on the evidence from hundreds of runs.
- The central pins file is no longer read. Pins are stored in the project file only.

## [0.7.2] - 2026-12-20

### Added

- **Ask-the-user tool** - The agent can ask you a question with a selection panel. The panel shows the question, the choices, and the recommended choice. Use the arrow keys to move, Space to tick a choice, and Enter to answer. There are "Other" and "Cancel" rows.
- **Project-local pins** - Tool and MCP pins are saved in `<project>/.agent13/pins.toml`. They are migrated from the central file at startup. Renaming the project folder no longer loses the pins.

### Fixed

- A failed tool call now counts as a failure in the `/tools` stats.
- If a model response breaks during a tool call and nothing was delivered, agent13 retries once. If the retry fails, the turn parks.
- Stream-captured command output now shows the complete output. The truncation marker now reports accurate totals.

### Changed

- The status bar shows a grind countdown (`grn:`) instead of the task duration (`dur:`).

## [0.7.1] - 2026-12-09

### Added

- **Reasoning control** - `/reasoning <level>` sets the effort level that the agent sends to the backend. The levels are `off`, `none`, `low`, `medium`, `high`, `xhigh` and `max`. A `?` before a message sends one quick turn at the configured quick level. If the model has a `:nothink` variant, the quick dial uses it, so the base model cache stays shared.
- **Per-project tool and MCP pins** - `/tools on|off|reset <name>` and `/mcp on|off|reset <server>` change one project only. `/tools configure` and `/mcp configure` open a panel, and you tick the rows that you want. Tab completion lists the names. A change applies at the next message.
- **Reasoning tool-call gate** - `[context] tool_calls_in_reasoning` sets what happens when a model writes a tool call in its reasoning text. The values are `off`, `notify` (default) and `execute`. The `--tool-calls-in-reasoning` flag and the `/tool-calls-in-reasoning` command set the value too.
- **Restart owner tag** - the chain record marks each next action as `(USER)` or `(AGENT)`. A restarted session reads the tag, so it does not change the task by accident.
- **Carried item flags** - the record marks a "for you" item when the truth file changed after the entry.

### Fixed

- The 0.7.0 wheel did not start on a new install. A newer version of the HTTP client rejected the timeout object that agent13 gave it. agent13 now builds the timeout with the OpenAI library's own class, and the wheel pins the HTTP client to a compatible version.
- A refused or aborted backend request now retries three times. If the retries fail, the turn parks and `/resume` continues it. The turn no longer ends as if the model had finished.
- `/quit` after `/pause` could stop the agent with the CPU at 100%. The agent now leaves the polite lock wait when it stops.
- `/delete q` on the last queued item now returns the agent to idle. It no longer stays paused with an empty queue, and the status bar no longer shows a stale queue count.
- `/delete q` during a polite lock wait now ends the wait immediately. It no longer continues until the other agent releases the lock.
- `--continue` and `/load` now replay only the recent window of messages, not the full history.

### Changed

- The live chat now keeps 80 messages. The old limit was 40. Use `/rebuild` to show all messages, or `/rebuild N` to only include the last N messages
- The command that folds the reasoning and tool widgets in the chat is now `/thinking`. It was `/reasoning`. The new `/reasoning` command sets the effort level.
- `/remove-api-reasoning` now takes `on`, `off`, `pin` and `unpin`, like the other commands. A bare command shows the current state.

## [0.7.0] - 2026-11-26

### Added

- **Factory mode** - `/grind <duration> [goal]` arms a goal window. The agent keeps working instead of idling, and asks you only when a decision is yours. `/grind off` stops the window and keeps the goal text; `/grind clear` forgets the text.
- **Mind-map tools** - `read_map`, `edit_map`, `create_map` and `check_map` read, edit, create and validate `.itmz` (iThoughtsX) mind maps. Topics have short addresses; long text is paged with `text_offset`.
- **Default-skills sync** - new and updated bundled skills install at startup. Skills you modified are never overwritten. `/skills refresh` re-syncs on demand; add `-y` to overwrite your changes.
- **Five new default skills** - grilling, retro, project-cleanup-audit, project-folder-structure and project-improve-architecture. Updated: create-agents-md, deep-researcher, get-new-skill and manage-skills. (some adapted from Matt Pockocks skills)
- **Queue promotion** - an empty `!` or `!!` promotes the newest queued message to a steer.
- **Pause bell** - a pause now rings the terminal bell (respects `--bell off`).
- **Mid-session clock** - the model learns the current time during the session, not only at startup.
- **Task clock** - the status bar shows the task duration (`dur:`). It survives wrap-ups and excludes pause time.
- **Status bar colours from config** - `[ui]` keys set the bar and context-warning colours. The context segment turns yellow at 80% and red at 90% of the threshold.
- **Auto-save on idle** - `[auto_save] idle_seconds` (or `--auto-save-idle`) writes the daily save once after an idle period.

### Fixed

- Terminal focus: the input cursor hides when the terminal loses focus, and the TUI skips the blur repaint if you are using tmux. 
- `@path` completion keeps the directory level when you cycle, and typing a directory name no longer drops it from the path.
- The total processing time in `/status` is now correct across status changes.
- The context estimate in the status bar is now correct after `/load` and `/clear`.
- Polite mode: `/polite off` ends a lock wait instead of winning it later, and the TUI clears its wait overlay when a wait ends without the lock.
- `/pause` now works while a message is queued but not yet started.
- Windows: the updater and the sandbox decode subprocess output as UTF-8 or the OEM code page, not the locale code page.
- The command tool no longer gives its child process the TUI's stdin. A child could close the TUI's file descriptors.
- Auto-context always points the agent at its records after a restart.
- The startup record now carries every topic the last handoff named, and a wrap-up can no longer quote the agent's own next step as a user instruction.
- Batch mode (`-p`) now honours `--journal` and the `--auto-context-*` flags.

### Changed

- The truth file has a new format: topics with numbered addresses, a cap of 48 topics, and an Open tickets section the agent re-ranks (a line starting `h.` records its own re-rank decisions). A wrap-up ends with a machine-readable handoff, and the next session loads a topic index plus the tickets instead of the whole record.
- The word "Interrupt" is now "Steer" in the interface text.
- The TUI keeps at most 40 chat messages as live widgets, so long sessions stay fast. You can always bring them all into the chat with a `/rebuild` command.
- All slash commands share one registry, so each command behaves the same in the TUI and the REPL. `/pretty` is removed from the TUI (markdown always renders), and `/upgrade` is removed from the TUI (use `agent13 --upgrade`).
- The command tool accepts timeouts up to 1200 seconds and explains the seconds unit in its errors.

## [0.6.0] - 2026-10-11

### Added

- **Degeneration guard** - when a stream ends on a token cap or a wall of whitespace, agent13 nudges the model to continue; it stops and saves a snapshot once the nudge cap is reached
- `/chain` - a manual chain restart (wraps up if the records are stale, then clears and re-injects them); it carries manually-loaded skills, and `/chain no-skills` drops and forgets them
- `/wrapup` - a manual journal + truth update without compaction, with an optional project name
- `/new_session` and `/rebuild [N]` replace `/clear all` and `/clear N`
- Session chain count and start time are now persisted and shown in `/status`, and in the status bar as `trn:totalchains:chainssincelastturn:turncount`
- When a chain of auto-context restarts is exhausted, a persistent footer explains that the turn stopped and the context was compacted, and that sending a message continues
- `--focus` at startup inserts the truth document and the last journal entry into the session
- `/focus` now reports its state in the info pane like the other state commands (with no argument it shows the current name), and the effective focus name is shown in the status bar and `/status`
- Reasoning and tool widgets are folded by default (configurable via `[ui]`, CLI flags, and `/reasoning` + `/toolview`); folded widgets show a one-line "what" (the command/file, or the first line of thought), falling back to a short scalar argument when a tool has no string argument
- The interactive update prompt now shows the what's-new changelog since your last update
- The `--auto-context-threshold` flag accepts a `k` suffix (e.g. `180k`), matching the slash command
- Over-long tool output is now bounded, with the excess spilled to a temp file; `/status` shows a bounded count in the Tools section
- The TUI shows an "MCP servers connecting..." line while a connection cycle is in progress

### Fixed

- A TUI crash where a journal reflection leaked a stream-end marker into the reasoning tokens
- Journal reflection now runs after resumed incomplete turns
- Dark blue toasts and the spinner are now a brighter blue, so they're readable in dark mode
- A `/status` crash on older saved sessions
- Remote shell auto-detection (positive-only probes), fixing macOS detection issues and related TUI crashes
- The command tool's 120-second REPL stall on Windows (stdin is now discarded and line endings normalised for byte-exact output)
- The command tool's Windows run-mode now uses a temp `.ps1` script, fixing a stdin-steal that produced empty output
- Switching models with `/model` re-grounds the token count
- The auto-context staleness check now uses a history-shrink test (replacing the character-based ceiling), fixing a threshold misfire
- The token count is re-grounded after compaction, with a guard against stale grounding that caused spurious wrap-ups
- `/pause` during a polite-mode lock wait now pauses the turn instead of interrupting it

### Changed

- `/status` now documents the TUI status bar, MCP connection state, and the bounded tool-output count
- Durable records (focus and notes) are re-injected automatically after compaction
- Chain restarts are now mechanical - a pre-baked intro replaces the previous AI summary call, and they carry the turn-start instruction verbatim as a standing intent
- `/focus` applies immediately rather than being queued, so a name set mid-turn takes effect before the auto-context wrap-up
- The focus name is now persisted in context saves.
- Manual `/compact` now derives bridge eligibility from history and uses the bridge summary produced by a wrap-up; the `report_and_compact` auto-compact produces a short bridge summary
- The `--report-and-compact` flag is renamed to `--auto-context-action` (`compact` | `report_and_compact` | `none`)
- Agent turns now wait for MCP servers to connect (and reconnect) before starting, and the status bar refreshes when the connection finishes
- The command tool's guidance now steers away from nested here-strings and inline base64 (use `remote_put`) and prefers non-interactive command forms
- The `context7` skill was removed and the `humaniser2` skill was upgraded
- The post-turn auto-context decision (reason, chain, chain used) is now logged
- Improved the prompts used for chain restarts and the degeneration nudge

## [0.5.1] - 2026-09-24

### Changed

- fix(windows): close subprocess transports + kill children on cancel across sandbox, remote exec/transfer, MCP shutdown
- minor prompt change that permits compaction prompts to use a project name if stated

## [0.5.0] - 2026-09-24

### Added

- **Auto-context** - a new system for keeping long sessions usable (renamed from auto-compact / stop-and-report). When the context nears its limit, agent13 wraps up its work, writes a running journal of the session, compacts the context, and carries on with the task from a compact summary of the current state - so long work keeps going without losing track
- `/auto_context_action` - set the auto-context action (`compact` | `report_and_compact` | `none`) from the REPL or TUI; bare command shows the current value
- Per-project pinning for devel mode - devel mode can now be pinned per project so it auto-applies when you start in that directory; sandbox and devel pins now live together in `~/.agent13/pins.toml` (if you have existing sandbox pins in `~/.agent13/sandbox-pins.toml`, rename the file and add a `[sandbox]` header)
- Remote command tool v2 - file transfer to/from remote hosts, detached long-running remote jobs that survive the ssh session (on Windows via a scheduled task), and guaranteed encoding
- `/status` additions - chain count in the status bar and a settings block showing the auto-context configuration

### Fixed

- TUI "Event loop is closed" error on the first message - the TUI now creates its own client in its own event loop
- Corrupt or truncated images no longer kill the turn - they're detected up front and reported as a text note instead
- Windows `--upgrade` - the helper now moves the whole tool directory to get past the directory lock, fixing stuck updates
- Pausing and resuming mid-turn - the status bar now reports WAITING instead of sticking on IDLE
- The Ctx counter now drops immediately after compaction instead of showing the stale pre-compact count
- Empty LLM responses are retried on a fresh connection, and a stranded turn can be recovered with `/resume`
- After a restart, the agent continues the outstanding work instead of re-summarising
- Auto-context flags can no longer get stranded over the threshold after an interrupted turn

### Changed

- Auto-context new defaults: report-and-compact action, a chain of 3 turn restarts, and 180k threshold in the bundled starter config; the compaction check now happens before a turn starts, so it triggers when you continue rather than when a turn ends
- Chain restarts keep the compacted summary as the first message of the new conversation
- Minimum Python version is now 3.11 (the tomli fallback for 3.10 was dropped)
- Pinned `openai==3.13.0` and `httpx==0.28.1` - openai 3.x is in flux, so bump deliberately with a test run
- Saves can now be found and listed from two locations; `/status` counts are correct and failed completions are visible
- Config: documented `skill_paths`, `include_skills`, `bell.command` and MCP timeout keys; MCP `connect_timeout` default aligned to 300s
- `/status`, `/sandbox` and `/devel` now show the pinned value

## [0.4.2] - 2026-09-12

### Changed

### Added

- Add initial code for pipe mode: --io-format json NDJSON protocol (support for running in claude-like mode)
- Add built-in offline fake provider for NDJSON pipe testing

### Fixed

- fix: /pause /quit --continue /resume cycle - preserve mid-turn state on quit (StopReason)
- fix: isolate ssh child in own process group (no self-kill on remote timeout)
- fix(windows): sanitize bare save names to flat filenames
- fix: explicit UTF-8 on all file I/O - UnicodeEncodeError crash on Windows (cp1252 locale)

### Changed

- skill tool now ratchets on when you invoke a skill (`/skill-name`), enabling it for the rest of the session so the skill can load other skills by name. It's off by default (or on from the start with `--skills`)
- Auto-compact is now on by default (set to 220k with Qwen-3.8 in mind)
- config: stricter fail fast on invalid values during parsing
- sandbox: clarify /sandbox status - show Pinned yes/no instead of pinned mode value
- honour stop() in create_task→run window; centralize interrupt repair; move JIT repair to _llm_turn entry
- extract REPL wait_stream_exit() helper; headless exit uses StopReason.QUIT
- updated libraries in preparation for release

## [0.4.1] - 2026-09-03

### Changed

- various fixes to tests
- python version compatibility fixes
- deps: add tomli for python 3.10 (tomllib is stdlib only on 3.11+)
- tui: cancel MCP subprocesses synchronously on unmount to prevent "Event loop is closed" on fast quit
- added --skills to headless.py
- Add agent13 --upgrade option to update notice hint

## [0.4.0] - 2026-09-01

### Added

- feat: vision support - ToolResult, sidecar or native routing, images are stripped after turns to avoid context bloat
- feat: /compact now takes a focus param to steer compaction
- status bar now shows live context estimate (~N) at safe points, grounded once the next API call reports
- added auto-compact threshold: stops at safe point when context exceeds limit, then journals if you have enabled it, or falls back to full /compact otherwise
- Added experimental PyInstaller spec + docs for standalone Windows builds
- command tool can now direct-spawn PowerShell on Windows (pwsh 7+ preferred, 5.1 fallback)
- we now allow arguments on skill slash commands: /skillname <text> appends text after skill content
- Show "⚙ ..." placeholder when provider buffers tool calls

### Fixed

- fix: force UTF-8 on piped stdio on Windows (cp1252 locale broke non-ASCII output, e.g. /compact result line); CI default host c110→c122
- fix: handle stale files and symlinks in config dir creation
- fix: tool call widget is now created as soon as possible to give better chat window feedback

### Changed

- tui: /history - dim tool call preview (yellow label only)
- tui: colour user: green in /history group headers
- polite: "Rude mode enabled" when interval is 0 for polite mode (a bit of humour)
- pinned playwright in default config to avoid failure each time browsers update
- mcp: accept 2- or 3-value streamablehttp_client yield (mcp SDK 1.x/2.x)
- Widen batch-mode timing threshold 30s -> 120s: hang detector, not perf test
- Command tool: 120s default timeout, preserve partial output on timeout, stdin hint in message
- Status bar: compressed model name to stop long model names stealing too much real estate on status bar
- Polite lock: key by base model name (thinking suffix stripped), moved locks to ~/.agent13/locks/
- Remove vestigial --send-reasoning flag (dead code; within-turn reasoning always kept)
- Move history files into ~/.agent13/history/ subdir
- Robust config reading: repair BOM/UTF-16/ANSI files, clean one-line error for corrupt config
- bumped all dependant libraries
- docs: reorganised content based on feedback from manual testers
- 

## [0.3.3] - 2026-08-16

### Added

- Add per-project sandbox pinning via /sandbox pin|unpin
- Add trn: N turn count to status bar, hidden when zero
- Add /clear (display only), /clear all, /clear N, and /rebuild commands
- feat(tools): param combo tracking in /tools stats display
- feat(edit_file): greedy anchor inference for replace mode without find

### Fixed

- fix: close leaked async generators to prevent httpcore2 RuntimeError on event loop shutdown
- fix: close AsyncOpenAI client on batch/REPL exit to prevent httpcore2 generator errors
- fix: explicitly close LLM streams to prevent httpcore2 RuntimeError on event loop shutdown
- dependency fix for httpx
- fix(tui): escape external content in MCP system messages to prevent MarkupError
- fix(tui): refresh status bar immediately on /polite toggle
- Fix /clear N to not modify message history - display-only rebuild from last N turns

### Changed

- Simplify edit_file prompt: remove auto-indent hint, clean mode list
- Skip bell for /clear and /load - instant operations should not trigger WAITING→IDLE cycle
- minor prompt and doco changes

## [0.3.2] - 2026-08-07

### Changed

- Add bell support to REPL mode

## [0.3.1] - 2026-08-07

### Added

- Add [ui] cursor_blink config to stop idle terminal output (tmux activity)
- Add progress feedback to upgrade process (CLI + REPL)
- feat: make priming prompt optional via --priming-prompt flag (default off)
- Add --bell-command for external bell script, with /bell-command TUI command
- Add session_restore and compact_start debug events for KV cache analysis
- Add /compact command to collapse history into single summary pair

### Fixed

- Fix Windows Proactor pipe-closed ValueError during MCP shutdown
- Fix double checking message and restore HTTP status in upgrade download errors
- fix: re-key polite lock on /provider switch so coordination targets the new backend
- fix(tui): refresh status bar immediately on /journal and /devel toggle
- fix: suppress THINKING status for whitespace-only reasoning tokens
- strip journal anti-priming prefix from /retry text

### Changed

- upgraded libraries prior to release to avoid new CVEs

- Harden upgrade download against malformed content-length, restore PEP 427 comment

- Hide /quit from tab completions in favour of /exit

- /pause during polite wait pauses immediately instead of showing "next safe point"

- Rewrote journalled user messages with [previous user message] prefix to break reflection priming pattern
  
  ## [0.3.0] - 2026-07-29

### Added

- feat: add polite mode (--polite N) for multi-agent provider lock coordination
- feat: enable polite mode by default (interval 10s), --polite off disables
- feat: release polite lock during tool execution so other agents can use GPU
- feat: /polite with no args shows current status in yellow instead of red error
- feat: auto-show queue pane on pending items and polite lock wait
- feat: info pane toggles open/closed on Enter - press again to reopen last message
- feat: /snippet list re-reads snippets file before listing
- feat: Add priming pair to journal compaction to prevent reflection priming
- Add terminal bell feature: ring bell when turn exceeds N seconds (--bell, /bell, [bell] config)
- Add MCP SDK 2.0 fallback: auto-inject --with mcp<2 for uvx servers that fail on startup
- Use stable session date to prevent midnight KV cache invalidation
- /retry in TUI now loads last message into input for editing instead of auto-requeueing
- hide skill tool from LLM unless skills opted in
- implemented fail fast on config files
- added code to ensure default .env
- updated sandbox to include ~/Library/Cache
- added git-core to seatbelt settings

### Fixed

- --mcp now works in batch (-p) mode; was silently ignored outside TUI
- (windows) replace pgrep with psutil in MCP crash-reconnect test
- lint cleanup - fix NameError in /load, restore shadowed status tests
- auth-fail still prompting for model; drop (1-0) from empty-range delete errors
- fixed dur: disappearing after turn: (was last:) make turn_end() return duration, use dur: label for idle state
- fixed --continue bug when paused
- fixes for path traversal
- fix for stale final token bug
- fixed history formatting due to tool call text with newlines
- fixed queue item numbering
- added status bar refresh after clearing pause state
- fix for mcp connection persistence
- fixes for pause/continue/resume
- fixed duplicate asyncio task when resuming
- fix for resume when continuing a paused session
- fixes for uvx mcp version 2 issues

## [0.2.1] - 2026-06-23

### Changed

- windows update fix
- changed `/sandbox none` to `/dandbox off` for consistency
- changed /delete command to use python slice format
- added cwd to system prompt and fixed local save names

## [0.2.0] - 2026-06-22

### Added

- added --read parameter to allow reading files into user message from command line
- @filename.txt now inserts file into context
- REPL mode (--repl) with optional --output file for screen reader support
- allowed alias name to provider number so `/provider 6:nothink` works
- lots of new tests to improve coverage
- load and save support for filenames with full path and extensions
- rollback to write_file tool and normalised rollback paths for all edit tools
- /cwd command

### Changed

- fix for @ expansion to correctly handle tilda in path
- fix for path suffix bug when filename specified including extension .ctx
- fix for fallback save location when swapping save modes
- fixed command timeout messages
- fix for word count issues when journaling
- fix Windows drive-letter paths in @filename expansion
- fix CR detection in _is_probably_text and clean up test imports
- fix to sanitise tool call arguments before adding to message history
- general code refactor and DRY fixes for repl mode
- fix for pause and !!messages not correctly setting work_started
- fix for streaming widget early finalisation
- fix for when removing empty reasoning widgets
- fix for a snapshot bug
- tidied up /history display truncation and newline issues
- fix for tools not showing when other content present in assistant response
- changed default save location to under local directory (added config parameter)
- improved UX message sequencing for when pressing ESC
- moved tools status display into devel mode
- fix for spurious cancellations
- fix for chat window disconnecting if error inside _process_tokens
- trimmed AGENTS.md
- changed skill licenses to MIT

### Removed

- removed limit on number of allowed tab completions
- removed redundant commands table from ARCHITECTURE.md

## [0.1.13] - 2026-05-19

### Changed

- added Textual screen shot to doco
- reverted the code that pauses after error
- added previous turn count to /status for loaded sessions
- changes to dur: in status bar to remain as last: when turn ends
- added /status command
- tps calculation finetune to avoid inaccurate assessment for short messages
- updated AGENTS.md with information about ./utils/analyse-debug.py
- fixed reasoning widget collapse to only trigger on header click
- fixed journal loop issue when skills loaded
- Readme fixes and tweak to release script
- fix tab completion for names with spaces
- fix for tab completion regression

## [0.1.12] - 2026-05-13

### Changed

- updated libaries
- manual improvements to README.md and USER_GUIDE.md
- renamed researcher-deep skill to deep-researcher
- further fixes to update code
- fixed windows inplace update to fix permissions issue

## [0.1.11] - 2026-05-05

### Added

- added extra debugging for journalling issues
- added /prompt tab completion and default prompts

### Changed

- fixed --continue to re-read saved token count
- fixed journalling to detect and preserve loaded skills correctly

## [0.1.10] - 2026-05-03

### Changed

- changed autoupdate to use correctly named wheel in a temp dir
- updated getting started guide
- fix to release script to ensure correct markdown
- fixes and improvements to update system
- modified release script to avoid putting tags on devel branch

## [0.1.9] - 2026-05-03

### Changed

- Fixs to release script
- removed unused user-invocable skill feature and doco
- removed allowed_tools experimental code from skills
- updated changelog generation to be standards compliant
- refined the deep-researcher skill
- added quickstart to user guide
- updated readme with all options
- renamed --prompt-name to --system-prompt
- added clipboard options to select between OSC-52 and system
- added auto update feature using github releases

## [0.1.8] - 2026-04-30

### Changed

- Updated release script and github actions script with pip-audit
- Updated pip in github actions before running audit

### Security

- Added SECURITY.md

## [0.1.6] - 2026-04-30

### Added

- Initial release - no git tag associated with this tag, so no assets built
- Core agent with event-driven architecture
- Textual-based TUI (studio mode)
- Batch mode for one-shot prompts
- Tool system with auto-discovery and tool groups
- Built-in tools: read_file, write_file, edit_file, command, square_number, skill
- Headless mode for debugging
- Configuration via TOML with multiple provider support
- Streaming LLM responses
- prompt_toolkit-compatible history
- Comprehensive test suite
- Debug logging infrastructure
