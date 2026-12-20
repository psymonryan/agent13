# Agent13 User Guide

Complete reference for using Agent13 - configuration, tools, skills, TUI commands, and advanced features.

## Table of Contents

- [Quick Start](#quick-start)
- [Running Agent13](#running-agent13)
  - [TUI Mode](#tui-mode)
  - [Batch Mode](#batch-mode)
  - [Headless Mode](#headless-mode)
  - [Library Mode](#library-mode)
  - [Pipe Mode](#pipe-mode)
- [Command-Line Options](#command-line-options)
- [TUI Reference](#tui-reference)
  - [Key bindings](#key-bindings)
  - [Slash Commands](#slash-commands)
  - [Input Features](#input-features)
- [Configuration](#configuration)
  - [Provider Configuration](#provider-configuration)
  - [MCP Server Configuration](#mcp-server-configuration)
  - [Tool Filtering](#tool-filtering)
  - [Clipboard Configuration](#clipboard-configuration)
  - [Environment Variables](#environment-variables)
- [Tools](#tools)
  - [Built-in Tools](#built-in-tools)
  - [Tool Groups and Devel Mode](#tool-groups-and-devel-mode)
  - [Adding Custom Tools](#adding-custom-tools)
- [Skills](#skills)
  - [Skill Format](#skill-format)
  - [Default Skills](#default-skills)
  - [Creating Skills](#creating-skills)
  - [Managing Skills](#managing-skills)
- [Queue and Priority](#queue-and-priority)
- [Sandbox Modes](#sandbox-modes)
- [Session Management](#session-management)
- [Journal Mode](#journal-mode)
- [Working with a Focus](#working-with-a-focus)
- [Factory Mode (/grind)](#factory-mode-grind)
- [Auto-Context](#auto-context)
- [MCP Integration](#mcp-integration)
- [Troubleshooting](#troubleshooting)
- [Updates](#updates)
- [Snippets](#snippets)
- [Reasoning Token Control](#reasoning-token-control)
- [Prompt Management](#prompt-management)
- [History Management](#history-management)

## Quick Start

This guide is the reference. For the full setup (install, API key, config, first run) see the [README quick start](README.md#quick-start). Below: installing uv on other platforms, and uninstalling or updating.

### Install UV

Install uv using [the official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) - it has the command for your platform:

**macOS:**

```bash
brew install uv
```

**macOS (MacPorts):**

```bash
sudo port -b -N install uv
```

**Windows:**

```cmd
winget install --id astral-sh.uv
```

> ⚠️ **Pipe-to-shell installs** (`curl | sh`, `irm | iex`) are common but risky - a compromised URL or MITM attack can execute arbitrary code. Prefer a package manager or standalone installer. If you do use pipe-to-shell, inspect the script first and don't get comfortable making it a habit.

```cmd
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux:**

```bash
pip install uv
```

Or use `pipx` if you prefer:

```bash
pipx install uv
```

**Pipe to Shell Method:**

(Dangerous habit: see warning above)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install Agent13

Install the latest release:

```bash
uv tool install https://github.com/psymonryan/agent13/releases/download/v0.7.2/agent13-0.7.2-py3-none-any.whl
```

### Uninstall Agent13

```text
uv tool uninstall agent13
```

### Update Agent13

```text
agent13 --upgrade
```

Or, inside a REPL session:

```text
/upgrade
```

The TUI has no `/upgrade`: the startup check offers the update at the moment you learn about it, and `agent13 --upgrade` covers every other case.

## Running Agent13

### TUI Mode

The primary interface - a full-featured terminal UI (using Textual library) with streaming, queue management, and slash commands:

```bash
agent13 local
agent13 openrouter --model qwen/qwen3.8-Flash-Next
```

The TUI provides:

- **Streaming token output** - See responses arrive in real time
- **Reasoning display** - Collapsible view of model reasoning tokens
- **Queue management** - Submit multiple prompts, manage queue priorities, or bypass queue with an !!steer command for "inflight steering"
- **Info pane** - Context stats, model info, queue depth, token usage
- **Tab completion** - Slash commands, model names, file paths
- **Auto-save on exit** - Conversations saved to `.agent13/saves/` (local working directory)
- Manual save of entire session (-y to force over an old one)

![Textual TUI](images/Textual_TUI.png)

### Batch Mode

One-shot processing for scripting and automation:

```bash
agent13 local -p "Explain the event system" --pretty off
```

Batch mode processes the prompt, prints the response, and exits. Useful for:

- CI/CD pipelines
- Shell script integration
- Quick one-off queries
- Easy markdown output for copy and paste when rendering unwanted

`--mcp` works in batch mode too, letting scripts invoke MCP-provided tools (web search, fetch, deep research skills, etc.) and exit cleanly:

```bash
agent13 local --skills --mcp -p "Use the deep_research skill to investigate X and write findings to report.md"
```

MCP servers are auto-disconnected when the batch run exits.

### REPL Mode

For environments without a terminal UI (screen readers, SSH sessions, piping), REPL mode provides a simple readline-based prompt without the TUI:

```bash
agent13 local --repl
```

To capture the full chat transcript to a file - useful with a screen reader - add `--output` (which implies `--repl`):

```bash
agent13 local --output chat.md
# In another terminal pane: tail -f chat.md
```

In REPL mode, all `/` slash commands work as usual. Additionally, `@filename` expansion is available to inline file contents directly into your prompt (see [Input Features](#input-features)).

### Headless Mode (for self improvement)

Minimal event printer for debugging:

```bash
printf "hello\n/quit\n" | uv run headless.py local --model devstral2
```

Outputs structured events:

```text
READY
EVENT: STARTED
USER: hello
ASSISTANT: Hello! How can I help?
EVENT: STOPPED
```

### Library Mode

Import agent13 as a Python library for custom integrations:

```python
import asyncio
from openai import AsyncOpenAI
from agent13 import Agent, AgentEvent, AgentEventData, create_client

async def main():
    client = create_client("http://localhost:8012/v1", "your-api-key")
    agent = Agent(client, model="devstral2")

    @agent.on_event
    async def handler(event: AgentEventData):
        if event.event == AgentEvent.ASSISTANT_TOKEN:
            print(event.text, end="", flush=True)
        elif event.event == AgentEvent.ASSISTANT_COMPLETE:
            print()  # newline after response

    await agent.add_message("Hello!")
    await agent.run()

asyncio.run(main())
```

The `Agent` constructor accepts:

- `client: AsyncOpenAI` - API client
- `model: str` - Model name
- `system_prompt: str` - System prompt text
- `messages: list[dict]` - Initial message history
- `tools: list[dict]` - Tool schemas for function calling
- `execute_tool: Callable` - Tool execution function (sync or async)
- `journal_mode: bool` - Enable context compaction
- `remove_reasoning: bool` - Strip reasoning between turns
- `tool_calls_in_reasoning: str` - Tool calls in reasoning: `off`, `notify` (default) or `execute`
- `devel_mode: bool` - Show devel-group tools

### Pipe Mode

JSON stream protocol for orchestrator integration (e.g. OpenASE). Long-running process: reads NDJSON turn prompts from stdin, writes NDJSON stream events to stdout. Multiple turns per process; exits on stdin EOF.

```bash
agent13 <provider> --model <name> --io-format json
```

**Input** (stdin): one JSON object per line - a user turn:

```json
{"type":"user","message":{"role":"user","content":[{"type":"text","text":"Fix the bug in ticket-42"}]}}
```

**Output** (stdout): NDJSON events, one per line:

| Event       | When                                    | Key fields                                                           |
| ----------- | --------------------------------------- | -------------------------------------------------------------------- |
| `system`    | Once at startup                         | `session_id`, `data.model`, `data.provider`                          |
| `assistant` | Per step (text, tool call, tool result) | `message.content[]` with `text`, `tool_use`, or `tool_result` blocks |
| `result`    | Once per turn (success or failure)      | `is_error`, `result`, `usage`, `num_turns`, `duration_ms`            |

All events share `session_id` (stable UUID) and `type`. Diagnostics go to stderr.

Malformed JSON on stdin produces a `result` with `subtype: "invalid_input"` - the process continues.

```bash
# Quick test
echo '{"type":"user","message":{"role":"user","content":[{"type":"text","text":"Say hello"}]}}' \
  | agent13 local --model devstral2 --io-format json
```

Full protocol spec: `agent13-pipe-mode-spec.md`. Orchestrator usage guide: `docs/PIPE_MODE_USAGE.md`.

## Input Features

- **@filename expansion** (REPL mode) - Type `@path/to/file.txt` in your prompt to inline the file contents into your message. Supports `~/` home expansion and Windows drive-letter paths. Binary files are detected and skipped; text files are capped at 256 KB.
- **--read FILE** - Read one or more files into the user message before the prompt is processed. Works in any mode (TUI, batch, REPL). Useful for injecting context files without manual copy-paste.

## Command-Line Options

| Option                                                    | Description                                                                                                                                                                                               | Default               |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| `provider`                                                | Provider name from config or OpenAI-compatible URL                                                                                                                                                        | -                     |
| `--list-providers`                                        | List available providers and exit                                                                                                                                                                         | -                     |
| `--version`                                               | Show version and exit                                                                                                                                                                                     | -                     |
| `-p`, `--prompt`                                          | Run in batch mode with this prompt                                                                                                                                                                        | -                     |
| `--model`                                                 | Select model by name or number; with no value, lists models                                                                                                                                               | prompts interactively |
| `--system-prompt`                                         | System prompt to use                                                                                                                                                                                      | default               |
| `--sandbox`                                               | Sandbox mode (permissive-open, permissive-closed, etc.)                                                                                                                                                   | permissive-open       |
| `--pretty on\|off`                                        | Enable/disable markdown rendering (batch and REPL; the TUI always renders markdown)                                                                                                                       | on                    |
| `--debug`                                                 | Enable debug logging                                                                                                                                                                                      | off                   |
| `--tool-response raw\|json`                               | Tool response format                                                                                                                                                                                      | raw                   |
| `--mcp`                                                   | Connect to MCP servers on startup (TUI and batch modes)                                                                                                                                                   | off                   |
| `--skills`                                                | Show discovered skills in the system prompt and enable the `skill` tool                                                                                                                                   | off                   |
| `--journal`                                               | Enable journal mode (context compaction)                                                                                                                                                                  | off                   |
| `--auto-context-threshold N`                              | Auto-context token threshold for this run (k suffix ok, e.g. `150k`; 0 = disabled)                                                                                                                        | 220000                |
| `--auto-context-action compact\|report_and_compact\|none` | Auto-context action for this run (`none` = disabled)                                                                                                                                                      | from config           |
| `--auto-context-chain N`                                  | Auto-context chain (restarts per turn) for this run                                                                                                                                                       | 3                     |
| `--auto-context-nudge-cap N`                              | Degeneration guard: consecutive cut-off/empty outputs before the turn is stopped for this run (0 = off)                                                                                                   | from config           |
| `--auto-save-idle N`                                      | Write the daily auto-save once after N seconds with nothing to do for this run (0 = off)                                                                                                                  | from config           |
| `--remove-api-reasoning`                                  | Strip reasoning tokens between turns (API context, not display); overrides the pin and `[context]` config                                                                                                 | from config/pin       |
| `--tool-calls-in-reasoning off\|notify\|execute`          | Tool calls the model writes in its reasoning: `off` (do not scan), `report` (say so, never execute - default) or `execute`; overrides the pin and `[context]` config                                        | from config/pin       |
| `--reasoning collapsed\|expanded`                         | Initial fold state of reasoning widgets for this run (display only)                                                                                                                                       | from config/pin       |
| `--toolview collapsed\|expanded`                          | Initial fold state of tool call/result widgets for this run (display only)                                                                                                                                | from config/pin       |
| `-c`, `--continue`                                        | Continue from last auto-saved session                                                                                                                                                                     | -                     |
| `--devel`                                                 | Enable devel mode (show devel-group tools); also pinnable per project via `/devel pin`                                                                                                                    | off                   |
| `--spinner fast\|slow\|off`                               | Spinner style                                                                                                                                                                                             | fast                  |
| `--upgrade`                                               | Check for updates and apply, then exit                                                                                                                                                                    | -                     |
| `--clipboard osc52\|system`                               | Clipboard method for this session                                                                                                                                                                         | osc52                 |
| `--bell`                                                  | Bell threshold: N seconds (0=always), or 'off'                                                                                                                                                            | off                   |
| `--polite`                                                | Polite mode: N seconds poll interval or 'off'                                                                                                                                                             | 10                    |
| `--read FILE`                                             | Read file(s) into the user message before processing                                                                                                                                                      | -                     |
| `--focus NAME`                                            | Set the focus name at startup and, on an empty session, reads the durable records (records/NAME_current_truth.md + last journal entry) as the first turn - the model reads them and replies a minimal ack | -                     |
| `--repl`                                                  | Run in REPL mode (readline-based, no TUI)                                                                                                                                                                 | off                   |
| `--output FILE`                                           | Write REPL chat transcript to file (implies `--repl`) (the REPL still gets output for command responses)                                                                                                  | -                     |
| `--io-format text\|json`                                  | I/O format: `text` (default) or `json` (NDJSON pipe mode)                                                                                                                                                 | text                  |

## TUI Reference

### Key bindings

| Key                       | Action                                                                                |
| ------------------------- | ------------------------------------------------------------------------------------- |
| `Esc`                     | Interrupt current processing                                                          |
| `Ctrl+C`                  | Clear input field; quit if input is empty                                             |
| `Ctrl+D` / `Ctrl+Q`       | Force quit                                                                            |
| `Shift+Up` / `Shift+Down` | Scroll chat history                                                                   |
| `Ctrl+O`                  | Toggle collapse of most recent reasoning block                                        |
| `Ctrl+Y`                  | Copy full markdown of message containing selection (Select any text with mouse first) |
| `Ctrl+Shift+C`            | Copy rendered text selection                                                          |
| `Enter`                   | Submit input; close panes/modals on empty input                                       |
| `Tab`                     | Autocomplete; further `Tab`s cycle the entries at that level                          |
| `→`                       | Open a directory in an `@path` (at the end of the line)                               |
| Mouse drag select         | Auto copies selection to paste buffer                                                 |

### Status bar

The bar at the bottom of the TUI shows live session state. The left side carries the current status text, `provider/model`, the focus name (when set), and the queue count; the right side carries these fields (hidden while they have nothing to show):

| Field        | Meaning                                                                                                                                      |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `dur: H:MM`  | Time on the current task - it survives the wrap-up and chain restarts, excludes paused time, and freezes at idle so the finished task's total stays on screen |
| `grn: -H:MM` | Time LEFT in the `/grind` window. It REPLACES `dur:` while a window is armed (`grn: -0:43` = 43 minutes to go); `dur:` returns when it closes |
| `Ctx: N`     | Context size in tokens (`~` prefix = estimate; an exact grounded value shows without it)                                                     |
| `trn: A:B:C` | Auto-context chain budget : restarts used this turn : user turns in history. Hidden in a brand-new session; the budget persists across saves |
| `mcp: on`    | MCP servers connected                                                                                                                        |
| `jnl: on`    | Journal mode enabled                                                                                                                         |
| `pol: N`     | Polite-mode interval in seconds                                                                                                              |
| `Tools: S/T` | Tool successes / calls (devel mode only, after the first call)                                                                               |
| `tps: N.N`   | Recent output tokens per second                                                                                                              |

### Slash Commands

Commands are typed in the input field with a `/` prefix:

#### Session Control

| Command             | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| `/help`             | Show commands and keyboard shortcuts                        |
| `/status`           | Show session status, settings, and save info                |
| `/quit` `/exit`     | Exit the application                                        |
| `/clear`            | Clear the chat display (message history untouched)          |
| `/rebuild [N]`      | Rebuild chat display from history (optionally last N turns) |
| `/new_session`      | Wipe message history + display, start a new session         |
| `/save [name] [-y]` | Save conversation context to file (optional overwrite)      |
| `/load [name]`      | Load conversation context from file                         |
| `/cwd [path]`       | Show or change the working directory                        |

#### Model and Provider

| Command            | Description                                                   |
| ------------------ | ------------------------------------------------------------- |
| `/model [name]`    | Switch model; supports `:alias` suffix (e.g., `GLM:nothink`)  |
| `/model`           | List available models                                         |
| `/provider [name]` | Switch provider; supports `:alias` suffix (e.g., `6:nothink`) |
| `/prompt [name]`   | Switch system prompt                                          |

Note: both /model and /provider can use numbered or named models and providers. You can also swap mid-flight (useful when running low on context): `/pause`, then `/provider <name>` and/or `/model <name>`.

#### Queue Management

| Command              | Description                    |
| -------------------- | ------------------------------ |
| `/queue`             | Show queue status              |
| `/pause`             | Pause processing               |
| `/resume`            | Resume processing              |
| `/retry`             | Retry last interaction         |
| `/prioritise [id]`   | Promote queue item to priority |
| `/deprioritise [id]` | Demote queue item to normal    |

#### Display

| Command                               | Description                                                    |
| ------------------------------------- | -------------------------------------------------------------- |
| `/tool-response raw\|json`            | Toggle tool output format api request                          |
| `/spinner fast\|slow\|off`            | Change spinner style for slow connections (eg from your phone) |
| `/remove-api-reasoning on\|off\|pin\|unpin` | Strip reasoning between turns (API context, not display); no args shows status |
| `/tool-calls-in-reasoning off\|notify\|execute\|pin\|unpin` | Tool calls the model writes in its reasoning; no args shows status. See [Tool Calls in Reasoning](#tool-calls-in-reasoning) |
| `/reasoning [level]\|pin\|unpin\|quick [level\|:variant]` | Set back-end reasoning effort; `quick` is what `?` sends; no args shows both |
| `/thinking [hide\|show\|pin\|unpin]`  | Fold thinking widgets; no args shows status                    |
| `/toolview [hide\|show\|pin\|unpin]`  | Fold tool call/result widgets; no args shows status            |
| `/bell [N\|off]`                      | Show bell threshold, or set to N seconds / off                 |
| `/polite [N\|off]`                    | Show polite mode status, or set interval / disable             |

#### Tools and Skills

| Command                                | Description                                   |
| -------------------------------------- | --------------------------------------------- |
| `/tools`                               | Tool usage statistics for this session        |
| `/tools configure`                     | Choose this project's tools in a panel (TUI)  |
| `/tools on\|off <name>`                | Pin a tool on/off for this project            |
| `/tools reset <name>`                  | Clear the pin (inherit the config filter)     |
| `/skills [on\|off\|list\|status]`      | Toggle the skills list, or list the skills    |
| `/sandbox [mode]`                      | Change sandbox mode (tab-complete for modes)  |
| `/devel [on\|off\|status\|pin\|unpin]` | Toggle devel tool visibility, pin per project |

**Per-project tool pins.** The same idea as the MCP pins below, one level
down: a tool can be switched off for this project without editing
`enabled_tools` / `disabled_tools` in `config.toml`. `/tools configure` (TUI)
opens a panel with one row per tool; tick the ones this project should have and
press Enter. `/tools <tab>` lists the verbs and `/tools on <tab>` (or
`off`/`reset`) lists the tool names. Pins are EXACT tool names - no patterns -
and live in the project's own `.agent13/pins.toml` (`[tools]`).

The rows are the built-in tools AND the tools of the MCP servers that are
currently **connected** - a server's tools are only known once it connects.
An MCP tool is named by its full URI, `mcp://<server>/<tool>`: that is the name
the model is offered, so it is also the pin key, and
`/tools off mcp://windows/read_file` writes exactly that string. Completion
matches the part after `mcp://` too, so `/tools off web<tab>` finds
`mcp://web_research/web_search`.

Each row names who decided: `on (default)`, `off (global)` (the config filter
excludes it everywhere), `on|off (pinned)` (this project's pin, which wins in
both directions - a pinned `on` revives a tool the config disabled). A tick
that agrees with the config filter clears the pin, so a row always returns to
its default. A tool that is registered but not offered right now - its group
is out of mode (`/devel`, skills), or its MCP server is not connected - is
still listed and marked `not available`, so the row cannot claim a tool is on
while the model cannot call it. A pin whose name has since gone (its server
disconnected, the tool removed) is still listed too, so it can be cleared.

While a change is still waiting to be applied, the panel's footer says so: a
server ticked on in `/mcp configure` has no tools to list until it applies.

#### MCP

| Command                 | Description                                           |
| ----------------------- | ----------------------------------------------------- |
| `/mcp`                  | List servers, their tools and their per-project state |
| `/mcp configure`        | Choose this project's servers in a panel (TUI)        |
| `/mcp on\|off <server>` | Pin a server on/off for this project                  |
| `/mcp reset <server>`   | Clear the pin (inherit the global setting)            |
| `/mcp connect`          | Connect to configured MCP servers                     |
| `/mcp disconnect`       | Disconnect from MCP servers                           |
| `/mcp reload`           | Reload MCP server connections                         |

**Per-project server pins.** `/mcp configure` (TUI) opens a panel of the
configured servers with their state; tick the ones this project should use and
press Enter. The command forms do the same without the panel. Both tab-complete:
`/mcp <tab>` lists the verbs, and `/mcp on <tab>` (or `off`/`reset`) lists your
configured server names. A pin is stored
per project in the project's own `.agent13/pins.toml` (`[mcp]`), and the listing always names
its source - `on (default)`, `off (global)`, `off (pinned)` - so "off" is
never ambiguous.

**Changes apply on your next message**, not instantly: the tool list sits at
the front of the request, so the turn that applies a pin re-reads the full
context (one slower turn). Toggling several servers or tools in the panel
costs one such turn, not one per item.

#### Journal

| Command            | Description                       |
| ------------------ | --------------------------------- |
| `/journal on\|off` | Enable/disable journal mode       |
| `/journal last`    | Journal the last turn             |
| `/journal all`     | Journal all turns that used tools |
| `/journal status`  | Show journal mode status          |

#### Auto-Context

| Command                                                    | Description                                                                                                                                                                                                                                                               |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/auto_context_threshold [N\|0]`                           | Act when context exceeds N tokens (supports k suffix, e.g. `150k`; 0 disables); no arg = status                                                                                                                                                                           |
| `/auto_context_action [compact\|report_and_compact\|none]` | What to do at the threshold; no arg shows current value                                                                                                                                                                                                                   |
| `/auto_context_chain [N]`                                  | Restart the turn up to N times per turn after a compact (0 = none); no arg shows current value                                                                                                                                                                            |
| `/auto_context_nudge_cap [N]`                              | Degeneration guard cap: consecutive degenerate outputs before the guard stops the turn (0 = off); no arg shows current value                                                                                                                                              |
| `/wrapup [name]`                                           | Update the journal + current-truth files now, then idle (no compact); optional name sets the focus name                                                                                                                                                                   |
| `/chain [no-skills]`                                       | Manually restart the loop: wrap-up if stale, then clear history and re-inject the focus records (no compact; no AI call when the wrap-up is current). `no-skills` also drops manually-loaded skills from the restart and forgets them                                     |
| `/focus [name]`                                            | Set the focus name (no args shows current); on an empty history it loads the focus's records (truth file + last journal entry) into the session. Applied immediately, even mid-turn - a name set while a turn is running takes effect for the next wrap-up's record files |
| `/grind <dur> [text]`                                      | Arm a goal window (see [Factory Mode](#factory-mode-grind)): for the duration, the agent keeps working instead of idling, asking only when blocked. `off` stops the window and keeps the goal text, `clear` forgets the text too, no args shows the window                |

#### Other

| Command                      | Description                                            |
| ---------------------------- | ------------------------------------------------------ |
| `/history`                   | Show input history                                     |
| `/delete [h\|q\|s] spec      | name`                                                  |
|                              | eg: `/delete h last` `/delete q -2:` `/delete h 14:18` |
| `/snippet`                   | Manage text snippets (saved user messages)             |
| `/clipboard [osc52\|system]` | Show or set clipboard method (default: osc52)          |

#### Skill Commands

Each installed skill appears as a slash command. For example, a skill named `code-review` can be invoked with:

```text
/code-review
```

This sends the skill's content as a message to the agent. Invoking a skill also switches the `skill` tool on for the rest of the session, so the agent can then load other skills by name. The tool is otherwise off by default (or on from the start when you pass `--skills`); once on, it has no off-switch.

### Input Features

- **Tab completion** - Type `/` then `Tab` to see slash commands; complete model names, file paths
- **`@path` cycling** - `Tab` completes to the first match and then keeps walking the entries at that level (`Shift+Tab`/`Up`/`Down` too), so a directory never traps you; `→` at the end of the line opens a directory, and any edit ends the cycle. A path typed in full is left alone - `Tab` never replaces it
- **Priority messages** - Prefix `!` for priority, `!!` to steer
- **Multi-line input** - Use `^J`
- **Snippet expansion** - Save frequent prompts as snippets, invoke as `/snippet-name`

## Configuration

Agent13 is configured via `~/.agent13/config.toml`. On first run, a default config is created from the bundled template.

### Provider Configuration

```toml
[[providers]]
name = "local"                           # Short name used on command line
api_base = "http://localhost:8012/v1"    # OpenAI-compatible API endpoint
api_key_env_var = "OPENAI_API_KEY"       # Env var name for the API key
model = "qwen3-27b"                      # Optional default model
read_timeout = 2400                      # Optional: seconds to wait for tokens (default 2400=40min)
connect_timeout = 30                     # Optional: seconds for initial connection (default 30)
```

You can also use a URL directly as the provider:

```bash
agent13 http://localhost:8012/v1 --model devstral2
```

**Timeout tips:**

- Default `read_timeout` is 2400 seconds (40 minutes)
- Default `connect_timeout` is 30 seconds - increase to `60` for remote servers with cold starts
- If you see `ReadTimeout` errors, increase `read_timeout`

| Model type                           | Recommended `read_timeout` |
| ------------------------------------ | -------------------------- |
| Fast local (7B-14B)                  | `600`                      |
| Fast cloud (OpenRouter, OpenAI)      | `300`                      |
| Slower models (DeepSeek-R1, GLM-5.1) | `2400`                     |
| Slow local server                    | `2400`                     |

### MCP Server Configuration

```toml
# HTTP transport (remote server)
[[mcp_servers]]
name = "my_server"
transport = "http"
url = "http://localhost:8000/mcp"
enabled = true   # global default; "/mcp off my_server" overrides it per project

# stdio transport (local process)
[[mcp_servers]]
name = "web_research"
transport = "stdio"
command = "uvx"
args = ["web-research-assistant"]
env = { "SEARXNG_BASE_URL" = "http://searxng/search" }

# Per-server tool filtering
enabled_tools = []
disabled_tools = []
```

**Transport types:**

- `http` - Connect to a remote HTTP server
- `stdio` - Launch a local process and communicate via stdin/stdout

**Key fields:**

- `name` - Short alias (used in tool names as `mcp://name/tool`)
- `transport` - Transport type
- `url` - Base URL for HTTP transport
- `command` / `args` - Command to run for stdio transport
- `env` - Environment variables for stdio transport
- `enabled_tools` / `disabled_tools` - Per-server tool filtering (same pattern syntax as global)

MCP tools appear alongside built-in tools and are named with the `mcp://` prefix to distinguish them.

### Tool Filtering

Control which tools are active using patterns in `config.toml`:

```toml
# Whitelist: if non-empty, ONLY matching tools are active
enabled_tools = ["read_*", "edit_*"]

# Blacklist: applied when enabled_tools is empty
disabled_tools = ["square_number", "re:^tui_.*$"]
```

**Pattern syntax:**

- **Exact name**: `read_file` - matches exactly
- **Glob**: `read_*`, `tui_*` - shell-style wildcards
- **Regex** (prefix `re:`): `re:^tui.*$` - full match against tool name

Tool filtering applies to both built-in and MCP tools.

### Tool Output Bounding

Cap the size of a single tool result's text so one huge output can't blow up the context:

```toml
[tools]
max_result_chars = 30000   # 0 = disable bounding
```

When a tool result's text exceeds the cap, the FULL text is written to a file in the platform temp dir (`agent13_tool_output/...`) and the model receives the first 15,000 chars + a marker + the last 15,000 chars. The marker names the spill file so the model can read the middle back - `read_file` for multi-line output, or `command` + `grep` for a single-line JSON payload. Multi-line output is cut on line boundaries; a single-line payload (a JSON envelope's escaped `stdout`) is cut in place so the JSON structure stays intact.

A tool can override the global cap by declaring `max_result_chars` on its function (`@tool(max_result_chars=...)`); the per-tool value wins when present.

The number of results bounded this session appears in `/status` under Tools (`bounded: N`).

### Clipboard Configuration

Control how text is copied to the clipboard:

```toml
[clipboard]
method = "osc52"    # "osc52" (terminal escape sequence, default) or "system" (OS clipboard command)
```

**Methods:**

| Method   | How it works                                         | Best for                                                                                    |
| -------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `osc52`  | OSC 52 terminal escape sequence                      | SSH sessions, modern terminals (Alacritty, Ghostty, Kitty, iTerm2, Windows Terminal v1.18+) |
| `system` | OS commands: `pbcopy`, `xclip`/`wl-copy`, `clip.exe` | tmux, screen, older terminals, Windows conhost/PowerShell                                   |

**When to switch:** If mouse select or Ctrl+Y doesn't copy to your clipboard, you likely need `system`. Type `/clipboard system` in the TUI - it persists to your config file.

**Switching at runtime:**

- `/clipboard` - show current method
- `/clipboard system` - switch to OS clipboard commands
- `/clipboard osc52` - switch back to terminal escape sequence

**CLI override:**

```bash
agent13 --clipboard system studio
```

### Chat Display Configuration

What you see in the chat - the other axis from what the API receives
(see [Reasoning Token Control](#reasoning-token-control)).

```toml
[ui]
reasoning_collapsed = true   # reasoning widgets start folded
toolview_collapsed = true    # tool call/result widgets start folded
```

Precedence, highest first: `--reasoning` / `--toolview` flag > per-project pin >
`[ui]` config > built-in default (`true` = start folded).

- **TUI** - a folded widget is a one-line header with a `▶` indicator; click the header to expand. The header carries a one-line "what": a tool call shows its command or file (`⚙ command 1: git log ...` / `⚙ edit_file 1: src/foo.py`) - or, when it has neither, a short number/boolean argument (`⚙ square_number 1: 5`) - and a finished reasoning block shows the first line of the thought (`Thoughts: let me check the log ...`). Every tool call in a user turn is numbered from 1 - the number continues across the agent's iterations within the turn and restarts at each new user message - and its result header carries the same number (`✓ Result 1 (command):`), so a result is pairable with its call even when a batch's results render after all its calls.
- **REPL** - a linear stream has nothing to click, so a folded reasoning block prints one dim `Thoughts: <first line>` hint when it ends, and a folded tool call prints one dim `⚙ name N: <what>` line (N = the call's number within the user turn; the command running, the file being edited, else a short number/boolean argument) - no args body and no result body.
- **Batch (`-p`) and pipe (`--io-format json`) modes ignore these settings** - batch output is the product, pipe mode emits machine JSON.
- Changing a setting never re-renders widgets already in the chat. `/rebuild`, `/load` and `/new_session` mount widgets afresh, so they follow the current setting.

Pins live in the project's own `.agent13/pins.toml` (one section per setting) -
the same store `/sandbox pin` and `/devel pin` use.

| Command                    | Effect                                                   |
| -------------------------- | -------------------------------------------------------- |
| `/thinking hide` / `show`  | fold / expand new widgets for this session               |
| `/thinking pin` / `unpin`  | keep the current setting for this project / drop the pin |
| `/thinking`                | status: effective value, pin, config default             |
| `/toolview ...`            | the same verbs for tool call/result widgets              |

`/status` shows both effective values under Settings.

### API Context Configuration

What the model is **sent** - the other axis from what you see
(see [Reasoning Token Control](#reasoning-token-control)).

```toml
[context]
remove_reasoning = false   # strip reasoning tokens between turns
```

Precedence, highest first: `--remove-api-reasoning` flag > per-project pin >
`[context]` config > built-in default (`false` = keep reasoning in the context).

| Command                               | Effect                                                   |
| ------------------------------------- | -------------------------------------------------------- |
| `/remove-api-reasoning on` / `off`    | strip / keep reasoning for this session                  |
| `/remove-api-reasoning pin` / `unpin` | keep the current setting for this project / drop the pin |
| `/remove-api-reasoning`               | status: value, pin, config default                       |

Pins live in the same project-local `.agent13/pins.toml` store as the display
settings, and `/status` shows the effective value.

### Tool Calls in Reasoning

Some models write a tool call into their **reasoning** text instead of using the
standard `tool_calls` field. Agent13 can look for those and act on them - but the
detection is a heuristic, and it can act on a tool the model only *discussed*:
one real misfire ran `command` with no arguments at all. So it reports rather
than executes.

```toml
[context]
tool_calls_in_reasoning = "notify"   # off | notify | execute
```

| Value     | Effect                                                       |
| --------- | ------------------------------------------------------------ |
| `off`     | do not scan reasoning for tool calls                         |
| `notify`  | say so, but never execute (the default)                      |
| `execute` | detect, strip and run them (the old unconditional behaviour) |

Precedence, highest first: `--tool-calls-in-reasoning` flag > per-project pin >
`[context]` config > built-in default (`notify`).

| Command                                               | Effect                                                   |
| ----------------------------------------------------- | -------------------------------------------------------- |
| `/tool-calls-in-reasoning off` / `notify` / `execute` | set it for this session                                  |
| `/tool-calls-in-reasoning pin` / `unpin`              | keep the current setting for this project / drop the pin |
| `/tool-calls-in-reasoning`                            | status: value, pin, config default                       |

Executing is strictly opt-in: a value that is not one of the three above is
treated as `off`, so a typo can never turn execution on.

A model that genuinely needs this looks like it has gone quiet - it reasons,
emits no tool call, and the turn ends. With the default `notify` you get a
warning naming the tool it wanted to call.

### Bell Configuration

Control the terminal bell notification when a turn completes:

```toml
[bell]
enabled = true       # false = disable entirely
threshold = 0        # 0 = always ring; 30 = only if turn took >30s
```

The bell can also be set at runtime with `/bell N` (or `/bell off`) in the TUI, or with `--bell N|off` on the command line.

### Polite Mode

Polite mode coordinates access when multiple agent13 instances share the same provider - only one sends at a time, waiting for a shared provider lock. It is enabled by default with a 10-second poll interval.

Disable for a session with `--polite off` on the command line, or `/polite off` in the TUI. There is no config.toml section for polite mode - it is CLI/TUI-only.

The default is a polite level of 10, so if you have 5 agents running simultaniously, each will get an equal chance at grabbing the GPU whenever there is an opportunity. You can set polite to higher numbers for a lower chance, or if you want an agent to run ASAP then do a `/polite 0` to put it into 'rude' mode where it will steal the GPU from all the other agents at the next opportunity.

### Environment Variables

API keys are loaded from `~/.env` then `./.env` (local overrides global):

```bash
# ~/.env (global)
OPENAI_API_KEY=sk-...
OPENROUTER_API_KEY=sk-or-...

# ./.env (project-local - loaded after ~/.env, so values here override)
OPENAI_API_KEY=sk-project-key
```

## Tools

### Built-in Tools

| Tool            | Description                                                                                                     |
| --------------- | --------------------------------------------------------------------------------------------------------------- |
| `command`       | Execute shell commands with sandbox enforcement                                                                 |
| `read_file`     | Read file contents - skim (symbols), raw (lines), or offset/limit                                               |
| `write_file`    | Write content to files (fails if exists unless `overwrite=True`)                                                |
| `edit_file`     | Line-based editing (replace, append, prepend, delete, rollback) and AST-based edits                             |
| `skill`         | Load a specialized skill by name (available with `--skills`, or after you invoke a skill)                       |
| `square_number` | Demo/example tool (used for testing)                                                                            |
| `tui_viewer`    | TUI testing tools: launch, screenshot, type, press, wait, quit (devel group - wont load unless you use --devel) |
| `read_map`      | Read an iThoughts mind map (.itmz): root + children, drill in, or search                                        |
| `edit_map`      | Edit a map - a batch of ops in one atomic write                                                                 |
| `create_map`    | Create a new map, optionally with an outline, from a style template                                             |

### Mind Maps

The three map tools are default-visible and inert without an explicit path; hide
them with `disabled_tools = ["*map*"]`. Two `[tools]` keys tune them:

```toml
[tools]
mindmap_quiet_seconds = 20      # refuse a write to a map saved this recently
mindmap_style_template = ""     # .itmz whose style.xml new maps copy
```

`mindmap_quiet_seconds` guards against the iThoughts app autosaving 10-20 s
after an edit: a write inside that window can discard the user's unsaved
typing. `0` disables the guard. `mindmap_style_template` is used only by
`create_map`; empty means the bundled outline style.

Every tool that touches a map appends a short `check:` trailer when it finds
something wrong - a topic with no position, a malformed uuid, a stale manifest -
and appends nothing when the map is clean. Nothing is ever refused: a map with a
pre-existing defect stays editable. The checks cover what our own writer can
break, not what a map from another tool can; for that, run `utils/itmz-check.py`
in the ithoughtsx repo.

### Tool Groups and Devel Mode

Tools can be assigned to groups that control their visibility to the AI:

```python
@tool(groups=["devel"])
def tui_launch(provider: str, model: str) -> str:
    """Launch the TUI in a headless PTY."""
    ...
```

The `devel` group is hidden by default. Enable with:

```bash
# Command line
agent13 local --devel

# TUI slash command
/devel on
```

When devel mode is off, the AI cannot see or use tools in the `devel` group. This keeps the tool list lean for normal usage. Devel mode can also be pinned per project - see [Pinning](#pinning).

### Adding Custom Tools

1. Create a Python file in the `tools/` directory (e.g., `tools/my_tool.py`)
2. Decorate functions with `@tool`:

```python
from tools import tool

@tool
def my_tool(name: str, count: int = 5) -> str:
    """Do something useful.

    Args are automatically converted from JSON to Python types.
    Docstrings become the tool description shown to the AI.
    """
    return f"Processed {name} {count} times"
```

3. Optional: assign groups and timeouts:

```python
@tool(groups=["devel"], timeout=30.0)
def slow_tool(data: str) -> str:
    """A tool that might take a while."""
    ...
```

4. Restart agent13 or use `/mcp reload` to pick up new tools

Tools are auto-discovered from the `tools/` package directory. Each `.py` file (except `__init__.py` and files starting with `_`) is imported and scanned for `@tool`-decorated functions.

## Skills

Skills are reusable instruction sets that extend the agent's capabilities. They're defined in `SKILL.md` files with YAML frontmatter, following the [agentskills.io](https://agentskills.io/specification) specification.

### Finding and Creating Skills

Type `/get-new-skill` then ask agent13 to look for the skill you need. Use `/manage-skills` to create a new skill, improve an existing skill, or validate skill structure for standards compliance. (both of these slash commands are skills themselves)

For the full specification including frontmatter fields and best practices, see [agentskills.io](https://agentskills.io/specification).

### Default Skills

Agent13 ships with these skills (copied to `~/.agent13/skills/` on first run):

| Skill           | Description                                 |
| --------------- | ------------------------------------------- |
| `manage-skills` | Create and manage skills                    |
| `get-new-skill` | Find and adapt skills from external sources |
| `humaniser2`    | Make AI-generated text read as human        |

### Managing Skills

- **List skills**: `/skills` (TUI and REPL); `/skills on|off` toggles the descriptions in the system prompt, `/skills status` shows both switches

- **Invoke skill**: `/skill-name` (also enables the `skill` tool for the session) or, with `--skills`, ask the AI to use the `skill` tool

- **Skill paths**: Skills are discovered from:
  
  1. Project directory: `.agent13/skills/`
  
  2. Global directory: `~/.agent13/skills/`
  
  3. Bundled defaults: `agent13/default_skills/` (auto-copied to global on first run)
     
     ## Queue and Priority

Agent13 uses a message queue to manage multiple prompts:

- **Normal priority** - Messages processed in order
- **Priority** (`!` prefix) - Inserts command at the top of the queue until agent finishes the current turn
- **Steer** (`!!` prefix) - Leaves agent running but inserts the command immediately into the existing turn. (useful to steer agent with extra knowledge while it is running - no need to stop it and restart the turn)

```text
!Fix the bug in main.py         # Priority - goes ahead of normal items
!!URGENT: Stop and answer this  # Steer - injected into the running turn
```

Typing `!` or `!!` **on its own** promotes the most recently queued message to
that level instead of sending an empty one - useful when you queued something
and then decide it should go next, or should steer the running turn:

```text
> !!                            # [steer] "Fix the bug in main.py"
```

Queue commands:

- `/queue` - View current queue
- `/prioritise [id]` - Promote an item
- `/deprioritise [id]` - Demote an item
- `/pause` - Pause processing
- `/resume` - Resume processing

## Sandbox Modes

Sandbox modes control what tools can do - file access and network permissions:

| Mode                 | File Write   | File Read    | Network | Use Case                                |
| -------------------- | ------------ | ------------ | ------- | --------------------------------------- |
| `permissive-open`    | Project only | Anywhere     | ✅       | Default - safe writes, open reads       |
| `permissive-closed`  | Project only | Anywhere     | ❌       | No network - safe for offline work      |
| `restrictive-open`   | Project only | Project only | ✅       | Locked reads - sandboxed exploration    |
| `restrictive-closed` | Project only | Project only | ❌       | Maximum restriction - fully locked down |
| `off`                | Anywhere     | Anywhere     | ✅       | No restrictions - full access           |

**Default**: `permissive-open` on all platforms.

Set sandbox mode:

```bash
# Command line
agent13 local --sandbox restrictive-closed

# TUI
/sandbox restrictive-closed
```

### Pinning

Session settings can be pinned per project, so they auto-apply every time you
start agent13 in that directory. Pinning the *current* state means both on and
off can be pinned (e.g. `/devel off` + `/devel pin` keeps devel off in a
project by default). An explicit CLI flag always overrides a pin.

```
/sandbox pin     pin the current sandbox mode for this project
/sandbox unpin   remove the pin
/devel pin       pin the current devel mode for this project
/devel unpin     remove the pin
```

Pins are stored in the project's own `.agent13/pins.toml`, one section per pin
type (`[sandbox]`, `[devel]`, `[thinking]`, ...). Keeping them inside the
project means they travel with it: renaming or moving the folder no longer
loses them. `/sandbox` and `/devel` (no arguments) show whether a pin exists:
`Pinned: yes` means the *current* value shown in the same status output is
pinned and will be restored on startup in this directory. With no sandbox pin,
the config default (`permissive-open` unless configured otherwise) applies;
with no devel pin, devel mode is off.

**Upgrading from an older version.** Pins used to live in one central
`~/.agent13/pins.toml`, keyed by the absolute project path. The first start in
a project moves its entries into the project's own file - the central entry is
removed only after the local file has been written - so existing pins keep
working, and a project you never revisit is left untouched.

## Session Management

Agent13 auto-saves your conversation on exit:

```bash
# Resume last session from global ~/.agent13 folder
agent13 local --continue
```

Manual save/load: (this saves in current working directory. ie: ./agent13/saves)

```text
/save my-session     # Save current context
/load my-session     # Load a saved context
```

Saves are stored in `.agent13/saves/` in your current working directory (override with `AGENT13_SAVES_DIR` environment variable). Use `/status` to check session state, turn stats, and whether a restorable auto-save is available.

### Save on Idle

The daily auto-save is written when you exit. It is also written once after a stretch of idleness, so a session that is left open (or a machine that dies) never loses more than the last idle period:

```toml
[auto_save]
idle_seconds = 300   # write the auto-save once after 5 minutes idle (0 = off)
```

It writes the same daily auto-save file, so `--continue` picks up the freshest state. It fires **once per idle period** and only when the history changed since the last idle save - a long quiet stretch never rewrites an unchanged file, and a period that only ran commands (e.g. `/status`) is skipped. The idle clock restarts on any new turn, and a paused agent does not count as idle.

Override per run with `--auto-save-idle N` (0 = off). The current value appears in `/status` under Settings (`idle-save`).

## Journal Mode

Journal mode enables context compaction - after each turn, a journal summary replaces the tool calls, with intention / result for each tool (this is far more effective that trying to use 'entire session' compaction.

```bash
# Enable on startup
agent13 local --journal

# Or in TUI
/journal on
```

Journal commands:

- `/journal on` - Enable journal mode
- `/journal off` - Disable journal mode
- `/journal last` - Convert the last turn into a journal summary
- `/journal all` - Iterate over all turns, journalling each
- `/journal status` - Show current status

## Working with a Focus

A focus is a named bucket of memory for a project. Give the work a name and agent13 maintains two files for it in the project's `records/` directory:

- `<name>_current_truth.md` - what is known, organised by topic: decisions, file locations, gotchas, open tickets
- `<name>_journal.md` - what happened, and when, one entry per wrap-up

### Why bother

A conversation is disposable. When context fills up, something has to go, and in most agents what goes is everything the agent learned. A focus moves what matters out of the conversation and onto disk, so restarting is cheap: you get a new session with the same expertise/memory. This method seems superior to trying to get the agent to 'lookup' memories in an mcp server.

### The loop

1. `/focus my-project` names the work (`--focus my-project` does the same at startup)
2. Work as usual. When the context nears the model's limit, the wrap-up fires: the agent updates the truth file, writes a journal entry, then compacts or restarts with the records fresh in context
3. `/wrapup` does the same on demand, without waiting for the threshold
4. Next session, `/focus my-project` again - the agent reads the records back before anything else

The truth file is edited in place, never regenerated: facts are corrected as they change, and the journal keeps the history.

### What the agent reads at startup

On `/focus` with an empty session, the agent is handed a topic index of the truth file plus the last journal entry, and reads what it needs from there. A record pointer in the context tells it where the full files live, so any topic can be pulled on demand.

### Open tickets

The truth file ends with an **Open tickets** section: one line per ticket, stamped FIRST SEEN with a date. Tickets carry their state in the line (BLOCKED, NEEDS USER, PARKED), and the agent re-ranks them as it works - a line starting `h.` records a re-rank it made on its own judgement. This section is what factory mode works from.

### FOR THE USER

Under the tickets, `FOR THE USER (unresolved)` lists what the agent needs from you: a decision, a credential, an answer. Items survive restarts until you deal with them - the agent will not silently drop a question you have not answered.

## Factory Mode (/grind)

Factory mode is the focus loop without you in it. `/grind 4h` arms a goal window: for the next four hours, when the agent finishes a turn and would idle, it picks its own next step and keeps working.

```text
/grind 4h Work through the Open tickets in the record
/grind 90m Refactor the parser, run the tests after each step
```

The text after the duration is the goal, and it is sticky: `/grind off` stops the window but keeps the text, so a bare `/grind 2h` re-arms the same goal later. `/grind clear` forgets the text as well. `/grind` with no args shows the current window. Factory mode works best with a focus (the ticket list lives in the record), but the goal text alone is enough.

### What it asks you

Almost nothing. At each turn end the agent checks its own progress and either continues or stops. It stops and asks only when:

- every ticket it can see is blocked, needs a user decision, or is parked
- the record carries unresolved FOR THE USER items it cannot clear
- there is nothing left that makes progress

The question arrives as a normal turn; answer in plain text and it keeps going. Everything else - which file to edit, which test to run, which ticket to pick - it decides itself.

### While it runs

- The status bar shows the remaining window time as `grn: -H:MM`, counting down once a second, in place of `dur:` (`grn: -0:43` = 43 minutes to go). The model never sees the clock: a visible budget invites "I'm running low, let me hand back", which defeats the point
- The auto-context chain budget is ignored while the window is armed
- `/pause` and `/resume` work as usual
- `--bell N` rings when the agent stops for you, so you can hear it from another room (or so that your tmux config can change the tab to 'red')
- `--polite N` coordinates several agents sharing one provider

### When the window ends

The agent hands back with a summary. The record is current as of the last wrap-up; run `/wrapup` if you want to capture the final state before closing the session.

## Auto-Context

Auto-context acts automatically when the context nears the model's limit - you don't have to decide when to compact. When the estimated context crosses `threshold`, the configured `action` runs, and `chain` lets the agent continue the same turn afterwards.

```toml
[auto_context]
threshold = 220000              # tokens to act at (0 = disabled)
action = "report_and_compact"   # what happens at the threshold
chain = 3                       # turn restarts after a compact (0 = none)
nudge_cap = 2                   # consecutive degenerate outputs before the guard stops the turn (0 = off)
```

**Actions:**

| Action               | At the threshold                                                                                     | Afterwards                                                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `compact`            | Full compact                                                                                         | Idle                                                                                          |
| `report_and_compact` | The agent pauses once to update the project documentation and write a progress report, then compacts | Idle, or the turn continues (with `chain > 0`)                                                |
| `none`               | Nothing - context untouched                                                                          | **Paused**: `/model` to a larger-context model, `/compact`, or `/journal all`, then `/resume` |

**Chain semantics:** `chain` counts restarts *after* a compact, per user turn (it resets every turn). `chain = N` allows at most N restarts, so the action can fire up to N+1 times in one turn (e.g. `chain = 3`: report → compact → continue, up to four cycles). A failed compact never restarts - the agent idles with an error notice. `chain` is ignored when `action = "none"`.

With the defaults (`report_and_compact`, `chain = 3`) a long heavy turn will report and compact several times before handing back to you. To get "compact and hand back immediately", set `action = "compact"` and `chain = 0`.

**Degeneration guard:** when the model's output is cut off at its length cap (or degenerates into a whitespace-only wall), the guard nudges it once to continue, and stops the turn at `nudge_cap` consecutive degenerate ends - the partial output is saved to a `<save>_degenerate_N.ctx` snapshot and the turn is marked incomplete, so `/resume` retries it. Over the context threshold the guard stands down (auto-context owns recovery). The session-lifetime nudge count appears in `/status` (`nudges`).

**CLI overrides** (this run only, beat the config - see [Command-Line Options](#command-line-options)):

```bash
agent13 local --auto-context-threshold 150k     # lower the threshold (k suffix ok)
agent13 local --auto-context-action report_and_compact  # force the report action
agent13 local --auto-context-chain 2            # restart budget per turn
agent13 local --auto-context-nudge-cap 3        # degeneration guard cap
```

**Runtime overrides** (TUI and REPL; mutate the live session only, never written to config):

- `/auto_context_threshold [N|0]` - no arg prints the current threshold, action, and chain
- `/auto_context_action [compact|report_and_compact|none]` - no arg prints the current action
- `/auto_context_chain [N]` - no arg prints the current chain
- `/auto_context_nudge_cap [N]` - no arg prints the current guard cap

The current live values also appear in `/status` under Settings (`auto-context`, `auto-action`, `auto-chain`, `nudges`).

## MCP Integration

MCP (Model Context Protocol) servers extend Agent13 with additional tools:

```bash
# Connect on startup (TUI or batch mode)
agent13 local --mcp
agent13 local --mcp -p "Use the web_research tool to summarize <topic>"

# Or in TUI
/mcp connect
```

In batch mode (`-p`), MCP servers connect at startup and disconnect
automatically when the run finishes - ideal for scripted one-shots.

While a connect/reconnect cycle is in flight, a dim "MCP servers connecting..."
line appears in the chat and the agent holds off on starting new turns -
queued prompts stay in the queue (visible, deletable) until the connect
finishes, because a turn started against a partial tool list would have to be
re-prompted in full once it completes.

MCP tools appear with the `mcp://` prefix:

- `mcp://web_research/web_search` - Web search via SearXNG
- `mcp://fetch_server/fetch` - URL fetching

Configure MCP servers in `~/.agent13/config.toml`:

```toml
[[mcp_servers]]
name = "web_research"
transport = "stdio"
command = "uvx"
args = ["--with", "mcp<2", "web-research-assistant"]
env = { "SEARXNG_BASE_URL" = "http://searxng/search" }
```

Note: `--with mcp<2` pins MCP SDK 1.x. Many MCP servers import `mcp.server.fastmcp` which was removed in SDK 2.0. agent13 auto-injects this fallback on startup failure, but including it explicitly avoids the retry.

MCP servers use persistent connections - they stay connected for the session and transparently reconnect once on mid-call failure before surfacing errors.

## Snippets

Snippets are reusable text templates you can insert into your input. Create them in `.agent13/snippets.yaml` in your project or home directory:

```toml
document_journey: document our findings, please create a new document that covers,
  the initial goals, all the problems we investigated and what the findings were,
  what we tried, what worked and what didnt work and how we got around it. Document
  enough detail such that if another AI was to read this, it would not need to replicate
  any step of the journey you just took. Write tersely for an AI rather than a human.
  Call the document docs_archive/featureX_journey.md
erudite: For this session you are a terse, erudite, dotpoint documenter. You never
  pad text, you just give the minimum as dotpoints, you dont even introduce or summarise
  what you are saying or writing to a file. Now just say "I understand"
square: square all the numbers from 1.06 to 3.06, step 1.0 for me (do one at a time
  rather than all in parallel)
```

Use `/snippet` to see available snippets. In the TUI `/snippet use <name>` fills the input; in the REPL it prints the text. `/snippet list` re-reads the snippets file first, so external edits are picked up without restarting. Snippets can use `{placeholder}` syntax - you'll be prompted to fill in values before insertion.

## Reasoning Token Control

Agent13 can include or exclude reasoning tokens (chain-of-thought) in message history:

- `--remove-api-reasoning` - strip reasoning tokens between turns for this run. Reduces context size and focuses on final answers. Recommended for most use cases.
- `/remove-api-reasoning on|off` - the same switch at runtime.
- `/remove-api-reasoning pin|unpin` - keep the current setting for this project.
- `/remove-api-reasoning` - status: the value, the project pin, and the `[context]` config default.

Precedence, highest first: `--remove-api-reasoning` flag > per-project pin >
`[context] remove_reasoning` > off. See
[API Context Configuration](#api-context-configuration) for the config key.

This controls what the **API receives**. What you **see** is a separate axis - the
`/thinking` and `/toolview` commands and the `[ui]` keys in
[Chat Display Configuration](#chat-display-configuration).

Toggle reasoning visibility in the TUI with `Ctrl+O` to collapse/expand reasoning content.

### Reasoning Effort

How much the model reasons before answering is a request parameter, sent on
user turns:

| Command              | Effect                                                     |
| -------------------- | ---------------------------------------------------------- |
| `/reasoning off`     | send nothing - the model name's own suffix governs (default) |
| `/reasoning none`    | request no reasoning (model-dependent - see below)          |
| `/reasoning low` ... `max` | send that effort level                                |
| `/reasoning pin` / `unpin` | pin the current session level for this project / drop it |
| `/reasoning quick`   | show the quick value - what `?` messages send (default `:nothink`) |
| `/reasoning quick <level>` | set the quick level                                   |
| `/reasoning quick :<suffix>` | use a model variant instead (e.g. `:nothink`) - see below |
| `/reasoning quick pin` / `unpin` | pin the quick value for this project / drop it |
| `/reasoning`         | status: both dials (session + quick) and their sources      |

A message starting with `?` is a one-shot at the **quick value** without
changing the session level: `?What did you mean by the term estate` answers
immediately. A bare `?` is literal text. The status bar shows `rsn: <level>`
while a session level is active.

The quick dial exists because templates map `reasoning_effort` differently.
Measured on one oMLX server (2026-11-28): `low` clamps to the template minimum
on GLM and gpt-oss (a ~4-6x reduction); `none` is a true zero only on
DeepSeek-V4.1-Flash, does nothing extra on gpt-oss, and on GLM produces MORE
thinking than sending nothing. So the default is the model VARIANT `:nothink`
(a hard switch, where your provider offers it) and `low` is only the fallback
for a model that has no such variant. Point it at `none` per project when your
model supports a true zero (`/reasoning quick none`, `/reasoning quick pin`).

On a provider that lists the variant, an untouched `?` therefore sends no
reasoning parameter at all - deliberately the fastest, cheapest answer, at the
cost of accuracy on anything needing working through.

#### Model variants - the reliable switch

If your provider lists a variant of your model - a colon-suffixed entry such
as `DeepSeek-V4.1-Flash-oQ4e-mtp:nothink` - point the quick dial at the
SUFFIX instead of a level:

```
/reasoning quick :nothink
```

The leading colon means "append this to whatever model I am on", so the
setting is portable: switch models and the method follows, falling back to
`low` if the new model has no such variant. This is also the default for `?`
on a model that lists it, but any variant your provider exposes works - only
the default is fixed to `:nothink`. Tab after
`/reasoning quick ` completes the variants your current model offers, and
`/reasoning` shows what the setting will actually send.

Prefer the variant where one exists. Its own template governs, which is a
HARD switch - measured at 0 reasoning characters on a 200k-token agentic
session where the `reasoning_effort` parameter was only advisory. It is not
free on the first switch, though: measured 2026-12-07, the first `:nothink`
turn of a session re-prefilled all 210,719 prompt tokens (`cached_tokens: 0`,
449 s to first token), and the next variant turn reused 204,800 of 213,931.
Each lineage is warm only after it has been used once, so a switch costs the
delta since that lineage was last used.

That delta can be large, because the two renders differ by more than the
template: with tools in the request - which every agent13 request has - the
server replays the whole session's past `reasoning_content` into the thinking
prompt and none into the variant's. On a long session that is over 100k
tokens, so the first `?` of a long run is the expensive one.

The parameter, by contrast, is rendered INTO the prompt: toggling it changes
the prefix, so the server re-prefills the whole context (measured ~10
minutes at 222k tokens). Use `?` in runs rather than sprinkled, or set the
session level once with `/reasoning <level>` + `/reasoning pin` and leave it.

The trade is real: on a probe, the model answered 17x23 vs 350 correctly with
reasoning and wrongly without. Use `?` for definitions and clarifications, not
for anything computational. System turns (the auto-context wrap-up and
compaction) always reason at the model default - distillation quality is worth
the wait. If reasoning content arrives despite `none` (some templates clamp to
a floor instead of zero), agent13 warns you once per session.

## Prompt Management

Customize the system prompt with `--system-prompt`:

```bash
agent13 local --system-prompt my-prompt
```

The prompt name references a file in `~/.agent13/prompts/` (without the `.md` extension). You can also add custom content that gets appended to the default prompt using the `custom_additions` mechanism in the prompt file.

Use `/prompt` to list the prompts and `/prompt <name>` to switch (TUI and REPL).

## History Management

Use `/history` to view the full conversation history with message IDs. Use `/delete [h|q|s] <spec>` to remove items from history, queue, or saves:

```text
# History (h)
/history        # List all messages with IDs
/delete h 5       # Remove message 5
/delete h last    # Remove the last message
/delete h -1      # Remove the last message (negative index)
/delete h -2      # Remove the second-to-last message
/delete h 3:7     # Remove messages 3 through 7 (range)
/delete h -3:-1   # Remove from third-to-last to last
/delete h 2:      # Remove from message 2 to end

# Queue (q)
/delete q 1       # Remove the first queued prompt
/delete q last    # Remove the last queued prompt

# Saves (s)
/delete s my-save # Remove a named save
```

Deleted messages are removed from the context sent to the model. This is useful for cleaning up off-topic tangents or mistakes. Queue deletions remove prompts from the pending queue. Save deletions remove named conversation snapshots.

## Updates

Agent13 checks GitHub releases for new versions on interactive startup (once per day by default). Batch runs (`-p`) are never notified. When an update is available, you'll see a "What's new" summary - the changelog sections for releases newer than yours, fetched from GitHub - followed by the offer and, in a terminal, an interactive prompt:

```
  What's new since 0.1.8:

  v0.1.9  2026-05-01
    - feature one
    - feature two

>> Update available: v0.1.9 (you have 0.1.8)

  Run:           agent13 --upgrade
  ...
  Apply update now? [y/N]
```

If the changelog can't be fetched, the offer appears without the notes. Disable the whole check: set `check_enabled = false` in `[updates]` section of `~/.agent13/config.toml`.

### Applying Updates

| Method              | How                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------ |
| `agent13 --upgrade` | Non-interactive - check and apply from the command line, then exit                   |
| `/upgrade`          | REPL only - checks, downloads wheel from GitHub, installs, then tells you to restart |
| Manual              | Run the `uv tool install --force <url>` command from the notification                |

Every release pins its full runtime dependency set, so an update installs exactly the versions that release was tested against, not whatever is newest that day. The trade-off is that a security fix in one of those dependencies arrives with the next agent13 release rather than on your next update.

### Update Configuration

```toml
[updates]
check_enabled = true           # set false to disable startup notifications
check_interval_hours = 24     # minimum hours between checks
```

## Troubleshooting

### ReadTimeout on Slow Models / Providers

Models like DeepSeek-R1 and GLM-5.1 can go silent for 10+ minutes while loading with a local provider. Add to your provider config:

```toml
read_timeout = 2400  # 40 minutes
```

### Provider Unreachable

Check your API server is running:

```bash
curl http://localhost:8012/v1/models
```

Verify the URL in `~/.agent13/config.toml` matches your server.

### No Providers Configured

If agent13 reports no providers, create `~/.agent13/config.toml` with at least one `[[providers]]` entry (see [Provider Configuration](#provider-configuration)).

### Model Doesn't Use Tools

Not all models support tool/function calling. Try a model known for good tool support (see [README → Quick start](README.md#quick-start)).

### Clipboard Not Working

If mouse select or Ctrl+Y doesn't copy to your clipboard:

1. Type `/clipboard system` in the TUI to switch to OS clipboard commands
2. This persists to your config - you only need to do it once
3. On Linux, ensure `xclip` (X11) or `wl-copy` (Wayland) is installed

See [Clipboard Configuration](#clipboard-configuration) for details.

### Debug Logging

Enable debug logging to see detailed session events:

```bash
agent13 local --debug
```

Or check the debug log after a session:

```bash
cat ~/.agent13/debug.log
```

### Stale Environment

If dependencies are stale or broken:

```bash
uv sync
```

### Session Recovery

If the TUI crashes or you accidentally close it:

```bash
agent13 local --continue
```

This resumes from the last auto-saved session.
