"""Unified entry point for agent13.

Usage:
  agent13 studio                    # Interactive TUI mode
  agent13 openrouter --model devstral   # TUI with model selection
  agent13 test -p "Hello"          # Batch mode
  agent13 test --repl              # Interactive REPL mode (no TUI)
  agent13 test --repl --output out.log  # REPL + file output for tail -f
  agent13 --list-providers         # List providers
  agent13 test --model             # List models for provider
"""

import json
import os
import sys
from io import StringIO

import argparse
import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI, AuthenticationError
from ui.display import RichDisplay

from agent13 import (
    Agent,
    PromptManager,
    get_filtered_tools,
    execute_tool,
    resolve_provider_arg,
    create_client,
    init_debug,
    log_session_end,
    get_config,
    run_batch,
    skill_manager_ctx,
    __version__,
)
from agent13.llm import close_tracked_asyncgens
from agent13.durable_records import startup_focus
from agent13.persistence import save_context, get_auto_save_path
from agent13.models import fetch_models, select_model, print_model_list
from agent13.sandbox import parse_sandbox_mode, get_pinned_sandbox_mode
from agent13.status import parse_token_count
from agent13.pins import (
    get_pinned_devel,
    get_pinned_reasoning,
    get_pinned_remove_api_reasoning,
    get_pinned_tool_calls_in_reasoning,
    get_pinned_toolview,
    get_tool_pins,
)
from agent13.skills import SkillManager, sync_default_skills
from agent13.snippets import SnippetManager
from agent13.commands import command_names
from agent13.prompts import get_skills_section, resolve_report_and_compact_prompt
from tools.security import set_session_sandbox_mode
from agent13.config_paths import get_global_env_file
from agent13.fileio import ConfigFileError, read_text_robust

# Load environment variables from ~/.env (before config so provider
# api_key_env_var lookups work). A corrupt .env is not fatal here -
# load_environment() reports it properly when the config loads.
_global_env_file = get_global_env_file()
if _global_env_file.exists():
    try:
        load_dotenv(stream=StringIO(read_text_robust(_global_env_file)))
    except ConfigFileError:
        pass


def print_provider_list():
    """Print available providers from config."""
    config = get_config()
    if not config.providers:
        print("No providers configured in ~/.agent13/config.toml")
        return
    print("\nAvailable providers:")
    for provider in config.providers:
        key_status = (
            f" (key: {provider.api_key_env_var})"
            if provider.api_key_env_var
            else " (no key required)"
        )
        print(f"  {provider.name}{key_status}")
        print(f"    {provider.api_base}")
    print()


async def run_batch_with_display(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    read_files: list[str] | None = None,
    focus_name: str | None = None,
    pretty: bool = True,
    debug: bool = False,
    tool_response_format: str = "raw",
    prompt_manager: PromptManager = None,
    system_prompt: str = None,
    remove_reasoning: bool = False,
    tool_calls_in_reasoning: str = "notify",
    devel_mode: bool = False,
    skills_mode: bool = False,
    connect_mcp: bool = False,
    polite_interval: float | None = None,
    priming_enabled: bool = False,
    journal_mode: bool = False,
    auto_context_threshold: int = 220000,
    auto_context_action: str = "report_and_compact",
    auto_context_chain: int = 3,
    auto_context_nudge_cap: int = 2,
    report_and_compact_prompt: str = "",
):
    """Run batch mode with Rich display.

    The context-management kwargs mirror the Agent constructor's defaults, so
    a caller that omits them gets the same behaviour as before they existed.
    The CLI resolves them from --flags/config and passes them explicitly.
    """
    # Initialize prompt manager
    prompt_manager = prompt_manager or PromptManager()

    # Use provided system_prompt or get from prompt manager
    if system_prompt is None:
        system_prompt = prompt_manager.get_prompt()

    # Convert tool_response_format string to response_format dict
    response_format = (
        {"type": "json_object"} if tool_response_format == "json" else None
    )

    # Create agent
    from agent13.config import get_config as _get_config

    _config = _get_config()
    agent = Agent(
        client=client,
        model=model,
        system_prompt=system_prompt,
        tools=get_filtered_tools(
            devel=devel_mode,
            skills=skills_mode,
            enabled_tools=_config.enabled_tools or None,
            disabled_tools=_config.disabled_tools or None,
            tool_pins=get_tool_pins(),
        ),
        execute_tool=execute_tool,
        response_format=response_format,
        remove_reasoning=remove_reasoning,
        tool_calls_in_reasoning=tool_calls_in_reasoning,
        devel_mode=devel_mode,
        skills_mode=skills_mode,
        priming_enabled=priming_enabled,
        journal_mode=journal_mode,
        auto_context_threshold=auto_context_threshold,
        auto_context_action=auto_context_action,
        auto_context_chain=auto_context_chain,
        auto_context_nudge_cap=auto_context_nudge_cap,
        report_and_compact_prompt=report_and_compact_prompt,
    )

    # Focus name from --focus: authoritative state; on a fresh session the
    # records become the first turn - the model reads them and replies a
    # minimal ack before the batch prompt runs (the --read pattern). Batch
    # passes the message into run_batch rather than enqueueing here: its
    # completion waits would otherwise desynchronize (see batch.run_batch).
    # One wiring for all four UIs - see agent13.durable_records.startup_focus.
    message, _level, enqueue_msg = startup_focus(
        agent.durable_records, focus_name, agent.messages
    )
    if message:
        print(message, file=sys.stderr)

    # Connect to MCP servers if requested (mirrors TUI _connect_mcp_on_startup)
    if connect_mcp and _config.mcp_servers:
        agent.set_mcp_servers(_config.mcp_servers)
        try:
            mcp = await agent._ensure_mcp()
            if mcp:
                info = await mcp.connect_all()
                if info:
                    print(f"MCP connected: {list(info.keys())}", file=sys.stderr)
                else:
                    print("MCP: No servers connected", file=sys.stderr)
        except Exception as e:
            print(f"MCP connection error: {e}", file=sys.stderr)

    # Enable polite mode if requested (--polite N)
    if polite_interval is not None:
        agent.set_polite(interval=polite_interval)

    # Use RichDisplay for pretty mode, simple print for non-pretty
    if pretty:
        # Batch output IS the product (one prompt, printed, exit) - nothing to
        # fold, so the interactive widget settings deliberately don't apply.
        display = RichDisplay(
            pretty=True,
            debug=debug,
            reasoning_collapsed=False,
            toolview_collapsed=False,
        )

        async def on_token(text: str):
            if not display._in_content:
                display.start_response()
                await asyncio.sleep(0.05)  # Allow spinner cleanup
            display.add_token(text)

        async def on_reasoning(text: str):
            display.add_reasoning(text)

        async def on_tool_call(name: str, arguments: dict):
            display.show_tool_call(name, arguments)

        async def on_tool_result(result: str):
            display.show_tool_result(result)

        async def on_error(message: str):
            display.show_error(message)

        async def on_complete():
            display.complete_response()

    else:
        # Simple mode - plain text with section labels. Reasoning and
        # content are separated on every transition (models interleave
        # them), so neither ever glues onto the other's line.
        response_started = False
        in_reasoning = False

        async def on_token(text: str):
            nonlocal response_started, in_reasoning
            if in_reasoning:
                # Reasoning block ended mid-answer: end its line, leave a
                # blank line, and re-open the answer.
                print()
                print()
                print("Assistant:")
                in_reasoning = False
                response_started = True
            elif not response_started:
                print()  # Start response on new line
                print("Assistant:")
                response_started = True
            print(text, end="", flush=True)

        async def on_reasoning(text: str):
            nonlocal in_reasoning
            if not in_reasoning:
                if response_started:
                    print()
                    print()
                print("Thinking: ", end="", flush=True)
                in_reasoning = True
            print(text, end="", flush=True)

        async def on_tool_call(name: str, arguments: dict):
            nonlocal in_reasoning
            in_reasoning = False
            args_str = json.dumps(arguments)
            print(f"\n[Tool: {name}({args_str})]")

        async def on_tool_result(result: str):
            nonlocal in_reasoning
            in_reasoning = False
            display_result = result[:200] + "..." if len(result) > 200 else result
            print(f"[Result: {display_result}]")

        async def on_error(message: str):
            print(f"\nError: {message}")

        async def on_complete():
            print()  # End response with newline

    # Run batch; ensure MCP servers are always disconnected on exit
    try:
        await run_batch(
            agent,
            prompt,
            read_files=read_files,
            preprocess_msg=enqueue_msg,
            on_token=on_token,
            on_reasoning=on_reasoning,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_error=on_error,
            on_complete=on_complete,
        )
    finally:
        if connect_mcp and agent.mcp is not None:
            try:
                await agent.disconnect_mcp()
            except Exception:
                pass


class _HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    """Show defaults in help, preserve epilog formatting."""

    pass


def _resolve_setting(flag, pinned, config_default):
    """Resolve a setting: explicit CLI flag > per-project pin > config.

    The precedence rule /devel, /sandbox and the widget-collapse settings all
    follow: an explicit flag always wins, so it stays the only way to override
    a pin for a single run. ``flag`` is the raw argparse value, and the caller
    must use None for "omitted" (``store_const`` with ``default=None``, not
    ``store_true``) or the flag cannot be told apart from an explicit False.
    """
    if flag is not None:
        return flag
    if pinned is not None:
        return pinned
    return config_default


def _resolve_widget_collapse(flag, pinned, config_default: bool) -> bool:
    """Resolve a widget-collapse setting: CLI flag > per-project pin > config.

    ``flag`` is the raw argparse value ("collapsed", "expanded" or None when
    omitted) - mapped to a bool here so the precedence rule itself lives in
    one place (_resolve_setting).
    """
    return _resolve_setting(
        None if flag is None else flag == "collapsed", pinned, config_default
    )


async def async_main():
    """Async main entry point."""
    from agent13.config import TOOL_CALLS_IN_REASONING_MODES

    parser = argparse.ArgumentParser(
        prog="agent13",
        description="agent13 - AI agent with TUI and batch modes",
        formatter_class=_HelpFormatter,
        epilog="""Examples:
  agent13 studio                      # Interactive TUI mode
  agent13 openrouter --model devstral # TUI with model selection
  agent13 test -p "What is 5^2?"      # Batch mode
  agent13 test --repl                 # Interactive REPL (no TUI)
  agent13 test --output out.log       # REPL + file (--output implies --repl)
  agent13 test --repl --output out.log # Same, explicit
  agent13 --list-providers            # List providers
  agent13 test --model                # List models for provider

Provider names are read from ~/.agent13/config.toml
""",
    )
    parser.add_argument(
        "provider", nargs="?", help="Provider name from config or OpenAI-compatible URL"
    )
    parser.add_argument(
        "--list-providers",
        action="store_true",
        help="List available providers from config and exit",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        help="Run in batch mode with this prompt (exits after processing)",
    )
    parser.add_argument(
        "--model",
        type=str,
        nargs="?",
        const="",
        default=None,
        help=(
            "Model to select: number (1, 2, ...) or name. "
            "Append :alias for a backend alias, e.g. 'GLM:nothink' or '3:nothink'. "
            "With no value, lists models"
        ),
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        help="System prompt to use (name from prompt manager)",
    )
    parser.add_argument(
        "--sandbox",
        type=str,
        help="Sandbox mode for bash tool (permissive-open, permissive-closed, etc.)",
    )
    parser.add_argument(
        "--pretty",
        choices=["on", "off"],
        default="on",
        help="Enable/disable markdown rendering",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument(
        "--tool-response",
        choices=["raw", "json"],
        default="raw",
        help="Tool response format: 'raw' or 'json'",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Connect to MCP servers on startup (TUI and batch modes)",
    )
    parser.add_argument(
        "--skills",
        action="store_true",
        help="Show discovered skills in the system prompt and enable the skill tool",
    )
    parser.add_argument(
        "--journal",
        action="store_true",
        help="Enable journal mode (context compaction via reflection)",
    )
    parser.add_argument(
        "--priming-prompt",
        action="store_true",
        help="Enable priming prompt pair after journal compaction (default: off)",
    )
    parser.add_argument(
        "--remove-api-reasoning",
        action="store_const",
        const=True,
        default=None,
        help="Strip reasoning tokens between turns (API context, not display). "
        "Overrides the per-project pin and the [context] config value",
    )
    parser.add_argument(
        "--tool-calls-in-reasoning",
        choices=TOOL_CALLS_IN_REASONING_MODES,
        default=None,
        help="What to do with tool calls the model writes in its reasoning "
        "field: off (do not scan), notify (say so, never execute - the "
        "default) or execute. Overrides the per-project pin and the "
        "[context] config value",
    )
    parser.add_argument(
        "--thinking",
        "--reasoning",
        choices=["collapsed", "expanded"],
        default=None,
        metavar="STATE",
        help="Thinking widgets (Thoughts/Reflection) start collapsed or "
        "expanded. Overrides the per-project pin and the [ui] config value "
        "(--reasoning is the old spelling and still works)",
    )
    parser.add_argument(
        "--toolview",
        choices=["collapsed", "expanded"],
        default=None,
        metavar="STATE",
        help="Tool call/result widgets start collapsed or expanded. "
        "Overrides the per-project pin and the [ui] config value",
    )
    parser.add_argument(
        "--auto-context-threshold",
        type=parse_token_count,
        default=None,
        metavar="TOKENS",
        help="Auto-context threshold: take the configured action when context "
        "exceeds TOKENS (e.g. 150000 or 150k). 0 = disabled, omitted = use "
        "config value",
    )
    parser.add_argument(
        "--auto-context-chain",
        type=int,
        default=None,
        metavar="N",
        help="After a compact, restart the turn up to N times within one user "
        "turn (0 = no restarts). Omitted = use config value",
    )
    parser.add_argument(
        "--auto-context-action",
        choices=["compact", "report_and_compact", "none"],
        default=None,
        metavar="ACTION",
        help=(
            "Auto-context action at the threshold: compact, "
            "report_and_compact (wrap-up report turn, then compact; restarts "
            "the turn when --auto-context-chain > 0), or none (disabled). "
            "Omitted = use config value"
        ),
    )
    parser.add_argument(
        "--auto-context-nudge-cap",
        type=int,
        default=None,
        metavar="N",
        help="Consecutive degenerate model outputs (cap-hit or whitespace "
        "wall) before the guard stops the turn and saves a snapshot "
        "(0 = guard off). Omitted = use config value",
    )
    parser.add_argument(
        "--auto-save-idle",
        type=int,
        default=None,
        metavar="SECONDS",
        help="Write the daily auto-save once after SECONDS with nothing to "
        "do (0 = off). Omitted = use config value",
    )
    parser.add_argument(
        "-c",
        "--continue",
        action="store_true",
        dest="continue_session",
        help="Continue from last auto-saved session",
    )
    parser.add_argument(
        "--devel",
        action="store_true",
        help="Enable devel mode (show devel-group tools like TUI viewer to the AI)",
    )
    parser.add_argument(
        "--repl",
        action="store_true",
        help="Run in interactive REPL mode (readline-based, no TUI)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        metavar="FILE",
        help="Redirect chat output to FILE and enable REPL mode (view with tail -f)",
    )
    parser.add_argument(
        "--spinner",
        choices=["fast", "slow", "off"],
        default="fast",
        help="Spinner style/speed: fast (braille, 100ms), slow (classic, 250ms), or off",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="Check for updates and install if available, then exit",
    )
    parser.add_argument(
        "--clipboard",
        choices=["osc52", "system"],
        default="osc52",
        help="Clipboard method: osc52 (terminal escape sequence) or system (OS clipboard command)",
    )
    parser.add_argument(
        "--bell",
        type=str,
        default=None,
        metavar="N|off",
        help="Bell: N seconds threshold (0 = always ring), or 'off' to disable",
    )
    parser.add_argument(
        "--bell-command",
        type=str,
        default=None,
        metavar="CMD",
        help="External command to run instead of terminal bell (overrides config)",
    )
    parser.add_argument(
        "--polite",
        type=str,
        default="10",
        metavar="N|off",
        help=(
            "Polite mode: wait for a shared provider lock before each turn. "
            "N is the poll interval in seconds (pseudo-priority; lower = more aggressive). "
            "'off' disables. Default 10. Agents targeting the same backend coordinate; "
            "agents without --polite ignore the lock."
        ),
    )
    parser.add_argument(
        "--read",
        nargs="+",
        action="append",
        metavar="FILE",
        default=None,
        help=(
            "Read files into context before the prompt. Files are injected as "
            'a separate first message; the model acknowledges with "files read". '
            "Can be used multiple times: --read file1.py --read file2.md"
        ),
    )
    parser.add_argument(
        "--focus",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Focus name: sets the authoritative focus name at startup and, "
            "on a fresh session, runs its durable records "
            "(records/NAME_current_truth.md and the last journal "
            "entry) as the first turn - the model reads them and replies a "
            "minimal ack while you type, so no /focus is needed in a new "
            "session"
        ),
    )
    parser.add_argument(
        "--io-format",
        choices=["text", "json"],
        default="text",
        help=(
            "I/O format: 'text' (default, human-readable) or 'json' "
            "(NDJSON pipe mode: read JSON turns from stdin, emit JSON events on stdout)"
        ),
    )

    args = parser.parse_args()
    # Track whether --clipboard was explicitly passed (vs default)
    args._clipboard_explicit = "--clipboard" in sys.argv

    # Flatten --read files (action="append" creates list of lists)
    if args.read:
        args.read = [f for group in args.read for f in group]

    # Parse --polite: "off" -> None (disabled), otherwise float interval.
    if args.polite is None or args.polite.lower() == "off":
        args.polite = None
    else:
        try:
            args.polite = float(args.polite)
        except ValueError:
            parser.error(f"--polite: expected a number or 'off', got {args.polite!r}")

    # --output implies --repl
    if args.output:
        if args.prompt:
            print(
                "Error: --output cannot be used with -p/--prompt (batch mode)",
                file=sys.stderr,
            )
            print(
                'Hint: Use shell redirect instead: agent13 provider -p "prompt" > file',
                file=sys.stderr,
            )
            sys.exit(1)
        args.repl = True

    # Pipe mode (--io-format json) conflict validation
    if args.io_format == "json":
        _pipe_conflicts = []
        if args.prompt:
            _pipe_conflicts.append("-p/--prompt (prompts come from stdin)")
        if args.repl:
            _pipe_conflicts.append("--repl")
        if args.output:
            _pipe_conflicts.append("--output (stdout is the protocol channel)")
        if _pipe_conflicts:
            print(
                f"Error: --io-format json cannot be used with: "
                f"{', '.join(_pipe_conflicts)}",
                file=sys.stderr,
            )
            sys.exit(1)

    # Sync bundled default skills into the user's skills dir: new defaults
    # install even when the user has skills, bundled updates overwrite
    # untouched copies, locally-modified ones are skipped and reported. The
    # report renders to "" when nothing happened; batch/pipe modes get the
    # detail via the module's debug-log lines.
    skills_notice = sync_default_skills().render()

    # Ensure default prompts are available for new users
    from agent13.prompts import ensure_default_prompts

    ensure_default_prompts()

    # Handle --upgrade flag (check + apply, then exit)
    if args.upgrade:
        from agent13.updater import perform_update

        def _cli_on_status(msg: str) -> None:
            print(f"  {msg}", file=sys.stderr)

        _cli_on_status("Checking for updates...")
        success, message = perform_update(on_status=_cli_on_status)
        if success:
            print(f"OK {message}")
        else:
            print(f"Error: {message}", file=sys.stderr)
        sys.exit(0 if success else 1)

    # Clean up any stale .old Scripts dir from a previous Windows update
    from agent13.updater import cleanup_old_scripts_dir, check_last_update_result

    cleanup_old_scripts_dir()

    # Report on a scheduled update from a previous launch (Windows helper)
    last_result = check_last_update_result()
    if last_result:
        print(f"\n{last_result}\n", file=sys.stderr)

    # Check for updates (throttled, respects config). Interactive startups
    # only - batch runs stay quiet and never consume the check interval.
    from agent13.changelog import fetch_whats_new
    from agent13.updater import check_for_update, format_update_notice, perform_update

    cfg = get_config()
    is_batch = args.prompt is not None
    if (
        not is_batch
        and cfg.update_check_enabled
        and not os.environ.get("AGENT13_NO_UPDATE_CHECK")
    ):
        update_info = check_for_update(cfg.update_check_interval_hours)
        if update_info:
            notice = format_update_notice(update_info)
            # What's-new notes: fetched only now that an offer is certain;
            # any failure leaves the offer unchanged.
            notes = fetch_whats_new(update_info["local_version"])
            block = f"{notes}\n{notice}" if notes else notice
            print(f"\n{block}\n", file=sys.stderr)

            # Interactive prompt: only in TUI mode on a real terminal
            if sys.stdin.isatty():
                try:
                    print(file=sys.stderr)
                    choice = input("  Apply update now? [y/N] ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    choice = ""
                if choice in ("y", "yes"):
                    success, message = perform_update(
                        on_status=lambda msg: print(f"  {msg}", file=sys.stderr)
                    )
                    if success:
                        print(f"OK {message}")
                    else:
                        print(f"Error: {message}", file=sys.stderr)
                    sys.exit(0 if success else 1)
                # Any other input - continue to TUI as normal

    # Initialize debug logging if --debug flag is set
    if args.debug:
        init_debug()

    # Handle --list-providers flag (doesn't require provider argument)
    if args.list_providers:
        print_provider_list()
        sys.exit(0)

    # Provider is required for all other operations
    if not args.provider:
        parser.error(
            "provider argument is required (use --list-providers to see available providers)"
        )

    # Resolve provider
    try:
        base_url, api_key, read_timeout, connect_timeout = resolve_provider_arg(
            args.provider
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Determine provider name for display
    provider_name = (
        ""
        if args.provider.startswith("http://") or args.provider.startswith("https://")
        else args.provider
    )

    # Initialize client
    if args.provider == "fake":
        # Built-in offline provider: deterministic, no network. The fake
        # client's models.list() returns empty, so the model fetch/select
        # steps below fall through to using --model as-is (or "fake").
        from agent13.fake import FakeOpenAIClient

        if not args.model:
            args.model = "fake"
        client = FakeOpenAIClient()
    else:
        client = create_client(
            base_url,
            api_key,
            read_timeout=read_timeout,
            connect_timeout=connect_timeout,
        )

    # Fetch models
    try:
        model_names = await fetch_models(client)
    except RuntimeError as e:
        err_msg = str(e)
        is_connection_error = any(
            s in err_msg.lower()
            for s in [
                "connection error",
                "connection refused",
                "could not resolve",
                "timed out",
                "name or service not known",
            ]
        )

        if is_connection_error:
            # Provider is unreachable - no point continuing
            print(f"Error: Provider is unreachable: {e}", file=sys.stderr)
            sys.exit(1)
        elif isinstance(e.__context__, AuthenticationError):
            # Auth failed - no point continuing (e.g. invalid API key)
            print(
                "Error: Authentication failed. Check your API key.",
                file=sys.stderr,
            )
            sys.exit(1)
        elif args.model == "":
            # --model with no value means "list models" - can't do that without fetching
            print(f"Error: Could not fetch models: {e}", file=sys.stderr)
            sys.exit(1)
        else:
            # Non-connection error (e.g. /models endpoint broken) - try proceeding with specified model
            print(f"Warning: Could not fetch models: {e}", file=sys.stderr)
            model_names = []

    # Handle --model with no value: list models and exit
    if args.model == "":
        print_model_list(model_names)
        sys.exit(0)

    # Select model - if model list unavailable and user specified a model, use it directly
    if not model_names and args.model:
        model = args.model
        print(
            f"Using model '{model}' (model list unavailable, using specified name directly)",
            file=sys.stderr,
        )
    else:
        model = await select_model(model_names, args.model)

    # Initialize prompt manager
    try:
        prompt_manager = PromptManager()
    except Exception as e:
        print(f"Error: Failed to load prompts: {e}", file=sys.stderr)
        sys.exit(1)
    if args.system_prompt:
        if not prompt_manager.set_active(args.system_prompt):
            print(f"Error: Prompt '{args.system_prompt}' not found", file=sys.stderr)
            print(
                f"Available prompts: {', '.join(prompt_manager.prompts)}",
                file=sys.stderr,
            )
            sys.exit(1)

    # Set sandbox mode if specified
    if args.sandbox:
        try:
            sandbox_mode = parse_sandbox_mode(args.sandbox)
            set_session_sandbox_mode(sandbox_mode)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        # No explicit flag — check for a pinned mode for this project
        pinned = get_pinned_sandbox_mode()
        if pinned is not None:
            set_session_sandbox_mode(pinned)

    # Devel mode: explicit --devel flag > per-project pin > off
    devel_mode = bool(args.devel) or get_pinned_devel() is True

    # Widget collapse defaults: explicit flag > per-project pin > [ui] config
    reasoning_collapsed = _resolve_widget_collapse(
        args.thinking, get_pinned_reasoning(), cfg.reasoning_collapsed
    )
    toolview_collapsed = _resolve_widget_collapse(
        args.toolview, get_pinned_toolview(), cfg.toolview_collapsed
    )

    # API-context reasoning strip: explicit flag > per-project pin > [context]
    remove_reasoning = _resolve_setting(
        args.remove_api_reasoning,
        get_pinned_remove_api_reasoning(),
        cfg.remove_reasoning,
    )

    # Reasoning tool calls: explicit flag > per-project pin > [context]. An
    # unknown value is treated as "off" at the call site, so the fallback here
    # only has to be a valid mode.
    tool_calls_in_reasoning = _resolve_setting(
        args.tool_calls_in_reasoning,
        get_pinned_tool_calls_in_reasoning(),
        cfg.tool_calls_in_reasoning,
    )

    # Create skill manager (needed for both batch and TUI if skills enabled)
    skill_manager = SkillManager(lambda: get_config())

    # Create the snippet manager once so every mode shares one instance. The
    # reserved names are the command catalogue's - a snippet may not shadow a
    # built-in command.
    try:
        snippet_manager = SnippetManager(reserved_names=set(command_names()))
    except Exception as e:
        print(f"Error: Failed to load snippets: {e}", file=sys.stderr)
        sys.exit(1)

    # Build system prompt (optionally with skills)
    system_prompt = prompt_manager.get_prompt()
    include_skills = args.skills or get_config().include_skills
    if include_skills and skill_manager.skills:
        skills_section = get_skills_section(skill_manager.skills)
        if skills_section:
            system_prompt = f"{system_prompt}\n\n{skills_section}"

    # Pipe mode (--io-format json)
    if args.io_format == "json":
        from agent13.pipemode import run_pipe_mode

        if include_skills and skill_manager.skills:
            skill_manager_ctx.set(skill_manager)
        try:
            await run_pipe_mode(
                client=client,
                model=model,
                provider=provider_name,
                debug=args.debug,
                prompt_manager=prompt_manager,
                system_prompt=system_prompt,
                journal_mode=args.journal,
                remove_reasoning=remove_reasoning,
                tool_calls_in_reasoning=tool_calls_in_reasoning,
                devel_mode=devel_mode,
                skills_mode=include_skills and bool(skill_manager.skills),
                skill_manager=skill_manager,
                continue_session=args.continue_session,
                read_files=args.read,
                focus_name=args.focus,
                polite_interval=args.polite,
                priming_enabled=args.priming_prompt,
                auto_context_threshold=args.auto_context_threshold
                if args.auto_context_threshold is not None
                else cfg.auto_context_threshold,
                auto_context_action=args.auto_context_action
                if args.auto_context_action is not None
                else cfg.auto_context_action,
                auto_context_chain=args.auto_context_chain
                if args.auto_context_chain is not None
                else cfg.auto_context_chain,
                auto_context_nudge_cap=args.auto_context_nudge_cap
                if args.auto_context_nudge_cap is not None
                else cfg.auto_context_nudge_cap,
                auto_save_idle_seconds=args.auto_save_idle
                if args.auto_save_idle is not None
                else cfg.auto_save_idle_seconds,
                datetime_nudge_seconds=cfg.datetime_nudge_seconds,
                report_and_compact_prompt=resolve_report_and_compact_prompt(
                    prompt_manager
                ),
            )
        finally:
            await client.close()
            await close_tracked_asyncgens()
        log_session_end()
        sys.exit(0)

    # Batch mode
    if args.prompt:
        # Set skill manager context for skill tool
        if include_skills and skill_manager.skills:
            skill_manager_ctx.set(skill_manager)
        try:
            await run_batch_with_display(
                client=client,
                model=model,
                prompt=args.prompt,
                read_files=args.read,
                focus_name=args.focus,
                pretty=args.pretty == "on",
                debug=args.debug,
                tool_response_format=args.tool_response,
                prompt_manager=prompt_manager,
                system_prompt=system_prompt,
                remove_reasoning=remove_reasoning,
                tool_calls_in_reasoning=tool_calls_in_reasoning,
                devel_mode=devel_mode,
                skills_mode=include_skills and bool(skill_manager.skills),
                connect_mcp=args.mcp,
                polite_interval=args.polite,
                priming_enabled=args.priming_prompt,
                journal_mode=args.journal,
                auto_context_threshold=args.auto_context_threshold
                if args.auto_context_threshold is not None
                else cfg.auto_context_threshold,
                auto_context_action=args.auto_context_action
                if args.auto_context_action is not None
                else cfg.auto_context_action,
                auto_context_chain=args.auto_context_chain
                if args.auto_context_chain is not None
                else cfg.auto_context_chain,
                auto_context_nudge_cap=args.auto_context_nudge_cap
                if args.auto_context_nudge_cap is not None
                else cfg.auto_context_nudge_cap,
                report_and_compact_prompt=resolve_report_and_compact_prompt(
                    prompt_manager
                ),
            )
        finally:
            await client.close()
            await close_tracked_asyncgens()
        log_session_end()
        sys.exit(0)

    # REPL mode (--repl or --output implies --repl)
    if args.repl:
        from agent13.repl import run_repl

        if include_skills and skill_manager.skills:
            skill_manager_ctx.set(skill_manager)
        try:
            await run_repl(
                client=client,
                model=model,
                provider=provider_name,
                pretty=args.pretty == "on",
                debug=args.debug,
                prompt_manager=prompt_manager,
                system_prompt=system_prompt,
                journal_mode=args.journal,
                remove_reasoning=remove_reasoning,
                tool_calls_in_reasoning=tool_calls_in_reasoning,
                devel_mode=devel_mode,
                skills_mode=include_skills and bool(skill_manager.skills),
                skill_manager=skill_manager,
                snippet_manager=snippet_manager,
                continue_session=args.continue_session,
                output_path=args.output,
                model_names=model_names,
                read_files=args.read,
                focus_name=args.focus,
                polite_interval=args.polite,
                reasoning_collapsed=reasoning_collapsed,
                toolview_collapsed=toolview_collapsed,
                bell_threshold=args.bell,
                bell_enabled=cfg.bell_enabled,
                bell_command=args.bell_command
                if args.bell_command is not None
                else cfg.bell_command,
                priming_enabled=args.priming_prompt,
                auto_context_threshold=args.auto_context_threshold
                if args.auto_context_threshold is not None
                else cfg.auto_context_threshold,
                auto_context_action=args.auto_context_action
                if args.auto_context_action is not None
                else cfg.auto_context_action,
                auto_context_chain=args.auto_context_chain
                if args.auto_context_chain is not None
                else cfg.auto_context_chain,
                auto_context_nudge_cap=args.auto_context_nudge_cap
                if args.auto_context_nudge_cap is not None
                else cfg.auto_context_nudge_cap,
                auto_save_idle_seconds=args.auto_save_idle
                if args.auto_save_idle is not None
                else cfg.auto_save_idle_seconds,
                datetime_nudge_seconds=cfg.datetime_nudge_seconds,
                report_and_compact_prompt=resolve_report_and_compact_prompt(
                    prompt_manager
                ),
                skills_notice=skills_notice or None,
            )
        finally:
            await client.close()
            await close_tracked_asyncgens()
        log_session_end()
        sys.exit(0)

    # TUI mode - import here to avoid loading Textual for batch mode
    from ui.tui import AgentTUI

    # The client above made its first request (model fetch) in THIS event
    # loop, and the TUI runs in a fresh loop (app.run()). Pooled HTTP
    # connections are bound to the loop that created them, so a client
    # that has already connected here would fail its first TUI request
    # with "Event loop is closed". Close it and hand the TUI the provider
    # args so it creates a client in its own loop. (The fake provider is
    # offline - no connections, safe to keep.)
    provider_args = None
    if args.provider != "fake":
        provider_args = (base_url, api_key, read_timeout, connect_timeout)
        await client.close()

    # Return app for TUI
    return AgentTUI(
        client=client,
        model=model,
        model_names=model_names,
        provider=provider_name,
        provider_args=provider_args,
        debug=args.debug,
        tool_response_format=args.tool_response,
        prompt_manager=prompt_manager,
        connect_mcp=args.mcp,
        skill_manager=skill_manager,
        snippet_manager=snippet_manager,
        system_prompt=system_prompt,
        include_skills=include_skills,
        journal_mode=args.journal,
        remove_reasoning=remove_reasoning,
        tool_calls_in_reasoning=tool_calls_in_reasoning,
        continue_session=args.continue_session,
        devel_mode=devel_mode,
        spinner_speed=args.spinner,
        clipboard_method=args.clipboard
        if args._clipboard_explicit
        else cfg.clipboard_method,
        read_files=args.read,
        focus_name=args.focus,
        polite_interval=args.polite,
        bell_threshold=args.bell,
        bell_enabled=cfg.bell_enabled,
        bell_command=args.bell_command
        if args.bell_command is not None
        else cfg.bell_command,
        priming_enabled=args.priming_prompt,
        cursor_blink=cfg.cursor_blink,
        reasoning_collapsed=reasoning_collapsed,
        toolview_collapsed=toolview_collapsed,
        ctx_warn_fg=cfg.ctx_warn_fg,
        ctx_warn_bg=cfg.ctx_warn_bg,
        ctx_crit_fg=cfg.ctx_crit_fg,
        ctx_crit_bg=cfg.ctx_crit_bg,
        status_fg=cfg.status_fg,
        status_bg=cfg.status_bg,
        auto_context_threshold=args.auto_context_threshold
        if args.auto_context_threshold is not None
        else cfg.auto_context_threshold,
        auto_context_action=args.auto_context_action
        if args.auto_context_action is not None
        else cfg.auto_context_action,
        auto_context_chain=args.auto_context_chain
        if args.auto_context_chain is not None
        else cfg.auto_context_chain,
        auto_context_nudge_cap=args.auto_context_nudge_cap
        if args.auto_context_nudge_cap is not None
        else cfg.auto_context_nudge_cap,
        auto_save_idle_seconds=args.auto_save_idle
        if args.auto_save_idle is not None
        else cfg.auto_save_idle_seconds,
        datetime_nudge_seconds=cfg.datetime_nudge_seconds,
        report_and_compact_prompt=resolve_report_and_compact_prompt(prompt_manager),
        skills_notice=skills_notice or None,
    )


def _force_utf8_piped_stdio():
    """On Windows, force UTF-8 on piped stdout/stderr.

    When stdout is a pipe (not a console), Windows Python encodes with
    the locale code page (e.g. cp1252). Non-ASCII output (→, —, •) is
    then mojibake'd or raises UnicodeEncodeError. Interactive consoles
    use the Unicode API and are unaffected, so only reconfigure when
    piped. POSIX is left alone (UTF-8 mode auto-engages under C locale).
    """
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not stream.isatty():
                stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def main():
    """Main entry point.

    Catches ConfigFileError so a corrupt user-edited config file
    (config.toml / .env / prompts.yaml) produces one clean, actionable
    line instead of a Python traceback (fail-fast, but presentable).
    """
    _force_utf8_piped_stdio()
    try:
        _run_cli()
    except ConfigFileError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


def _run_cli():
    # Check if running in batch, REPL, output, or pipe mode
    is_batch = "-p" in sys.argv or "--prompt" in sys.argv
    is_repl = "--repl" in sys.argv
    is_output = "--output" in sys.argv
    _io_fmt_idx = sys.argv.index("--io-format") + 1 if "--io-format" in sys.argv else -1
    is_pipe = (
        _io_fmt_idx >= 0
        and _io_fmt_idx < len(sys.argv)
        and sys.argv[_io_fmt_idx] == "json"
    )

    if is_batch or is_repl or is_output or is_pipe:
        # Batch mode - run async directly
        try:
            asyncio.run(async_main())
        except KeyboardInterrupt:
            print("\nInterrupted")
            sys.exit(0)
    else:
        # TUI mode - run async setup, then run app
        app = None
        try:
            app = asyncio.run(async_main())
            app.run()
        except KeyboardInterrupt:
            log_session_end()
            print("\nExiting on keyboard interrupt", flush=True)
        except EOFError:
            print("\nGoodbye!")
        finally:
            # Auto-save on exit if there are messages
            if app is not None and hasattr(app, "agent") and app.agent.messages:
                auto_save_path = get_auto_save_path(session_date=app.agent.session_date)
                try:
                    save_context(app.agent, auto_save_path)
                    print(f"\nSession saved to {auto_save_path}")
                except Exception as e:
                    print(f"\nWarning: Could not auto-save session: {e}")
