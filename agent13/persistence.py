"""Context persistence for saving and loading conversation state.

Provides save/load functionality for agent message history, enabling:
- Manual save/load via /save and /load commands
- Auto-save on exit for session continuation
- --continue flag to resume from last session
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from agent13.config_paths import _ensure_dir, get_global_saves_dir
from agent13.debug_log import is_debug_enabled, log_session_restore
from agent13.message_history import mark_injected_messages

if TYPE_CHECKING:
    from agent13.core import Agent

_AUTO_SAVE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _ensure_ctx_stem(name: str) -> str:
    """Strip .ctx suffix if present, for safe path construction.

    Prevents double-extension when user types e.g. ``/load foo.ctx``.
    """
    if name.endswith(".ctx"):
        return name[:-4]
    return name


# Characters illegal in a Windows filename (MS-FSCC 5.9), plus control chars.
_WIN_INVALID_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
# Device names Windows refuses even with an extension (CON.txt, COM1.ctx, ...).
_WIN_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _sanitize_save_stem(stem: str) -> str:
    """Make a bare save name a safe flat filename on Windows and macOS.

    Bare names are stored flat in the saves directory, so a path separator
    in the name would silently create a subdirectory — e.g.
    ``/save foo / bar`` creates ``saves/foo / bar.ctx`` inside a directory
    ``saves/foo /`` whose trailing space is legal on macOS but undeletable
    on Windows (Win32 strips trailing spaces when re-resolving the name, so
    Explorer and Remove-Item report a misleading "open in another program").
    Flatten separators, drop Windows-illegal characters, collapse runs of
    whitespace, and trim trailing dots/spaces (Win32 would silently drop
    them anyway, making "foo." and "foo" collide).
    """
    stem = stem.replace("/", " ").replace("\\", " ")
    stem = _WIN_INVALID_CHARS.sub(" ", stem)
    stem = re.sub(r"\s+", " ", stem).strip().rstrip(".")
    if stem.split(".")[0].upper() in _WIN_RESERVED:
        stem += "_"
    return stem


def resolve_save_path(name: str) -> Path:
    """Resolve a user-supplied save name to a .ctx file path.

    Handles three cases:
    - Absolute path (starts with /): use as-is (strip .ctx if present, re-add it)
    - Tilde path (starts with ~): expand user, use as-is
    - Bare name: sanitized to a single flat filename. Resolved by searching
      the project-local saves dir first, then the central dir, so /load and
      /delete find saves created under either saves_location setting. If the
      file exists in neither, returns a path in the configured write
      location (so /save creates it where the setting says it belongs).

    This prevents the bugs where /save and /load split on spaces
    (dropping the rest of the name), where ~ is not expanded, and where a
    slash in a bare name creates a subdirectory that Windows cannot delete.

    Args:
        name: The raw user argument (may contain spaces, ~, or be absolute).

    Returns:
        Path to the .ctx file (with .ctx extension ensured).
    """
    name = name.strip()
    if not name:
        raise ValueError("Save name cannot be empty")

    # Absolute path or tilde path — use directly
    if name.startswith("/") or name.startswith("~"):
        path = Path(name).expanduser()
        if path.suffix == ".ctx":
            return path
        # Preserve any other existing extension (e.g. foo.backup -> foo.backup.ctx)
        return path.with_name(f"{path.name}.ctx")

    # Bare name — sanitize so it can never create a subdirectory
    stem = _sanitize_save_stem(_ensure_ctx_stem(name))
    if not stem:
        raise ValueError(
            f"Save name is empty after removing invalid characters: {name!r}"
        )
    filename = f"{stem}.ctx"

    # Search both locations: project-local first, then central. Users flip
    # saves_location over time, and home-dir runs make the two dirs the same
    # physical dir — /load and /delete must find saves from either era.
    local_candidate = get_saves_dir() / filename
    if local_candidate.exists():
        return local_candidate
    central_candidate = get_global_saves_dir() / filename
    if central_candidate.exists():
        return central_candidate

    # Not found anywhere — return the configured write location so /save
    # creates the file where the setting says it belongs.
    return get_auto_save_dir() / filename


# Context file format version
CONTEXT_VERSION = 1


def get_saves_dir() -> Path:
    """Get the manual saves directory (project-local).

    Respects AGENT13_SAVES_DIR env var (used by tests for isolation).
    Falls back to ./.agent13/saves/.

    Returns:
        Path to the saves directory, created if needed.
    """
    env_dir = os.environ.get("AGENT13_SAVES_DIR")
    if env_dir:
        saves_dir = Path(env_dir)
    else:
        saves_dir = Path.cwd() / ".agent13" / "saves"
    _ensure_dir(saves_dir)
    return saves_dir


def get_auto_save_dir() -> Path:
    """Get the auto-save directory.

    Respects config: [saves] location = "central" or "local" (default).
    - central: ~/.agent13/saves/
    - local:   ./.agent13/saves/  (default — see default_config.toml)

    Returns:
        Path to the auto-save directory, created if needed.
    """
    from agent13.config import get_config

    cfg = get_config()
    if cfg.saves_location == "local":
        return get_saves_dir()  # project-local (default)
    return get_global_saves_dir()  # central


def get_auto_save_path(
    project_name: str | None = None, session_date: str | None = None
) -> Path:
    """Get the auto-save path for the current session.

    Respects config: [saves] location = "central" or "local" (default).
    - central: <project>-YYYY-MM-DD.ctx (project prefix needed to distinguish projects)
    - local:   YYYY-MM-DD.ctx (no prefix, directory is already project-specific; default)

    Args:
        project_name: Optional project name. If not provided, uses cwd name.
        session_date: Optional ISO date string for the session start date.
            If None, defaults to today. Using the session date ensures the
            auto-save always writes to the original session's file, even if
            the session spans multiple days.

    Returns:
        Path like ~/.agent13/saves/myproject-2026-04-01.ctx (central)
        or ./.agent13/saves/2026-04-01.ctx (local)
    """
    from agent13.config import get_config

    if project_name is None:
        project_name = Path.cwd().name

    cfg = get_config()
    date_str = session_date or datetime.now().strftime("%Y-%m-%d")

    if cfg.saves_location == "local":
        # Local mode (default): no project prefix needed (directory is project-specific)
        return get_auto_save_dir() / f"{date_str}.ctx"
    else:
        # Central mode: include project prefix to distinguish projects
        return get_auto_save_dir() / f"{project_name}-{date_str}.ctx"


def _is_central_dir(path: Path) -> bool:
    """Check if a path is the central saves directory.

    Args:
        path: Path to check.

    Returns:
        True if this is the central (~/.agent13/saves/) directory.
    """
    return path == get_global_saves_dir()


def _get_auto_save_pattern(project_name: str, is_central: bool) -> str:
    """Get the glob pattern for auto-saves in a given directory type.

    Args:
        project_name: Project name for central mode patterns.
        is_central: True if searching in central directory.

    Returns:
        Glob pattern string.
    """
    if is_central:
        # Central: files have project prefix (project-YYYY-MM-DD.ctx)
        return f"{project_name}-*.ctx"
    else:
        # Local: files are date-only (YYYY-MM-DD.ctx)
        return "*.ctx"


def find_latest_auto_save(project_name: str | None = None) -> Path | None:
    """Find the most recent auto-save file.

    Searches the configured save location first, then falls back to the
    other location if nothing is found. This handles the case where the
    user changed their saves_location config or moved to a different
    project directory.

    Args:
        project_name: Optional project name to filter. If not provided,
            uses cwd name.

    Returns:
        Path to the most recent .ctx file, or None if none exist in
        either location.
    """
    from agent13.config import get_config

    if project_name is None:
        project_name = Path.cwd().name

    cfg = get_config()
    auto_dir = get_auto_save_dir()

    # Primary: configured save location
    primary = _find_latest_in_dir(auto_dir, project_name, _is_central_dir(auto_dir))
    if primary is not None:
        return primary

    # Fallback: try the other location
    if cfg.saves_location == "central":
        # Configured for central; try local (project dir)
        fallback_dir = get_saves_dir()
    else:
        # Configured for local; try central (~/.agent13/saves/)
        fallback_dir = get_global_saves_dir()

    return _find_latest_in_dir(
        fallback_dir, project_name, _is_central_dir(fallback_dir)
    )


def _find_latest_in_dir(
    directory: Path, project_name: str, is_central: bool
) -> Path | None:
    """Find the most recent auto-save in a single directory.

    Globs the directory using the appropriate pattern, filters to actual
    auto-saves, and returns the newest by mtime.

    Args:
        directory: Directory to search (central or local saves dir).
        project_name: Project name used to build the glob pattern.
        is_central: Whether ``directory`` is the central saves dir (affects
            pattern and name validation).

    Returns:
        Path to the most recent .ctx file, or None if none exist.
    """
    pattern = _get_auto_save_pattern(project_name, is_central)
    matches = [
        m
        for m in directory.glob(pattern)
        if _is_auto_save_name_for_dir(m.stem, is_central, project_name)
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def _is_incomplete_turn(messages: list) -> bool:
    """Check if the conversation has an incomplete turn.

    A turn is incomplete if:
    - Last message is assistant with tool_calls (tools not yet executed)
    - Last message is tool (results not yet processed by LLM)
    - Last message is user (no assistant reply — e.g. quit while streaming)
    - Last message is the [Interrupted] marker (interrupt: True) — the turn
      was cut short (ESC, crash) and repair_interrupted() closed it with a
      marker; the work is still pending, so --continue + /resume should
      pick it back up.

    Args:
        messages: List of message dicts.

    Returns:
        True if the turn is incomplete.
    """
    if not messages:
        return False

    last_msg = messages[-1]

    # Case 1: Assistant with pending tool calls
    if last_msg.get("role") == "assistant" and last_msg.get("tool_calls"):
        return True

    # Case 2: Tool result waiting for LLM to process
    if last_msg.get("role") == "tool":
        return True

    # Case 3: User message with no assistant reply. A completed session
    # always ends on an assistant message, so a trailing user message
    # means the turn never finished and --continue + /resume should
    # answer it.
    if last_msg.get("role") == "user":
        return True

    # Case 4: [Interrupted] marker — see _is_incomplete_turn docstring.
    # The marker is an assistant message WITHOUT tool_calls, so it falls
    # through cases 1-3; without this check a session cut short by ESC
    # saves as "complete" and its pending work becomes unreachable.
    if last_msg.get("role") == "assistant" and last_msg.get("interrupt"):
        return True

    return False


def save_context(agent: "Agent", path: Path | str) -> None:
    """Save agent context to a file.

    Saves messages, model, system_prompt, session_date, focus name, token
    usage, and incomplete turn flag - plus, for a mid-turn save, the turn's
    own request and its arrival time (see the anchor block at the end).
    Strips reasoning tokens from messages before saving.
    Applies pending compaction if available (without modifying agent state).

    Args:
        agent: The Agent instance to save.
        path: Path to save the context file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Compaction now happens immediately in _maybe_reflect_after_turn,
    # so agent.messages always reflects the compacted state.
    # Save messages as-is (including reasoning_content) so that on load
    # the KV cache prefix still matches and avoids a cache miss.
    from agent13.core import DEFAULT_QUICK_VALUE
    messages_copy = [dict(msg) for msg in agent.messages]
    incomplete_turn = _is_incomplete_turn(messages_copy)

    context = {
        "version": CONTEXT_VERSION,
        "model": agent.model,
        "system_prompt": agent.system_prompt,
        "session_date": getattr(agent, "session_date", None),
        "last_datetime_nudge_at": getattr(agent, "_last_datetime_nudge_at", None),
        # Focus name (durable-records state, agent13.durable_records). The
        # record paths derive from the name, so only the name is saved.
        **agent.durable_records.save(),
        # Session-lifetime compaction total + original start time (additive
        # fields - absent in older saves; load defaults 0/"" = keep current).
        "chain_count": getattr(agent, "_chain_count", 0),
        "session_started_at": getattr(agent, "_session_started_at", ""),
        # Session-lifetime degenerate-nudge total (additive - absent in older
        # saves; load defaults 0 = keep current).
        "nudges_total": getattr(agent, "_degenerate_nudges_total", 0),
        # All-time processing seconds (pause-excluded). NOT additive like the
        # totals above: load CLOBBERS - the save IS the session's history, so
        # loading a different save switches the history. Absent in older saves
        # (the field post-dates them): load then starts the history at 0.
        "alltime_processing_seconds": getattr(
            agent, "alltime_processing_seconds", 0.0
        ),
        # Reasoning-effort level ("/reasoning <level>"). Additive - absent in
        # older saves; load falls back to "off" (also on an unknown value).
        "reasoning_effort": getattr(agent, "reasoning_effort_level", "off"),
        # The quick value - what the ? one-shot prefix sends (a level OR a
        # model-variant suffix). Additive; load falls back to the default
        # (also on an unknown value).
        "reasoning_quick_level": getattr(
            agent, "reasoning_quick_level", DEFAULT_QUICK_VALUE
        ),
        # Goal window (/grind). Persisted so a process restart resumes with
        # the REAL remaining time instead of restarting the clock. The two
        # question flags ride along for the crash case; load clears them
        # unconditionally (a question in flight is not resumable).
        "goal_text": getattr(agent, "_goal_text", ""),
        "goal_deadline": getattr(agent, "_goal_deadline", 0.0),
        "goal_set_at": getattr(agent, "_goal_set_at", 0.0),
        "goal_question_pending": getattr(agent, "_goal_question_pending", False),
        "goal_answer_pending": getattr(agent, "_goal_answer_pending", False),
        "messages": messages_copy,
        "token_usage": {
            "prompt": agent.prompt_tokens,
            "completion": agent.completion_tokens,
        },
        "saved_at": datetime.now().isoformat(),
        "incomplete_turn": incomplete_turn,
    }

    with open(path, "w") as f:
        json.dump(context, f, indent=2)


def load_context(agent: "Agent", path: Path | str) -> tuple[bool, str, bool]:
    """Load agent context from a file.

    Replaces the agent's messages with the loaded context.
    If the saved context had an incomplete turn, sets agent flag for resume handling.

    Args:
        agent: The Agent instance to load into.
        path: Path to the context file.

    Returns:
        Tuple of (success, message, incomplete_turn).
        If success is False, message contains error.
        incomplete_turn is True if the saved context was mid-turn.
    """
    path = Path(path)

    if not path.exists():
        return False, f"Context file not found: {path}", False

    try:
        with open(path) as f:
            context = json.load(f)
    except json.JSONDecodeError as e:
        return False, f"Invalid JSON in context file: {e}", False

    # Check version compatibility
    version = context.get("version", 0)
    if version > CONTEXT_VERSION:
        return (
            False,
            f"Context file version {version} is newer than supported {CONTEXT_VERSION}",
            False,
        )

    # Validate required fields
    if "messages" not in context:
        return False, "Context file missing 'messages' field", False

    # Load into agent
    agent.messages = context["messages"]
    # The saved prompt_tokens (restored below) describes the last LLM call of
    # the saved session, which already covers these messages. Reset the
    # safe-point bookkeeping so _estimate_current_context_tokens() does not
    # add them on top (the live agent's index is stale after a load).
    agent._msg_count_before_stream = len(agent.messages)

    # Sessions saved before injections were marked carry no flag; infer it
    # so grouping/compaction treat image messages as mid-turn.
    mark_injected_messages(agent.messages)

    # Restore other fields if present
    # Note: We intentionally do NOT restore model - user keeps their current
    # provider/model settings. The saved model is informational only.
    if "system_prompt" in context:
        agent.system_prompt = context["system_prompt"]
    if "session_date" in context and context["session_date"]:
        agent.session_date = context["session_date"]
    # Absent in saves written before the datetime nudge existed: the agent keeps
    # the stamp it was constructed with, so an old save resumes with a fresh
    # clock rather than a fabricated one. (_session_started_at itself is
    # restored below, with the other session-lifetime counters.)
    if "last_datetime_nudge_at" in context and context["last_datetime_nudge_at"]:
        agent._last_datetime_nudge_at = context["last_datetime_nudge_at"]
    if "token_usage" in context:
        agent.prompt_tokens = context["token_usage"].get("prompt", 0)
        agent.completion_tokens = context["token_usage"].get("completion", 0)

    # Restore the explicit focus name (additive field - absent in saves
    # written before focus persistence). set_focus_name() re-derives both
    # record paths from it. An explicit focus already on the agent (e.g. the
    # --focus CLI flag, applied before the continue-load) is authoritative
    # and wins over the saved value - the rule lives in DurableRecords.load.
    agent.durable_records.load(context)

    # Restore the session-lifetime compaction total and original start
    # time (additive fields - absent in saves written before persistence;
    # the agent then keeps its fresh-process values).
    agent._chain_count = int(context.get("chain_count", 0) or 0)
    saved_start = context.get("session_started_at", "")
    if saved_start:
        agent._session_started_at = saved_start
    # Goal window (/grind): restore the deadline so a process restart resumes
    # with the REAL remaining time rather than restarting the clock. Additive
    # fields - absent in older saves, where the defaults mean "no window".
    agent._goal_text = context.get("goal_text") or ""
    try:
        agent._goal_deadline = float(context.get("goal_deadline") or 0.0)
        agent._goal_set_at = float(context.get("goal_set_at") or 0.0)
    except (TypeError, ValueError):
        # A hand-edited or corrupt field must not fail the whole load.
        agent._goal_deadline = 0.0
        agent._goal_set_at = 0.0
    # A question in flight is NOT resumable: the answer it was waiting for is
    # gone. Clearing is the safe direction - waiting forever is a deadlock
    # (the hook sees the flag, does nothing, and the window stops silently,
    # which is the failure the window exists to prevent), and re-asking on
    # load would put a queue operation in the load path. The pair stays in
    # history; the model then sees its own previous answer when the question
    # is asked again, which is harmless and arguably useful.
    agent._goal_question_pending = False
    agent._goal_answer_pending = False

    # Degenerate-nudge total (additive; absent = keep the fresh value).
    agent._degenerate_nudges_total = int(context.get("nudges_total", 0) or 0)

    # Reasoning-effort level. An unknown or missing value falls back to
    # "off" (send no parameter) rather than failing the load - same pattern
    # as the goal deadline above.
    from agent13.core import REASONING_EFFORT_LEVELS

    saved_level = context.get("reasoning_effort", "off")
    agent.reasoning_effort_level = (
        saved_level if saved_level in REASONING_EFFORT_LEVELS else "off"
    )

    # Quick value (? one-shot). A saved value is a level OR a model-variant
    # suffix (":nothink"); unknown or missing falls back to the default.
    from agent13.core import DEFAULT_QUICK_VALUE, is_variant_suffix

    saved_quick = context.get("reasoning_quick_level", DEFAULT_QUICK_VALUE)
    agent.reasoning_quick_level = (
        saved_quick
        if saved_quick in REASONING_EFFORT_LEVELS or is_variant_suffix(saved_quick)
        else DEFAULT_QUICK_VALUE
    )

    # A loaded context is a new conversation: forget the previous task's
    # duration so the status bar's "dur:" starts from nothing rather than
    # showing time from a task that is no longer loaded.
    agent.task_clock.reset()

    # The all-time history belongs to the SAVE: restore it by clobber -
    # loading a different save switches the history. Older saves without the
    # field start the history at 0. (task_clock above stays reset: dur: is
    # the current task, alltime_processing_seconds is the thread.)
    agent.alltime_processing_seconds = float(
        context.get("alltime_processing_seconds", 0.0) or 0.0
    )

    # Check for incomplete turn and set agent flag.
    # Set unconditionally (True or False) so a later /load of a complete
    # context clears a stale flag from a previously loaded incomplete one.
    incomplete_turn = context.get("incomplete_turn", False)
    agent.mark_incomplete_turn(incomplete_turn)

    if is_debug_enabled():
        log_session_restore(
            path=str(path),
            message_count=len(context["messages"]),
            session_date=context.get("session_date", ""),
            incomplete_turn=incomplete_turn,
        )

    return True, f"Loaded context from {path}", incomplete_turn


def list_saves() -> list[Path]:
    """List available manual save files.

    Returns:
        List of paths to .ctx files in the manual saves directory.
    """
    saves_dir = get_saves_dir()
    return sorted(saves_dir.glob("*.ctx"))


def _is_auto_save_name_for_dir(stem: str, is_central: bool, project_name: str) -> bool:
    """Check if a filename stem is an auto-save for a specific directory type.

    Args:
        stem: Filename stem (without .ctx extension).
        is_central: True if checking a file from the central directory.
        project_name: Project name for central mode validation.

    Returns:
        True if this is a valid auto-save name for the given directory type.
    """
    if is_central:
        # Central mode: must have project prefix
        if not stem.startswith(f"{project_name}-"):
            return False
        # Check the date part
        date_part = stem[len(project_name) + 1 :]  # Skip "project-"
        return bool(_AUTO_SAVE_RE.match(date_part))
    else:
        # Local mode: must be date-only
        return bool(_AUTO_SAVE_RE.match(stem))


def list_all_saves() -> list[Path]:
    """List all save files (manual + auto) sorted by mtime, newest first.

    Manual saves appear first, auto-saves (date-based names) last.
    Used for /load tab completion.

    Files are gathered from both the project-local dir and the central dir
    — manual saves written under a central saves_location live in the
    central dir. Auto-saves are recognised by name pattern; everything
    else is manual.

    Returns:
        List of paths sorted: manual (mtime desc), then auto-saves (mtime desc).
    """
    auto_dir = get_auto_save_dir()
    saves_dir = get_saves_dir()
    project_name = Path.cwd().name

    # Gather every .ctx from both locations, deduped (home-dir runs make
    # the two dirs the same physical dir).
    seen: set[Path] = set()
    files: list[Path] = []
    for d in (saves_dir, auto_dir):
        for f in d.glob("*.ctx"):
            if f in seen:
                continue
            seen.add(f)
            files.append(f)

    same_dir = auto_dir == saves_dir
    manual: list[Path] = []
    auto_saves: list[Path] = []
    for f in files:
        if same_dir:
            is_auto = _is_auto_save_name_for_dir(
                f.stem, is_central=False, project_name=project_name
            )
        else:
            # Central mode: only the central dir holds auto-saves, and only
            # with the project-date prefix. Anything else (including manual
            # saves written to the central dir) is manual.
            is_auto = f.parent == auto_dir and _is_auto_save_name_for_dir(
                f.stem, is_central=True, project_name=project_name
            )
        (auto_saves if is_auto else manual).append(f)

    # Sort each group by mtime descending
    manual.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    auto_saves.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    return manual + auto_saves


def count_saves() -> tuple[int, int]:
    """Count auto-saves and manual saves.

    Uses the same classification as list_all_saves():
    - local mode (or when the auto-save dir equals the manual dir, e.g.
      running from the home directory): one dir, split by name pattern —
      date-only stems are auto-saves, everything else is manual
    - central mode: manual = everything in the project-local dir,
      auto = project-prefixed date files in the central dir

    Returns:
        (auto_count, manual_count)
    """
    auto_dir = get_auto_save_dir()
    saves_dir = get_saves_dir()
    project_name = Path.cwd().name

    if auto_dir == saves_dir:
        files = list(saves_dir.glob("*.ctx"))
        auto = [
            f
            for f in files
            if _is_auto_save_name_for_dir(
                f.stem, is_central=False, project_name=project_name
            )
        ]
        return len(auto), len(files) - len(auto)

    manual = list(saves_dir.glob("*.ctx"))
    auto = [
        f
        for f in auto_dir.glob("*.ctx")
        if _is_auto_save_name_for_dir(
            f.stem, is_central=True, project_name=project_name
        )
    ]
    return len(auto), len(manual)
