"""Per-project pin storage - one file INSIDE the project.

A pin makes a session setting persistent for a project directory so it
auto-applies on every startup there.  Since 2026-12-12 the pins live at
``<project>/.agent13/pins.toml``: the file IS the project, so renaming or
moving the project folder no longer orphans its pins, and the pins travel
with the project across machines.  ``.agent13/`` is already the gitignored
local-state directory, so this adds no new convention.

    # Per-project pins - settings that apply in this project only.
    # Managed by /sandbox, /devel, /thinking, /toolview, /reasoning,
    # /mcp and /tools

    [sandbox]
    mode = "permissive-closed"

    [devel]
    enabled = true

    [mcp]
    windows = "off"

    [tools]
    square_number = "off"

There is no path key - a scalar section carries its value under a fixed
semantic key (``_SCALAR_KEY``), and a MAP section is a flat
``name = "on"|"off"`` table.  In memory the shape is ``section -> value``
(``load_project_pins``), which is what the typed helpers below want.

Pin types:

- ``sandbox`` - pinned sandbox mode, managed by ``/sandbox pin`` /
  ``/sandbox unpin`` (typed helpers in :mod:`agent13.sandbox`, because the
  value is the SandboxMode enum)
- ``devel`` - pinned devel mode, managed by ``/devel pin`` / ``/devel unpin``
  (``False`` is a valid pin value, meaning "devel pinned off")
- ``reasoning`` - pinned default for the reasoning widgets (``true`` =
  collapsed), managed by ``/thinking pin`` / ``/thinking unpin``
- ``toolview`` - pinned default for the tool call/result widgets (``true`` =
  collapsed), managed by ``/toolview pin`` / ``/toolview unpin``
- ``reasoning_effort`` - pinned reasoning-effort level (``"none"``,
  ``"low"``, ...), managed by ``/reasoning pin`` / ``/reasoning unpin``
- ``reasoning_quick`` - pinned quick level, what the ``?`` one-shot prefix
  sends, managed by ``/reasoning quick pin`` / ``/reasoning quick unpin``
- ``remove_api_reasoning`` - pinned API-context reasoning strip (``true`` =
  strip), managed by ``/remove-api-reasoning pin`` / ``unpin``
- ``tool_calls_in_reasoning`` - pinned reasoning-tool-call mode (``"off"``,
  ``"notify"``, ``"execute"``), managed by ``/tool-calls pin`` / ``unpin``
- ``mcp`` - per-project MCP-server on/off, managed by ``/mcp on|off|reset``
  and the ``/mcp configure`` panel.  This one is a MAP
  (``{server: "on"|"off"}``): an absent server means "inherit the global
  ``enabled`` flag" - that third state is why the values are strings and not
  bools.
- ``tools`` - per-project built-in tool on/off, managed by ``/tools
  on|off|reset`` and the ``/tools configure`` panel.  Same MAP shape.  Names
  are EXACT tool names, never patterns - a pin is a decision about one tool,
  and the panel that writes them ticks rows.  An absent name means "follow
  the config ``enabled_tools``/``disabled_tools`` filter".

An explicit CLI flag (``--sandbox``, ``--devel``, ``--reasoning``,
``--toolview``, ``--remove-api-reasoning``) always overrides a pin.

LEGACY STORE.  Until 2026-12-12 every project's pins lived in ONE central
file, ``~/.agent13/pins.toml``, keyed by the resolved absolute project path
(``section -> {path: value}``).  That file is still READ as a fallback for a
project that has not been migrated (``load_project_pins``), and
``migrate_project_pins()`` - called once at startup, before any pin read -
moves a project's entries into its own file.  Order matters: the local file
is written FIRST, and only then are that project's entries removed from the
central file.  Central is never deleted wholesale, so projects not yet
revisited keep working unchanged.
"""

import re
import tomllib
from pathlib import Path
from typing import Optional, Union

SECTION_SANDBOX = "sandbox"
SECTION_DEVEL = "devel"
SECTION_REASONING = "reasoning"
SECTION_TOOLVIEW = "toolview"
SECTION_REASONING_EFFORT = "reasoning_effort"
SECTION_REASONING_QUICK = "reasoning_quick"
SECTION_REMOVE_API_REASONING = "remove_api_reasoning"
SECTION_TOOL_CALLS_IN_REASONING = "tool_calls_in_reasoning"
SECTION_MCP = "mcp"
SECTION_TOOLS = "tools"

_PinValue = Union[str, bool, dict]

# The on/off vocabulary, shared by every MAP-shaped pin section (``[mcp]``,
# ``[tools]``). The state is a STRING, not a bool, because absence is a real
# third state: no pin means "inherit the global rule" (a server's ``enabled``
# flag, the config tool filter), which a bool cannot express.
PIN_ON = "on"
PIN_OFF = "off"

# The key each scalar section's value lives under in the LOCAL file. Without
# a path key a section would be a bare value with no name, and a hand-edited
# file would read as noise; the key also keeps the file self-describing.
_SCALAR_KEY = {
    SECTION_SANDBOX: "mode",
    SECTION_DEVEL: "enabled",
    SECTION_REASONING: "collapsed",
    SECTION_TOOLVIEW: "collapsed",
    SECTION_REASONING_EFFORT: "level",
    SECTION_REASONING_QUICK: "level",
    SECTION_REMOVE_API_REASONING: "enabled",
    SECTION_TOOL_CALLS_IN_REASONING: "mode",
}

# Sections whose value is a {name: "on"|"off"} map rather than a scalar.
_MAP_SECTIONS = (SECTION_MCP, SECTION_TOOLS)

# A TOML bare key needs no quoting; anything else does.
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")

_LOCAL_HEADER = (
    "# Per-project pins - settings that apply in this project only.",
    "# Managed by /sandbox, /devel, /thinking, /toolview, /reasoning,",
    "# /mcp and /tools",
)

_CENTRAL_HEADER = (
    "# Per-project pins - persistent per-project settings",
    "# Managed by /sandbox, /devel, /thinking, /toolview, /reasoning,",
    "# /mcp and /tools",
)


def _is_pin_value(value) -> bool:
    """Is this a value we store? Scalars, or a {str: str} map (``[mcp]``)."""
    if isinstance(value, (str, bool)):
        return True
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        )
    return False


def _toml_key(name: str) -> str:
    """A table key, quoted only when it is not a bare key."""
    return name if _BARE_KEY.match(name) else f'"{name}"'


def _toml_value(value) -> str:
    """Render a scalar for the local file."""
    if isinstance(value, bool):
        return "true" if value else "false"
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _log(level: str, message: str, **data) -> None:
    """Best-effort debug-log line - pin storage never fails a startup."""
    try:
        from agent13.debug_log import log_event_always

        log_event_always(f"pins_{level}", {"message": message, **data})
    except Exception:
        pass


# ── Paths ───────────────────────────────────────────────────────────────────


def _get_pins_file() -> Path:
    """The LEGACY central pins file (``~/.agent13/pins.toml``)."""
    from agent13.config_paths import get_config_dir

    return get_config_dir() / "pins.toml"


def local_pins_file(project_dir: Optional[Path] = None) -> Path:
    """This project's own pins file: ``<project>/.agent13/pins.toml``."""
    if project_dir is None:
        project_dir = Path.cwd()
    return Path(project_dir).resolve() / ".agent13" / "pins.toml"


def _read_toml(path: Path) -> dict:
    """Parse a TOML file, returning {} for anything unreadable."""
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


# ── The central (legacy) file ───────────────────────────────────────────────


def load_pins() -> dict[str, dict]:
    """Load all pins from the LEGACY central pins file.

    Returns:
        Dict mapping section name -> {absolute project path -> value}.
        Empty dict if the file doesn't exist or is invalid.
    """
    data = _read_toml(_get_pins_file())
    return {
        section: {k: v for k, v in values.items() if _is_pin_value(v)}
        for section, values in data.items()
        if isinstance(values, dict)
    }


def save_pins(pins: dict[str, dict]) -> None:
    """Write all pins (every section) to the LEGACY central pins file.

    Args:
        pins: Dict mapping section name -> {absolute project path -> value}.
              Empty sections are omitted.
    """
    from agent13.config_paths import ensure_config_dir

    pins_file = _get_pins_file()
    ensure_config_dir()

    lines = list(_CENTRAL_HEADER)
    for section in sorted(pins):
        values = pins[section]
        if not values:
            continue
        scalars = {p: v for p, v in values.items() if not isinstance(v, dict)}
        maps = {p: v for p, v in values.items() if isinstance(v, dict)}
        if scalars:
            lines.append("")
            lines.append(f"[{section}]")
            for path in sorted(scalars):
                value = scalars[path]
                escaped = path.replace("\\", "\\\\")
                if isinstance(value, bool):
                    rendered = "true" if value else "false"
                else:
                    rendered = f'"{value}"'
                lines.append(f'"{escaped}" = {rendered}')
        # A MAP value (``[mcp]``) is a nested table, one key per line - so the
        # file stays hand-editable, which a one-line inline table would not.
        for path in sorted(maps):
            escaped = path.replace("\\", "\\\\")
            lines.append("")
            lines.append(f'[{section}."{escaped}"]')
            for name in sorted(maps[path]):
                lines.append(f'"{name}" = "{maps[path][name]}"')

    pins_file.write_text("\n".join(lines) + "\n")


def _central_pins_for(project_dir: Optional[Path] = None) -> dict[str, _PinValue]:
    """The central file's entries for ONE project, in the local shape."""
    if project_dir is None:
        project_dir = Path.cwd()
    key = str(Path(project_dir).resolve())
    return {
        section: values[key]
        for section, values in load_pins().items()
        if key in values
    }


def _prune_central(project_dir: Optional[Path] = None) -> None:
    """Remove this project's entries from the legacy central file.

    Only ever called AFTER the local file has been written - the central
    entry is the safety net until then.  A failure here is not fatal: the
    pin is already saved locally, and a stale central entry is inert while
    the local file exists.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    key = str(Path(project_dir).resolve())
    central = load_pins()
    changed = False
    for section in list(central):
        if key in central[section]:
            del central[section][key]
            changed = True
            if not central[section]:
                del central[section]
    if not changed:
        return
    try:
        save_pins(central)
    except Exception as e:  # pragma: no cover - unwritable config dir
        _log("prune_failed", f"could not prune central pins: {e}", path=key)


# ── The project's own file ──────────────────────────────────────────────────


def load_local_pins(project_dir: Optional[Path] = None) -> dict[str, _PinValue]:
    """Read this project's pins from its own file.

    Returns ``{}`` when there is no local file.  Scalar sections are unwrapped
    from their semantic key; a section this version does not recognise is
    returned verbatim (as a flat dict) so that a rewrite cannot silently drop
    a hand-edited or newer-version entry.
    """
    data = _read_toml(local_pins_file(project_dir))
    pins: dict[str, _PinValue] = {}
    for section, table in data.items():
        if not isinstance(table, dict):
            continue
        if section in _MAP_SECTIONS:
            pins[section] = {
                str(k): str(v) for k, v in table.items() if isinstance(v, str)
            }
        elif section in _SCALAR_KEY:
            value = table.get(_SCALAR_KEY[section])
            if _is_pin_value(value):
                pins[section] = value
        else:
            pins[section] = {
                str(k): v
                for k, v in table.items()
                if isinstance(v, (str, bool))
            }
    return pins


def save_local_pins(
    pins: dict[str, _PinValue], project_dir: Optional[Path] = None
) -> None:
    """Write this project's pins to its own file, creating ``.agent13/``.

    Raises whatever the filesystem raises (a read-only project directory) -
    the caller must surface that rather than fall back to the central file,
    or the two stores would diverge.
    """
    path = local_pins_file(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = list(_LOCAL_HEADER)
    for section in sorted(pins):
        value = pins[section]
        if section in _SCALAR_KEY and not isinstance(value, dict):
            lines.append("")
            lines.append(f"[{section}]")
            lines.append(f"{_SCALAR_KEY[section]} = {_toml_value(value)}")
        elif isinstance(value, dict) and value:
            # Map sections ([mcp], [tools]) and any unrecognised table.
            lines.append("")
            lines.append(f"[{section}]")
            for name in sorted(value):
                lines.append(f"{_toml_key(str(name))} = {_toml_value(value[name])}")

    path.write_text("\n".join(lines) + "\n")


def load_project_pins(project_dir: Optional[Path] = None) -> dict[str, _PinValue]:
    """This project's pins: its own file if it has one, else the central entry.

    The precedence is per FILE, not per section - a project that has been
    migrated is never half-read from the old store.
    """
    if local_pins_file(project_dir).exists():
        return load_local_pins(project_dir)
    return _central_pins_for(project_dir)


def _persist_local(
    pins: dict[str, _PinValue], project_dir: Optional[Path] = None
) -> None:
    """Write the project's file, then drop its stale entry from central.

    Local FIRST: if the local write raises (read-only project dir) nothing
    has been removed from the central file, so the pin is still readable
    there and the user can be told what failed.
    """
    save_local_pins(pins, project_dir)
    _prune_central(project_dir)


def migrate_project_pins(project_dir: Optional[Path] = None) -> bool:
    """Move a project's central pins into its own file. Returns True if moved.

    Run once at startup, before any pin read.  A no-op when the project
    already has a local file (local wins; the central entry is left as a
    harmless orphan) or has no central entries at all.  Any failure is
    non-fatal: the central fallback read keeps the pins working.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    if local_pins_file(project_dir).exists():
        return False
    central = _central_pins_for(project_dir)
    if not central:
        return False
    try:
        save_local_pins(central, project_dir)
    except Exception as e:
        _log("migrate_failed", f"could not write local pins: {e}")
        return False
    _prune_central(project_dir)
    return True


# ── Read / write for one section ────────────────────────────────────────────


def get_pinned(
    section: str,
    project_dir: Optional[Path] = None,
) -> Optional[_PinValue]:
    """Get the pinned value for a project directory in a section.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        project_dir: The project directory. Defaults to cwd.

    Returns:
        The pinned value, or None if no pin exists.
    """
    return load_project_pins(project_dir).get(section)


def set_pinned(
    section: str,
    value: _PinValue,
    project_dir: Optional[Path] = None,
) -> None:
    """Pin a value for a project directory in a section.

    Writes the project's own file. The first write in an un-migrated project
    carries its central pins across too, because the values are read from the
    effective set (local-or-central) and the whole set is written back.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        value: The value to pin (str or bool).
        project_dir: The project directory. Defaults to cwd.
    """
    pins = load_project_pins(project_dir)
    pins[section] = value
    _persist_local(pins, project_dir)


def remove_pin(section: str, project_dir: Optional[Path] = None) -> bool:
    """Remove a pin for a project directory in a section.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        project_dir: The project directory. Defaults to cwd.

    Returns:
        True if a pin was removed, False if no pin existed.
    """
    pins = load_project_pins(project_dir)
    if section not in pins:
        return False
    del pins[section]
    _persist_local(pins, project_dir)
    return True

# ── Boolean pins (typed helpers) ─────────────────────────────────────────────
# Sandbox pins keep their typed helpers in agent13.sandbox because the value
# is the SandboxMode enum; every other pin type here is a plain bool.


def _get_pinned_bool(
    section: str, project_dir: Optional[Path] = None
) -> Optional[bool]:
    """Get a bool pin for a project directory (None = no pin, or non-bool value)."""
    value = get_pinned(section, project_dir)
    return value if isinstance(value, bool) else None


def get_pinned_devel(project_dir: Optional[Path] = None) -> Optional[bool]:
    """Get the pinned devel mode for a project directory.

    Args:
        project_dir: The project directory. Defaults to cwd.

    Returns:
        True/False if devel mode is pinned, None if no pin exists.
    """
    return _get_pinned_bool(SECTION_DEVEL, project_dir)


def pin_devel(enabled: bool, project_dir: Optional[Path] = None) -> None:
    """Pin a devel mode for a project directory.

    Args:
        enabled: The devel mode to pin (on or off).
        project_dir: The project directory. Defaults to cwd.
    """
    set_pinned(SECTION_DEVEL, enabled, project_dir)


def unpin_devel(project_dir: Optional[Path] = None) -> bool:
    """Remove the devel pin for a project directory.

    Args:
        project_dir: The project directory. Defaults to cwd.

    Returns:
        True if a pin was removed, False if no pin existed.
    """
    return remove_pin(SECTION_DEVEL, project_dir)


# ── UI display pins ──────────────────────────────────────────────────────────
# The pinned bool means "collapsed": True = the widget family starts folded,
# False = it starts expanded. See /thinking and /toolview.


def get_pinned_reasoning(project_dir: Optional[Path] = None) -> Optional[bool]:
    """Get the pinned reasoning-widget default (True = collapsed)."""
    return _get_pinned_bool(SECTION_REASONING, project_dir)


def pin_reasoning(collapsed: bool, project_dir: Optional[Path] = None) -> None:
    """Pin the reasoning-widget default for a project directory."""
    set_pinned(SECTION_REASONING, collapsed, project_dir)


def unpin_reasoning(project_dir: Optional[Path] = None) -> bool:
    """Remove the reasoning pin. True if a pin was removed, False if none."""
    return remove_pin(SECTION_REASONING, project_dir)


def get_pinned_toolview(project_dir: Optional[Path] = None) -> Optional[bool]:
    """Get the pinned tool-widget default (True = collapsed)."""
    return _get_pinned_bool(SECTION_TOOLVIEW, project_dir)


def pin_toolview(collapsed: bool, project_dir: Optional[Path] = None) -> None:
    """Pin the tool-widget default for a project directory."""
    set_pinned(SECTION_TOOLVIEW, collapsed, project_dir)


def unpin_toolview(project_dir: Optional[Path] = None) -> bool:
    """Remove the toolview pin. True if a pin was removed, False if none."""
    return remove_pin(SECTION_TOOLVIEW, project_dir)


def get_pinned_remove_api_reasoning(
    project_dir: Optional[Path] = None,
) -> Optional[bool]:
    """Get the pinned API-context reasoning strip (True = strip)."""
    return _get_pinned_bool(SECTION_REMOVE_API_REASONING, project_dir)


def pin_remove_api_reasoning(
    strip: bool, project_dir: Optional[Path] = None
) -> None:
    """Pin the API-context reasoning strip for a project directory."""
    set_pinned(SECTION_REMOVE_API_REASONING, strip, project_dir)


def unpin_remove_api_reasoning(project_dir: Optional[Path] = None) -> bool:
    """Remove the remove-api-reasoning pin. True if removed, False if none."""
    return remove_pin(SECTION_REMOVE_API_REASONING, project_dir)


def get_pinned_tool_calls_in_reasoning(
    project_dir: Optional[Path] = None,
) -> Optional[str]:
    """Get the pinned reasoning-tool-call mode ("off", "notify", "execute").

    Deliberately unvalidated, like the reasoning-effort pin: an unknown value
    is treated as "off" at the call site, so a hand-edited pins file can only
    ever make the agent MORE conservative, never execute anything.
    """
    value = get_pinned(SECTION_TOOL_CALLS_IN_REASONING, project_dir)
    return value if isinstance(value, str) else None


def pin_tool_calls_in_reasoning(
    mode: str, project_dir: Optional[Path] = None
) -> None:
    """Pin the reasoning-tool-call mode for a project directory."""
    set_pinned(SECTION_TOOL_CALLS_IN_REASONING, mode, project_dir)


def unpin_tool_calls_in_reasoning(project_dir: Optional[Path] = None) -> bool:
    """Remove the reasoning-tool-call pin. True if removed, False if none."""
    return remove_pin(SECTION_TOOL_CALLS_IN_REASONING, project_dir)


def get_pinned_reasoning_effort(
    project_dir: Optional[Path] = None,
) -> Optional[str]:
    """Get the pinned reasoning-effort level (e.g. "none", "high"; off is
    never pinned - unpin instead)."""
    value = get_pinned(SECTION_REASONING_EFFORT, project_dir)
    return value if isinstance(value, str) else None


def pin_reasoning_effort(level: str, project_dir: Optional[Path] = None) -> None:
    """Pin the reasoning-effort level for a project directory."""
    set_pinned(SECTION_REASONING_EFFORT, level, project_dir)


def unpin_reasoning_effort(project_dir: Optional[Path] = None) -> bool:
    """Remove the reasoning-effort pin. True if a pin was removed, False if none."""
    return remove_pin(SECTION_REASONING_EFFORT, project_dir)


def get_pinned_reasoning_quick(
    project_dir: Optional[Path] = None,
) -> Optional[str]:
    """Get the pinned quick level - what the ``?`` one-shot prefix sends.

    Same shape as the session-effort pin: a level string; "off" is never
    pinned (unpin instead).
    """
    value = get_pinned(SECTION_REASONING_QUICK, project_dir)
    return value if isinstance(value, str) else None


def pin_reasoning_quick(level: str, project_dir: Optional[Path] = None) -> None:
    """Pin the quick level for a project directory."""
    set_pinned(SECTION_REASONING_QUICK, level, project_dir)


def unpin_reasoning_quick(project_dir: Optional[Path] = None) -> bool:
    """Remove the quick-level pin. True if a pin was removed, False if none."""
    return remove_pin(SECTION_REASONING_QUICK, project_dir)


# ── MAP pins ([mcp], [tools]) ────────────────────────────────────────────────
# Both sections store {name: "on"|"off"} per project. Three-state rule: a
# pinned "on"/"off" wins, and an ABSENT name means "inherit the global rule" -
# a server's ``enabled`` flag, or the config tool filter.


def _get_map_pins(section: str, project_dir: Optional[Path] = None) -> dict[str, str]:
    """One project's map pins for a section, as ``{name: "on"|"off"}``.

    Empty dict when the project has no pins in that section - every name then
    inherits its global rule.
    """
    value = get_pinned(section, project_dir)
    if not isinstance(value, dict):
        return {}
    return {str(k): str(v) for k, v in value.items()}


def _set_map_pin(
    section: str, name: str, state: str, project_dir: Optional[Path] = None
) -> None:
    """Pin one name on/off for this project in a map section.

    Args:
        section: ``SECTION_MCP`` or ``SECTION_TOOLS``.
        name: The name as configured (a server name, an exact tool name).
        state: ``"on"`` or ``"off"``.
        project_dir: The project directory. Defaults to cwd.
    """
    if state not in (PIN_ON, PIN_OFF):
        raise ValueError(f"state must be {PIN_ON!r} or {PIN_OFF!r}, got {state!r}")
    pins = load_project_pins(project_dir)
    current = pins.get(section)
    if not isinstance(current, dict):
        current = {}  # hand-edited or legacy value: start clean
    current[name] = state
    pins[section] = current
    _persist_local(pins, project_dir)


def _remove_map_pin(
    section: str, name: str, project_dir: Optional[Path] = None
) -> bool:
    """Clear one name's pin so it inherits the global rule again.

    Returns True if a pin was removed, False if there was none. Removing the
    last pinned name also drops the project's entry, so an empty table does
    not linger in the file.
    """
    pins = load_project_pins(project_dir)
    current = pins.get(section)
    if not isinstance(current, dict) or name not in current:
        return False
    del current[name]
    if current:
        pins[section] = current
    else:
        pins.pop(section, None)
    _persist_local(pins, project_dir)
    return True


def get_mcp_pins(project_dir: Optional[Path] = None) -> dict[str, str]:
    """This project's MCP pins as ``{server_name: "on"|"off"}``.

    Empty dict when the project has no MCP pins at all - every server then
    inherits its global ``enabled`` flag.
    """
    return _get_map_pins(SECTION_MCP, project_dir)


def set_mcp_pin(server: str, state: str, project_dir: Optional[Path] = None) -> None:
    """Pin one server on/off for this project.

    Args:
        server: The server name as configured (``[[mcp_servers]] name``).
        state: ``"on"`` or ``"off"``.
        project_dir: The project directory. Defaults to cwd.
    """
    _set_map_pin(SECTION_MCP, server, state, project_dir)


def remove_mcp_pin(server: str, project_dir: Optional[Path] = None) -> bool:
    """Clear one server's pin so it inherits the global flag again.

    Returns True if a pin was removed, False if there was none.
    """
    return _remove_map_pin(SECTION_MCP, server, project_dir)


def get_tool_pins(project_dir: Optional[Path] = None) -> dict[str, str]:
    """This project's tool pins as ``{tool_name: "on"|"off"}``.

    EXACT tool names, never patterns. Empty dict when the project has no tool
    pins - every tool then follows the config ``enabled_tools`` /
    ``disabled_tools`` filter.
    """
    return _get_map_pins(SECTION_TOOLS, project_dir)


def set_tool_pin(tool: str, state: str, project_dir: Optional[Path] = None) -> None:
    """Pin one tool on/off for this project.

    Args:
        tool: The exact tool name (``tools.get_tool_names()``).
        state: ``"on"`` or ``"off"``.
        project_dir: The project directory. Defaults to cwd.
    """
    _set_map_pin(SECTION_TOOLS, tool, state, project_dir)


def remove_tool_pin(tool: str, project_dir: Optional[Path] = None) -> bool:
    """Clear one tool's pin so it follows the config filter again.

    Returns True if a pin was removed, False if there was none.
    """
    return _remove_map_pin(SECTION_TOOLS, tool, project_dir)
