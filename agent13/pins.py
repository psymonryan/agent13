"""Per-project pin storage - single file: ``~/.agent13/pins.toml``.

A pin makes a session setting persistent per project directory so it
auto-applies on every startup in that directory.  Each pin type lives in
its own TOML section, keyed by the resolved absolute project path:

    # Per-project pins
    # Managed by /sandbox, /devel, /thinking, /toolview, /reasoning,
    # /mcp and /tools

    [sandbox]
    "/abs/path" = "permissive-closed"

    [devel]
    "/abs/path" = true

Currently four pin types exist:

- ``sandbox`` - pinned sandbox mode, managed by ``/sandbox pin`` /
  ``/sandbox unpin`` (typed helpers in :mod:`agent13.sandbox`)
- ``devel`` - pinned devel mode, managed by ``/devel pin`` /
  ``/devel unpin`` (typed helpers below; ``False`` is a valid pin value,
  meaning "devel pinned off")
- ``reasoning`` - pinned default for the reasoning widgets (``true`` =
  collapsed), managed by ``/thinking pin`` / ``/thinking unpin``
- ``toolview`` - pinned default for the tool call/result widgets (``true`` =
  collapsed), managed by ``/toolview pin`` / ``/toolview unpin``
- ``reasoning_effort`` - pinned reasoning-effort level (``"none"``,
  ``"low"``, ...), managed by ``/reasoning pin`` / ``/reasoning unpin``
- ``reasoning_quick`` - pinned quick level, what the ``?`` one-shot prefix
  sends (default ``"low"``), managed by ``/reasoning quick pin`` /
  ``/reasoning quick unpin``
- ``remove_api_reasoning`` - pinned API-context reasoning strip (``true`` =
  strip), managed by ``/remove-api-reasoning pin`` /
  ``/remove-api-reasoning unpin``
- ``mcp`` - per-project MCP-server on/off, managed by ``/mcp on|off|reset``
  and the ``/mcp configure`` panel. This one is a MAP per project
  (``{server: "on"|"off"}``) rather than a scalar, and it is written as a
  nested table:

      [mcp."/abs/path"]
      windows = "off"

  An absent server means "inherit the global ``enabled`` flag" - that third
  state is why the values are strings and not bools.
- ``tools`` - per-project built-in tool on/off, managed by ``/tools
  on|off|reset`` and the ``/tools configure`` panel. Same MAP shape as
  ``[mcp]``:

      [tools."/abs/path"]
      "command" = "off"

  Names are EXACT tool names, never patterns - a pin is a decision about one
  tool, and the panel that writes them ticks rows. An absent name means
  "follow the config ``enabled_tools``/``disabled_tools`` filter".

An explicit CLI flag (``--sandbox``, ``--devel``, ``--reasoning``,
``--toolview``, ``--remove-api-reasoning``) always overrides a pin.
"""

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


def _is_pin_value(value) -> bool:
    """Is this a value we store? Scalars, or a {str: str} map (``[mcp]``)."""
    if isinstance(value, (str, bool)):
        return True
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        )
    return False


def _get_pins_file() -> Path:
    """Return the path to the pins file."""
    from agent13.config_paths import get_config_dir

    return get_config_dir() / "pins.toml"


def load_pins() -> dict[str, dict]:
    """Load all pins from the pins file.

    Returns:
        Dict mapping section name -> {absolute project path -> value}.
        Sandbox values are strings, devel values are bools.
        Empty dict if the file doesn't exist or is invalid.
    """
    pins_file = _get_pins_file()
    if not pins_file.exists():
        return {}

    try:
        with open(pins_file, "rb") as f:
            data = tomllib.load(f)
    except Exception:
        return {}

    return {
        section: {k: v for k, v in values.items() if _is_pin_value(v)}
        for section, values in data.items()
        if isinstance(values, dict)
    }


def save_pins(pins: dict[str, dict]) -> None:
    """Write all pins (every section) to the pins file.

    Args:
        pins: Dict mapping section name -> {absolute project path -> value}.
              Empty sections are omitted.
    """
    from agent13.config_paths import ensure_config_dir

    pins_file = _get_pins_file()
    ensure_config_dir()

    lines = [
        "# Per-project pins - persistent per-project settings",
        "# Managed by /sandbox, /devel, /thinking, /toolview, /reasoning,",
        "# /mcp and /tools",
    ]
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
    if project_dir is None:
        project_dir = Path.cwd()
    key = str(project_dir.resolve())
    return load_pins().get(section, {}).get(key)


def set_pinned(
    section: str,
    value: _PinValue,
    project_dir: Optional[Path] = None,
) -> None:
    """Pin a value for a project directory in a section.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        value: The value to pin (str or bool).
        project_dir: The project directory. Defaults to cwd.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    pins = load_pins()
    pins.setdefault(section, {})[str(project_dir.resolve())] = value
    save_pins(pins)


def remove_pin(section: str, project_dir: Optional[Path] = None) -> bool:
    """Remove a pin for a project directory in a section.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        project_dir: The project directory. Defaults to cwd.

    Returns:
        True if a pin was removed, False if no pin existed.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    key = str(project_dir.resolve())
    pins = load_pins()
    section_pins = pins.get(section, {})
    if key not in section_pins:
        return False
    del section_pins[key]
    if section_pins:
        pins[section] = section_pins
    else:
        pins.pop(section, None)
    save_pins(pins)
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
    if project_dir is None:
        project_dir = Path.cwd()
    key = str(project_dir.resolve())
    pins = load_pins()
    project_pins = pins.setdefault(section, {}).get(key)
    if not isinstance(project_pins, dict):
        project_pins = {}  # hand-edited or legacy value: start clean
    project_pins[name] = state
    pins[section][key] = project_pins
    save_pins(pins)


def _remove_map_pin(
    section: str, name: str, project_dir: Optional[Path] = None
) -> bool:
    """Clear one name's pin so it inherits the global rule again.

    Returns True if a pin was removed, False if there was none. Removing the
    last pinned name also drops the project's entry, so an empty table does
    not linger in the file.
    """
    if project_dir is None:
        project_dir = Path.cwd()
    key = str(project_dir.resolve())
    pins = load_pins()
    project_pins = pins.get(section, {}).get(key)
    if not isinstance(project_pins, dict) or name not in project_pins:
        return False
    del project_pins[name]
    if project_pins:
        pins[section][key] = project_pins
    else:
        del pins[section][key]
        if not pins[section]:
            pins.pop(section, None)
    save_pins(pins)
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
