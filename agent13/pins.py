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
(``load_local_pins``), which is what the typed helpers below want.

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

The typed helpers for the scalar pin types (``get_pinned_devel``,
``pin_devel``, ``unpin_devel``, ...) are generated from the ``_SCALAR_PINS``
table below, so adding a pin type is one row there plus its section constant.

Until 2026-12-12 every project's pins lived in ONE central file,
``~/.agent13/pins.toml``, keyed by the resolved absolute project path.  The
0.7.2 release migrated that file into the project-local one; the central
store is no longer read or written.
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

# One row per scalar pin type: section -> (the TOML key its value lives
# under, the Python type the typed getter accepts). Without a path key a
# section would be a bare value with no name, and a hand-edited file would
# read as noise; the key also keeps the file self-describing.
_SCALAR_PINS = {
    SECTION_SANDBOX: ("mode", str),
    SECTION_DEVEL: ("enabled", bool),
    SECTION_REASONING: ("collapsed", bool),
    SECTION_TOOLVIEW: ("collapsed", bool),
    SECTION_REASONING_EFFORT: ("level", str),
    SECTION_REASONING_QUICK: ("level", str),
    SECTION_REMOVE_API_REASONING: ("enabled", bool),
    SECTION_TOOL_CALLS_IN_REASONING: ("mode", str),
}

# The key each scalar section's value lives under in the file.
_SCALAR_KEY = {section: key for section, (key, _) in _SCALAR_PINS.items()}

# Sections whose value is a {name: "on"|"off"} map rather than a scalar.
_MAP_SECTIONS = (SECTION_MCP, SECTION_TOOLS)

# A TOML bare key needs no quoting; anything else does.
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")

_LOCAL_HEADER = (
    "# Per-project pins - settings that apply in this project only.",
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


# ── Paths ───────────────────────────────────────────────────────────────────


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


# ── The project's own file ─────────────────────────────────────────────────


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
    the caller must surface that to the user.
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
    return load_local_pins(project_dir).get(section)


def set_pinned(
    section: str,
    value: _PinValue,
    project_dir: Optional[Path] = None,
) -> None:
    """Pin a value for a project directory in a section.

    Writes the project's own file.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        value: The value to pin (str or bool).
        project_dir: The project directory. Defaults to cwd.
    """
    pins = load_local_pins(project_dir)
    pins[section] = value
    save_local_pins(pins, project_dir)


def remove_pin(section: str, project_dir: Optional[Path] = None) -> bool:
    """Remove a pin for a project directory in a section.

    Args:
        section: Pin section name (e.g. ``SECTION_DEVEL``).
        project_dir: The project directory. Defaults to cwd.

    Returns:
        True if a pin was removed, False if no pin existed.
    """
    pins = load_local_pins(project_dir)
    if section not in pins:
        return False
    del pins[section]
    save_local_pins(pins, project_dir)
    return True


# ── Scalar pins (typed helpers) ────────────────────────────────────────────
# Sandbox pins keep their typed helpers in agent13.sandbox because the value
# is the SandboxMode enum. Every other scalar pin type gets a (get, pin,
# unpin) trio generated from the _SCALAR_PINS table: the getter returns the
# value only when it has the section's type (None = no pin, or a hand-edited
# value of the wrong type), the pinner writes it, the unpinner removes it.


def _scalar_helpers(section: str):
    """The (get, pin, unpin) trio for one scalar pin type."""
    value_type = _SCALAR_PINS[section][1]

    def get(project_dir: Optional[Path] = None):
        value = get_pinned(section, project_dir)
        return value if isinstance(value, value_type) else None

    def pin(value, project_dir: Optional[Path] = None) -> None:
        set_pinned(section, value, project_dir)

    def unpin(project_dir: Optional[Path] = None) -> bool:
        return remove_pin(section, project_dir)

    get.__name__ = get.__qualname__ = f"get_pinned_{section}"
    pin.__name__ = pin.__qualname__ = f"pin_{section}"
    unpin.__name__ = unpin.__qualname__ = f"unpin_{section}"
    return get, pin, unpin


# devel: True/False = devel mode on/off (False is a valid pin value)
get_pinned_devel, pin_devel, unpin_devel = _scalar_helpers(SECTION_DEVEL)

# reasoning / toolview: True = the widget family starts collapsed
get_pinned_reasoning, pin_reasoning, unpin_reasoning = _scalar_helpers(
    SECTION_REASONING
)
get_pinned_toolview, pin_toolview, unpin_toolview = _scalar_helpers(
    SECTION_TOOLVIEW
)

# remove_api_reasoning: True = strip reasoning from the API context
(
    get_pinned_remove_api_reasoning,
    pin_remove_api_reasoning,
    unpin_remove_api_reasoning,
) = _scalar_helpers(SECTION_REMOVE_API_REASONING)

# tool_calls_in_reasoning: "off" | "notify" | "execute" (unvalidated: an
# unknown value is treated as "off" at the call site, so a hand-edited file
# can only make the agent MORE conservative)
(
    get_pinned_tool_calls_in_reasoning,
    pin_tool_calls_in_reasoning,
    unpin_tool_calls_in_reasoning,
) = _scalar_helpers(SECTION_TOOL_CALLS_IN_REASONING)

# reasoning_effort / reasoning_quick: a level string ("none", "low", "high",
# ":nothink", ...); "off" is never pinned - unpin instead
get_pinned_reasoning_effort, pin_reasoning_effort, unpin_reasoning_effort = (
    _scalar_helpers(SECTION_REASONING_EFFORT)
)
get_pinned_reasoning_quick, pin_reasoning_quick, unpin_reasoning_quick = (
    _scalar_helpers(SECTION_REASONING_QUICK)
)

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
    pins = load_local_pins(project_dir)
    current = pins.get(section)
    if not isinstance(current, dict):
        current = {}  # hand-edited value of the wrong shape: start clean
    current[name] = state
    pins[section] = current
    save_local_pins(pins, project_dir)


def _remove_map_pin(
    section: str, name: str, project_dir: Optional[Path] = None
) -> bool:
    """Clear one name's pin so it inherits the global rule again.

    Returns True if a pin was removed, False if there was none. Removing the
    last pinned name also drops the project's entry, so an empty table does
    not linger in the file.
    """
    pins = load_local_pins(project_dir)
    current = pins.get(section)
    if not isinstance(current, dict) or name not in current:
        return False
    del current[name]
    if current:
        pins[section] = current
    else:
        pins.pop(section, None)
    save_local_pins(pins, project_dir)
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
