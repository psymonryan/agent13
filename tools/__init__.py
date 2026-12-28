"""
Tools package with decorator-based registration and auto-discovery.

Usage:
    from tools import tool, TOOLS, execute_tool

    @tool
    def my_function(arg: str) -> str:
        '''Description of function.

        Args:
            arg: Description of arg

        Returns:
            Description of return value
        '''
        return arg
"""

import os
import json
import asyncio
import inspect
import importlib
import types
from dataclasses import dataclass, field
from typing import get_type_hints, get_origin, get_args, Callable, Union


@dataclass
class ToolResult:
    """Structured tool result that can carry images alongside text.

    Tools may return a plain string (backward compatible) or a ToolResult.
    When images are present, the core routes them based on vision config.

    Attributes:
        text: The text portion of the result (always present)
        images: List of data URIs (e.g. "data:image/png;base64,...")
        question: Optional prompt for the sidecar vision model.
                  If empty, a generic description template is used.
    """

    text: str
    images: list[str] = field(default_factory=list)
    question: str = ""

    def __str__(self) -> str:
        return self.text


# Lazy import to avoid circular dependency with agent package
_log_event = None
_log_error = None
_truncate_for_log = None


def _get_log_functions():
    global _log_event, _log_error, _truncate_for_log  # noqa: F824
    if _log_event is None:
        try:
            from agent13.debug_log import log_event, log_error, truncate_for_log

            globals()["_log_event"] = log_event
            globals()["_log_error"] = log_error
            globals()["_truncate_for_log"] = truncate_for_log
        except ImportError:
            # Logging not available, use no-op functions
            globals()["_log_event"] = lambda *args, **kwargs: None
            globals()["_log_error"] = lambda *args, **kwargs: None
            globals()["_truncate_for_log"] = lambda x, max_len=100: (
                x[:max_len] if len(x) > max_len else x
            )
    return _log_event, _log_error, _truncate_for_log


# Registry for sync tools
_registry: dict[str, Callable] = {}
# Registry for async tools
_async_registry: dict[str, Callable] = {}
_schemas: list[dict] = []
# Map of tool name -> list of group names
_tool_groups_map: dict[str, list[str]] = {}
# Per-tool tool-result character caps (declared via @tool(max_result_chars=...)).
# A cap here wins over the global [tools] max_result_chars config.
_tool_max_result_chars: dict[str, int] = {}
_discovered = False


def _python_type_to_json_schema(python_type: type) -> dict:
    """Convert Python type hints to JSON schema types."""
    type_map = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }

    # Handle Optional[X] / Union[X, None] - BOTH spellings: typing.Optional
    # (get_origin -> typing.Union) and PEP 604 `X | None` (get_origin ->
    # types.UnionType). Missing the second one made `dict | None` publish as
    # {"type": "string"} - the ask_user bug of 2026-12-18, where the schema
    # and the validator disagreed on the type and every call failed.
    origin = get_origin(python_type)
    if origin is Union or origin is types.UnionType:
        args = get_args(python_type)
        # Find the non-None type and recurse
        for arg in args:
            if arg is not type(None):
                return _python_type_to_json_schema(arg)

    # Handle generic types like list[str], list[int], etc.
    if origin is list:
        args = get_args(python_type)
        if args:
            item_type = _python_type_to_json_schema(args[0])
            return {"type": "array", "items": item_type}
        return {"type": "array"}

    return type_map.get(python_type, {"type": "string"})


def _parse_docstring(docstring: str) -> tuple[str, dict[str, str]]:
    """
    Parse docstring to extract description and parameter descriptions.

    Returns:
        Tuple of (main_description, param_descriptions dict)
    """
    if not docstring:
        return "", {}

    lines = docstring.strip().split("\n")
    main_desc = []
    param_descs = {}
    current_param = None
    in_args_section = False

    for line in lines:
        stripped = line.strip()

        # Check for Args: section
        if stripped.lower().startswith("args:"):
            in_args_section = True
            continue

        # Check for other sections that end Args:
        if stripped.lower().startswith(("returns:", "raises:", "example:", "note:")):
            in_args_section = False
            current_param = None
            continue

        if in_args_section:
            # Parse parameter line: "param: description"
            if ":" in stripped and not stripped.startswith(" "):
                parts = stripped.split(":", 1)
                current_param = parts[0].strip()
                param_descs[current_param] = parts[1].strip() if len(parts) > 1 else ""
            elif current_param and stripped:
                # Continuation of previous param description
                param_descs[current_param] += " " + stripped
        else:
            # Main description
            if stripped:
                main_desc.append(stripped)

    return " ".join(main_desc), param_descs


def tool(
    func: Callable | None = None,
    *,
    is_async: bool = False,
    timeout: float | None = None,
    groups: list[str] | None = None,
    max_result_chars: int | None = None,
    required: list[str] | None = None,
) -> Callable:
    """
    Decorator to register a function as a tool.

    Supports both @tool and @tool(is_async=True) syntax.

    Args:
        func: The tool function (when used as @tool without parens)
        is_async: Whether the function is async (default: False)
        timeout: Maximum execution time in seconds (default: None)
        groups: List of group names this tool belongs to (default: None)
                Tools in the "devel" group are hidden unless --devel is active.
        max_result_chars: Per-tool cap on the result's text size in chars
                (default: None = the global [tools] max_result_chars applies).
                Over-cap results are spilled to a temp file; the model gets
                head + marker + tail.
        required: Extra parameter names to force into the schema's required
                list. A parameter is only listed as required when it has no
                default, so a tool whose parameters all default emits no
                required key at all; pass the names that must be required.

    Extracts schema from type hints and docstring.
    """

    def decorator(f: Callable) -> Callable:
        name = f.__name__
        docstring = f.__doc__ or ""
        description, param_descs = _parse_docstring(docstring)

        # Store timeout in function metadata
        if timeout is not None:
            f._tool_timeout = timeout

        # Store groups in function metadata
        if groups:
            f._tool_groups = groups
        else:
            f._tool_groups = []

        # Store the per-tool result cap in function metadata
        f._max_result_chars = max_result_chars

        # Get type hints
        hints = get_type_hints(f)
        sig = inspect.signature(f)

        # Build parameters schema
        properties = {}
        required_params = list(required) if required else []
        seen = set(required_params)

        for param_name, param in sig.parameters.items():
            if param_name == "return":
                continue

            param_type = hints.get(param_name, str)
            param_schema = _python_type_to_json_schema(param_type)

            # Add description from docstring if available
            if param_name in param_descs:
                param_schema["description"] = param_descs[param_name]

            properties[param_name] = param_schema

            # Mark as required if no default value
            if param.default is inspect.Parameter.empty and param_name not in seen:
                required_params.append(param_name)
                seen.add(param_name)

        # Build the full schema
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description or f"Execute {name}",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                },
            },
        }

        if required_params:
            schema["function"]["parameters"]["required"] = required_params

        # Register in appropriate registry
        if is_async:
            _async_registry[name] = f
        else:
            _registry[name] = f
        _schemas.append(schema)

        # Track group membership
        if groups:
            _tool_groups_map[name] = groups

        # Track the per-tool result cap
        if max_result_chars is not None:
            _tool_max_result_chars[name] = max_result_chars

        # Store the EXPLICIT required list for the executor's missing-argument
        # guard (auto-required no-default params keep their TypeError path).
        f._tool_required = list(required) if required else []

        return f

    # Handle both @tool and @tool(...) calling conventions
    if func is not None:
        return decorator(func)
    return decorator


def _get_coercion_type(expected_type) -> type | None:
    """Extract the type to coerce to from a type hint.

    Handles simple types (int, float, bool, str) and Optional types
    (int | None, str | None). Returns None if coercion is not
    needed/supported.
    """
    # Direct match for simple types
    if expected_type in (int, float, bool, str):
        return expected_type

    # Handle Optional[X] which is Union[X, None]
    origin = get_origin(expected_type)
    if origin is Union or origin is types.UnionType:
        args = get_args(expected_type)
        # Look for a coercible type in the union args
        for arg in args:
            if arg in (int, float, bool, str):
                return arg

    return None


async def execute_tool(name: str, arguments: dict) -> "str | ToolResult":
    """Execute a registered tool by name with given arguments.

    This is async to support both sync and async tools.
    Sync tools are run in a thread pool to avoid blocking.

    Returns:
        str or ToolResult. Tools may return either; ToolResult carries
        optional image data for vision routing.
    """
    # Ensure tools are discovered before execution
    _ensure_discovered()

    log_event, log_error, truncate_for_log = _get_log_functions()

    # Check async registry first
    if name in _async_registry:
        return await _execute_async_tool(name, arguments, log_event, log_error)

    # Check sync registry
    if name not in _registry:
        error_msg = f"Unknown tool: {name}"
        log_event(
            "tool_error", {"name": name, "error": error_msg, "arguments": arguments}
        )
        return json.dumps({"error": error_msg})

    # Sync tool - run in executor to avoid blocking
    return await _execute_sync_tool_in_executor(name, arguments, log_event, log_error)


def _coerce_arguments(func: Callable, arguments: dict) -> dict:
    """Coerce argument types based on function signature.

    Handles forward coercion (str→int/float/bool) and reverse coercion
    (int/float/bool→str) as well as float→int and bool→int conversions.
    Uncoerceable types (e.g. list→str) produce clear errors.
    """
    hints = get_type_hints(func)
    sig = inspect.signature(func)
    coerced_args = {}

    for param_name, param in sig.parameters.items():
        if param_name not in arguments:
            continue

        value = arguments[param_name]
        expected_type = hints.get(param_name)

        # Determine if we need to coerce and to what type
        coerce_to = _get_coercion_type(expected_type)

        # Already the correct type — no coercion needed
        # Use type() not isinstance() to avoid bool/isinstance(int) trap
        if coerce_to is not None and type(value) is coerce_to:
            coerced_args[param_name] = value
            continue

        # --- Forward coercion: str → int/float/bool ---
        if isinstance(value, str) and coerce_to is not None:
            try:
                if coerce_to is int:
                    value = int(value)
                elif coerce_to is float:
                    value = float(value)
                elif coerce_to is bool:
                    # Handle common string representations of booleans
                    if value.lower() in ("true", "1", "yes"):
                        value = True
                    elif value.lower() in ("false", "0", "no"):
                        value = False
                    else:
                        value = bool(value)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Parameter '{param_name}' expects {coerce_to.__name__}, "
                    f"got string '{value}' that cannot be converted"
                )

        # --- Reverse coercion: non-str → str ---
        elif coerce_to is str and not isinstance(value, str):
            if isinstance(value, bool):
                # JSON booleans — convert to "true"/"false"
                value = "true" if value else "false"
            elif isinstance(value, (int, float)):
                value = str(value)
            else:
                # list, dict, None, etc — reject clearly
                raise ValueError(
                    f"Parameter '{param_name}' expects str, "
                    f"got {type(value).__name__} which cannot be converted"
                )

        # --- Float → Int coercion ---
        elif coerce_to is int and isinstance(value, float):
            # Reject non-integer floats (e.g. 8.5 → error)
            if value != int(value):
                raise ValueError(
                    f"Parameter '{param_name}' expects int, "
                    f"got {value} which is not a whole number"
                )
            value = int(value)

        # --- Bool → Int coercion ---
        elif coerce_to is int and isinstance(value, bool):
            value = 1 if value else 0

        coerced_args[param_name] = value

    return coerced_args


def _missing_required_guard(name: str, func, arguments: dict) -> "str | None":
    """Executor error JSON when an EXPLICITLY required argument is absent.

    Echoes the keys ACTUALLY received: "you sent it wrong" vs "it never
    arrived" is undiagnosable from a bare missing-argument error (a field
    report from another agent's harness, 2026-12-23 - its parallel calls
    failed identically and a retry "fixed" them, with no way to tell a
    transport drop from a model mistake). The shape is the executor's
    {"error": ...} convention, which _tool_result_failed already scores as
    a failure, so the /tools gauge stays honest.
    """
    required = getattr(func, "_tool_required", [])
    missing = [r for r in required if r not in arguments]
    if not missing:
        return None
    received = ", ".join(sorted(arguments)) if arguments else "nothing"
    msg = (
        f"Missing required argument: {', '.join(missing)} (received: {received}). "
        "If you sent it, the arguments were dropped in transit - retry once; "
        "a persistent drop is a harness bug, not yours."
    )
    return json.dumps({"error": msg, "missing": missing, "received": sorted(arguments)})


async def _execute_async_tool(name: str, arguments: dict, log_event, log_error) -> "str | ToolResult":
    """Execute an async tool."""
    try:
        func = _async_registry[name]
        guard = _missing_required_guard(name, func, arguments)
        if guard:
            log_event("tool_missing_required", {"name": name, "arguments": arguments})
            return guard
        coerced_args = _coerce_arguments(func, arguments)

        # Check for timeout
        timeout = getattr(func, "_tool_timeout", None)
        if timeout:
            result = await asyncio.wait_for(func(**coerced_args), timeout=timeout)
        else:
            result = await func(**coerced_args)

        # Pass through ToolResult unchanged (carries image data)
        if isinstance(result, ToolResult):
            log_event(
                "tool_execution",
                {
                    "name": name,
                    "arguments": arguments,
                    "result": result.text,
                },
            )
            return result

        result_str = (
            json.dumps(result, indent=2)
            if isinstance(result, (dict, list))
            else json.dumps(result)
        )
        log_event(
            "tool_execution",
            {
                "name": name,
                "arguments": arguments,
                "result": result_str,
            },
        )
        return result_str
    except asyncio.TimeoutError:
        error_msg = f"Tool timed out after {timeout} seconds"
        log_error(
            TimeoutError(error_msg),
            {"context": "tool_execution", "name": name, "arguments": arguments},
        )
        return json.dumps({"error": error_msg})
    except Exception as e:
        log_error(
            e, {"context": "tool_execution", "name": name, "arguments": arguments}
        )
        return json.dumps({"error": str(e)})


async def _execute_sync_tool_in_executor(
    name: str, arguments: dict, log_event, log_error
) -> "str | ToolResult":
    """Execute a sync tool in a thread pool executor."""
    try:
        func = _registry[name]
        guard = _missing_required_guard(name, func, arguments)
        if guard:
            log_event("tool_missing_required", {"name": name, "arguments": arguments})
            return guard
        coerced_args = _coerce_arguments(func, arguments)

        # Run sync function in executor
        loop = asyncio.get_running_loop()

        # Check for timeout
        timeout = getattr(func, "_tool_timeout", None)
        if timeout:
            result = await asyncio.wait_for(
                loop.run_in_executor(None, lambda: func(**coerced_args)),
                timeout=timeout,
            )
        else:
            result = await loop.run_in_executor(None, lambda: func(**coerced_args))

        # Pass through ToolResult unchanged (carries image data)
        if isinstance(result, ToolResult):
            log_event(
                "tool_execution",
                {
                    "name": name,
                    "arguments": arguments,
                    "result": result.text,
                },
            )
            return result

        result_str = (
            json.dumps(result, indent=2)
            if isinstance(result, (dict, list))
            else json.dumps(result)
        )
        log_event(
            "tool_execution",
            {
                "name": name,
                "arguments": arguments,
                "result": result_str,
            },
        )
        return result_str
    except asyncio.TimeoutError:
        error_msg = f"Tool timed out after {timeout} seconds"
        log_error(
            TimeoutError(error_msg),
            {"context": "tool_execution", "name": name, "arguments": arguments},
        )
        return json.dumps({"error": error_msg})
    except Exception as e:
        log_error(
            e, {"context": "tool_execution", "name": name, "arguments": arguments}
        )
        return json.dumps({"error": str(e)})


def get_tools() -> list[dict]:
    """Get list of all registered tool schemas."""
    _ensure_discovered()
    return _schemas.copy()


def name_matches(name: str, patterns: list[str]) -> bool:
    """Check if a name matches any of the provided patterns.

    Supports two forms (case-insensitive):
    - Glob wildcards using fnmatch (e.g., 'tui_*')
    - Regex when prefixed with 're:' (e.g., 're:^tui.*')

    Args:
        name: Tool name to check
        patterns: List of patterns to match against

    Returns:
        True if name matches any pattern
    """
    import re as _re
    import functools
    from fnmatch import fnmatch

    @functools.lru_cache(maxsize=256)
    def _compile_icase(expr: str):
        try:
            return _re.compile(expr, _re.IGNORECASE)
        except _re.error:
            return None

    n = name.lower()
    for raw in patterns:
        if not (p := (raw or "").strip()):
            continue

        if p.startswith("re:"):
            rx = _compile_icase(p.removeprefix("re:"))
            if rx is not None and rx.fullmatch(name) is not None:
                return True
        elif fnmatch(n, p.lower()):
            return True

    return False


def apply_tool_filter(
    name: str,
    enabled_tools: list[str] | None,
    disabled_tools: list[str] | None,
    tool_pins: dict[str, str] | None = None,
) -> bool:
    """Apply the config-level enabled/disabled filter to a single tool name.

    This is the reusable form of the filter that ``get_filtered_tools`` applies
    per schema and that ``Agent.get_all_tools`` applies to MCP tools (which
    aren't in the ``TOOLS`` registry). Both call sites share this function so
    the whitelist/blacklist semantics stay in one place.

    Rules:
    - If ``enabled_tools`` is non-empty, whitelist mode: only names matching
      a pattern pass (``disabled_tools`` is ignored).
    - Else if ``disabled_tools`` is non-empty, blacklist mode: names matching
      a pattern are excluded.
    - Otherwise (both empty/None), everything passes.
    - A project PIN for this exact name then overrides the result, in BOTH
      directions (``[tools]`` in ``pins.toml``). It is applied AFTER the
      config rule and is deliberately NOT merged into the lists: a non-empty
      ``enabled_tools`` means whitelist mode, so merging a pinned name into it
      would flip the filter into whitelist mode and hide every tool the
      whitelist does not name.

    Args:
        name: Tool name to check.
        enabled_tools: Whitelist patterns (empty/None = no whitelist).
        disabled_tools: Blacklist patterns (applied only if no whitelist).
        tool_pins: ``{exact_name: "on"|"off"}`` for this project (None = none).

    Returns:
        True if the tool passes the filter, False if it should be excluded.
    """
    # Imported here, not at module level: ``agent13`` imports this package on
    # its way up (agent13.core needs ToolResult), so a top-level import of
    # agent13.pins from here breaks a plain ``import tools``.
    from agent13.pins import PIN_OFF, PIN_ON

    if enabled_tools:
        allowed = name_matches(name, enabled_tools)
    elif disabled_tools:
        allowed = not name_matches(name, disabled_tools)
    else:
        allowed = True

    pin = (tool_pins or {}).get(name)
    if pin == PIN_ON:
        return True
    if pin == PIN_OFF:
        return False
    return allowed


def get_filtered_tools(
    devel: bool = False,
    skills: bool = False,
    enabled_tools: list[str] | None = None,
    disabled_tools: list[str] | None = None,
    tool_pins: dict[str, str] | None = None,
) -> list[dict]:
    """Get tool schemas filtered by devel/skills mode and config-level allow/deny lists.

    Filtering is applied in order:
    1. Group filter: tools in the "devel" group are hidden unless devel=True
    2. Group filter: tools in the "skills" group are hidden unless skills=True
    3. Config filter: if enabled_tools is non-empty, only matching tools pass
       (whitelist); otherwise disabled_tools acts as a blacklist. A project
       pin for an exact name overrides this step in both directions.

    Args:
        devel: If True, include tools in the "devel" group (default: False)
        skills: If True, include tools in the "skills" group (default: False)
        enabled_tools: Whitelist patterns (empty/None = all pass)
        disabled_tools: Blacklist patterns (applied only if enabled_tools empty)
        tool_pins: ``{exact_name: "on"|"off"}`` for this project (None = none)

    Returns:
        Filtered list of tool schemas
    """
    _ensure_discovered()

    # Start with all schemas
    result = []
    for schema in _schemas:
        tool_name = schema["function"]["name"]

        # 1. Group filter: hide "devel" group unless in devel mode
        tool_groups = _tool_groups_map.get(tool_name, [])
        if not devel and "devel" in tool_groups:
            continue

        # 2. Group filter: hide "skills" group unless in skills mode
        if not skills and "skills" in tool_groups:
            continue

        # 3. Config-level enabled/disabled filter (with this project's pins)
        if not apply_tool_filter(tool_name, enabled_tools, disabled_tools, tool_pins):
            continue

        result.append(schema)

    return result


def get_tool_groups(name: str) -> list[str]:
    """Get the groups a tool belongs to.

    Args:
        name: Tool name

    Returns:
        List of group names (empty if tool has no groups)
    """
    _ensure_discovered()
    return _tool_groups_map.get(name, [])


def get_tool_max_result_chars(name: str) -> int | None:
    """Get the per-tool result character cap declared on the tool.

    Args:
        name: The tool name

    Returns:
        The cap (chars) if the tool declared one via
        @tool(max_result_chars=...), else None (the global [tools]
        max_result_chars config applies).
    """
    return _tool_max_result_chars.get(name)


def get_tool_names() -> list[str]:
    """Get list of all registered tool names (sync and async)."""
    _ensure_discovered()
    return list(_registry.keys()) + list(_async_registry.keys())


def is_tool_async(name: str) -> bool:
    """Check if a tool is async."""
    _ensure_discovered()
    return name in _async_registry


def get_async_tools() -> list[str]:
    """Get list of async tool names."""
    _ensure_discovered()
    return list(_async_registry.keys())


def get_sync_tools() -> list[str]:
    """Get list of sync tool names."""
    _ensure_discovered()
    return list(_registry.keys())


def _ensure_discovered():
    """Lazily discover tools on first access."""
    global _discovered
    if _discovered:
        return
    _discovered = True
    _auto_discover()


def _auto_discover():
    """Auto-discover and import all tool modules in this package."""
    package_dir = os.path.dirname(__file__)

    for filename in os.listdir(package_dir):
        if (
            filename.endswith(".py")
            and filename != "__init__.py"
            and not filename.startswith("_")
        ):
            module_name = filename[:-3]  # Remove .py extension
            try:
                importlib.import_module(f".{module_name}", package=__name__)
            except Exception as e:
                print(
                    f"Warning: Failed to import tool module {module_name}: {e}",
                    file=__import__("sys").stderr,
                )


# Export TOOLS for backward compatibility
TOOLS = _schemas
