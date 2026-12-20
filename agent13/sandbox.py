"""Sandbox management for secure command execution.

Uses macOS Seatbelt sandboxing via sandbox-exec to restrict file and network access.
"""

import os
import platform
import shutil
import subprocess
import asyncio
import signal
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import tomllib

from agent13.config_paths import get_config_file
from agent13.stream_capture import Captured, StreamCapture

# Hard cap on the command tool's timeout argument, in seconds.
# Shared by the clamp in tools/command.py and the timeout error messages
# in sandbox.py / remote_exec.py so the taught max matches the enforced max.
MAX_COMMAND_TIMEOUT = 1200.0

# Encoding for subprocess output
# Windows: Use OEM code page (what cmd.exe/native programs output)
# Unix: Use UTF-8 (standard terminal encoding)
if sys.platform == "win32":
    import ctypes

    _SUBPROCESS_ENCODING = f"cp{ctypes.windll.kernel32.GetOEMCP()}"
else:
    _SUBPROCESS_ENCODING = "utf-8"


def _decode_output(data: bytes) -> str:
    """Decode captured subprocess bytes for tool output.

    Decodes with the platform encoding (OEM codepage on Windows, utf-8
    elsewhere). CRLF is normalized to LF: Windows text-mode children emit
    CRLF, and tool output must be platform-consistent LF text (the model
    and byte-exact comparisons both assume it).
    """
    return data.decode(_SUBPROCESS_ENCODING, errors="replace").replace("\r\n", "\n")


def get_temp_dir() -> str:
    """Return the appropriate temp directory for the current platform.

    On POSIX systems (Linux, macOS, BSD) returns '/tmp' which is the
    standard temp directory and is included in sandbox profiles.
    On Windows returns the OS-provided temp directory (e.g.
    %LOCALAPPDATA%\\Temp) since there is no sandbox enforcement.

    This ensures tests use a path that is both writable AND allowed
    by the sandbox profile on each platform.
    """
    if os.name == "nt":
        import tempfile

        return tempfile.gettempdir()
    return "/tmp"


class SandboxMode(Enum):
    """Sandbox restriction modes."""

    PERMISSIVE_OPEN = "permissive-open"
    PERMISSIVE_CLOSED = "permissive-closed"
    RESTRICTIVE_OPEN = "restrictive-open"
    RESTRICTIVE_CLOSED = "restrictive-closed"
    OFF = "off"


@dataclass
class SandboxCapabilities:
    """Describes what a sandbox mode allows."""

    file_write: str  # "project" or "anywhere"
    file_read: str  # "project" or "anywhere"
    network: bool  # True if network access allowed


@dataclass
class SandboxPaths:
    """Parsed paths from sandbox profile file."""

    write_paths: list[str]  # Absolute paths allowed for writes (excludes project dir)
    read_paths: list[str]  # Absolute paths allowed for reads (excludes project dir)
    project_write: bool  # Whether PROJECT_DIR param is allowed for writes
    project_read: bool  # Whether PROJECT_DIR param is allowed for reads
    allow_any_write: (
        bool  # Whether writes are allowed anywhere (no subpath restrictions)
    )
    allow_any_read: bool  # Whether reads are allowed anywhere (no subpath restrictions)


SANDBOX_CAPABILITIES = {
    SandboxMode.PERMISSIVE_OPEN: SandboxCapabilities(
        file_write="project",
        file_read="anywhere",
        network=True,
    ),
    SandboxMode.PERMISSIVE_CLOSED: SandboxCapabilities(
        file_write="project",
        file_read="anywhere",
        network=False,
    ),
    SandboxMode.RESTRICTIVE_OPEN: SandboxCapabilities(
        file_write="project",
        file_read="project",
        network=True,
    ),
    SandboxMode.RESTRICTIVE_CLOSED: SandboxCapabilities(
        file_write="project",
        file_read="project",
        network=False,
    ),
    SandboxMode.OFF: SandboxCapabilities(
        file_write="anywhere",
        file_read="anywhere",
        network=True,
    ),
}

# Cache for parsed sandbox paths, keyed by SandboxMode
_sandbox_paths_cache: dict[SandboxMode, SandboxPaths] = {}


def get_sandbox_profiles_dir() -> Path:
    """Get the directory containing sandbox profile files."""
    return Path(__file__).parent / "sandbox_profiles"


def get_sandbox_profile_path(mode: SandboxMode) -> Path:
    """Get the path to a sandbox profile file.

    Args:
        mode: The sandbox mode

    Returns:
        Path to the .sb profile file
    """
    return get_sandbox_profiles_dir() / f"{mode.value}.sb"


def load_sandbox_profile(mode: SandboxMode) -> str:
    """Load a sandbox profile file.

    Args:
        mode: The sandbox mode

    Returns:
        The profile content as a string

    Raises:
        FileNotFoundError: If the profile file doesn't exist
    """
    profile_path = get_sandbox_profile_path(mode)
    if not profile_path.exists():
        raise FileNotFoundError(f"Sandbox profile not found: {profile_path}")
    return profile_path.read_text()


def parse_sandbox_paths(mode: SandboxMode) -> SandboxPaths:
    """Parse allowed paths from sandbox profile file.

    Extracts file-read* and file-write* paths from the .sb profile.
    Results are cached per mode to avoid re-parsing.

    Args:
        mode: The sandbox mode

    Returns:
        SandboxPaths with parsed read/write paths and project flags
    """
    # Check cache first
    if mode in _sandbox_paths_cache:
        return _sandbox_paths_cache[mode]

    # For 'off' mode, allow everything
    if mode == SandboxMode.OFF:
        return SandboxPaths(
            write_paths=[],
            read_paths=[],
            project_write=True,
            project_read=True,
            allow_any_write=True,
            allow_any_read=True,
        )

    # Load and parse the profile
    content = load_sandbox_profile(mode)
    write_paths = []
    read_paths = []
    allow_any_write = False
    allow_any_read = False

    def finalize_block(allow_type: str, paths: list) -> None:
        """Add accumulated paths to the appropriate list.

        If paths is empty for this block, it means the allow directive
        had no subpath restrictions, so we set allow_any_* instead.
        """
        nonlocal allow_any_write, allow_any_read
        if allow_type == "write":
            if not paths:
                # (allow file-write*) with no subpaths = allow any write
                allow_any_write = True
            else:
                write_paths.extend(paths)
        elif allow_type == "read":
            if not paths:
                # (allow file-read*) with no subpaths = allow any read
                allow_any_read = True
            else:
                read_paths.extend(paths)

    current_allow_type = None
    current_block_paths = []

    for line in content.split("\n"):
        stripped = line.strip()

        # Skip comments and empty lines (but finalize any pending block first)
        if not stripped or stripped.startswith(";"):
            if current_allow_type:
                finalize_block(current_allow_type, current_block_paths)
                current_allow_type = None
                current_block_paths = []
            continue

        # Start of a new allow file-write* block
        if stripped.startswith("(allow file-write"):
            # Finalize any previous block
            if current_allow_type:
                finalize_block(current_allow_type, current_block_paths)
            current_allow_type = "write"
            current_block_paths = []
            _extract_subpaths_from_line(stripped, current_block_paths)
            continue

        # Start of a new allow file-read* block
        if stripped.startswith("(allow file-read"):
            # Finalize any previous block
            if current_allow_type:
                finalize_block(current_allow_type, current_block_paths)
            current_allow_type = "read"
            current_block_paths = []
            _extract_subpaths_from_line(stripped, current_block_paths)
            continue

        # If we're in an allow block, look for subpaths or literals
        if current_allow_type:
            if stripped.startswith("(subpath") or stripped.startswith("(literal"):
                _extract_subpaths_from_line(stripped, current_block_paths)
            else:
                # Any other line ends the current block
                finalize_block(current_allow_type, current_block_paths)
                current_allow_type = None
                current_block_paths = []

    # Finalize any remaining block
    if current_allow_type:
        finalize_block(current_allow_type, current_block_paths)

    # Check for PROJECT_DIR in the paths
    project_write = any('(param "PROJECT_DIR")' in p for p in write_paths)
    project_read = any('(param "PROJECT_DIR")' in p for p in read_paths)

    # Resolve param references to actual paths and keep them
    # (previously we dropped param refs, but now we have AGENT_DIR,
    # USER_CACHE, USER_LOCAL that need to be resolved for path validation)
    from agent13.config_paths import get_config_dir as _get_config_dir

    _param_resolvers = {
        "PROJECT_DIR": str(Path.cwd().resolve()),
        "AGENT_DIR": str(_get_config_dir().resolve()),
        "USER_CACHE": str(Path.home() / ".cache"),
        "USER_LIB_CACHE": str(Path.home() / "Library" / "Caches"),
        "USER_LOCAL": str(Path.home() / ".local" / "share"),
        "USER_LOCAL_BIN": str(Path.home() / ".local" / "bin"),
    }

    def _resolve_param_path(p: str) -> str:
        """Resolve a (param "NAME") reference to an actual path."""
        import re

        m = re.match(r'\(param "([^"]+)"\)', p)
        if m and m.group(1) in _param_resolvers:
            return _param_resolvers[m.group(1)]
        return _expand_path(p)

    write_paths = [_resolve_param_path(p) for p in write_paths]
    read_paths = [_resolve_param_path(p) for p in read_paths]

    # On non-macOS platforms the .sb profile paths (e.g. /tmp) don't exist.
    # Add the platform's actual temp directory so validate_path_for_write
    # allows writes there. On macOS this is redundant (/tmp is already in
    # the profile) but harmless.
    if not is_macos():
        temp_dir = get_temp_dir()
        if temp_dir not in write_paths:
            write_paths.append(temp_dir)
        if temp_dir not in read_paths:
            read_paths.append(temp_dir)

    result = SandboxPaths(
        write_paths=write_paths,
        read_paths=read_paths,
        project_write=project_write,
        project_read=project_read,
        allow_any_write=allow_any_write,
        allow_any_read=allow_any_read,
    )

    # Cache the result
    _sandbox_paths_cache[mode] = result
    return result


def clear_sandbox_paths_cache() -> None:
    """Clear the cached sandbox paths.

    Call this when the sandbox mode changes to force re-parsing.
    """
    global _sandbox_paths_cache
    _sandbox_paths_cache = {}


def _extract_subpaths_from_line(line: str, paths: list) -> None:
    """Extract subpath and literal values from a line.

    Handles formats like:
        (subpath "/path/to/dir")
        (subpath (param "PROJECT_DIR"))
        (literal "/dev/null")
    """
    import re

    # Match (subpath "...") or (subpath (param "..."))
    subpath_pattern = r'\(subpath\s+((?:\([^)]+\)|"[^"]+"))\)'
    for match in re.finditer(subpath_pattern, line):
        paths.append(match.group(1))

    # Also match (literal "...") - these are specific file paths
    literal_pattern = r'\(literal\s+("[^"]+")\)'
    for match in re.finditer(literal_pattern, line):
        paths.append(match.group(1))


def _finalize_allow_block(
    allow_type: str, paths: list, write_paths: list, read_paths: list
) -> None:
    """Finalize an allow block, adding paths to the appropriate list."""
    if allow_type == "write":
        write_paths.extend(paths)
    elif allow_type == "read":
        read_paths.extend(paths)


def _expand_path(path: str) -> str:
    """Expand a path string, handling ~ and quotes."""
    # Remove surrounding quotes
    path = path.strip('"')

    # Expand ~ to home directory
    if path.startswith("~"):
        path = os.path.expanduser(path)

    return path


# ── Windows PowerShell routing ──────────────────────────────────────────────
# On Windows we route every command through PowerShell instead of cmd.exe.
# The command is passed as a single argv element (-Command <cmd>), so
# CreateProcess never re-interprets quotes/backslashes — zero quoting layers.
# We prefer pwsh (7+, better syntax) and fall back to powershell.exe (5.1).

_PWSH_CACHE: Optional[str] = None


def find_powershell() -> Optional[str]:
    """Find a PowerShell executable on Windows.

    Returns the path to pwsh (PowerShell 7+) if available, else
    powershell.exe (5.1, always present on Windows), else None.
    Result is cached for the session.
    """
    global _PWSH_CACHE
    if _PWSH_CACHE is not None:
        return _PWSH_CACHE
    if sys.platform != "win32":
        return None
    for name in ("pwsh", "pwsh.exe"):
        path = shutil.which(name)
        if path:
            _PWSH_CACHE = path
            return path
    # powershell.exe lives in System32 on every Windows install
    path = shutil.which("powershell") or shutil.which("powershell.exe")
    if path:
        _PWSH_CACHE = path
        return path
    system32 = os.environ.get("SystemRoot", r"C:\Windows") + r"\System32\WindowsPowerShell\v1.0\powershell.exe"
    if os.path.exists(system32):
        _PWSH_CACHE = system32
        return system32
    return None


def is_powershell_7(pwsh_path: Optional[str] = None) -> bool:
    """Return True if the resolved PowerShell is edition 7+ (pwsh).

    Checks the executable stem, not a substring: "powershell" contains
    "pwsh" as a substring (PowerSHell) but is edition 5.1.
    """
    path = pwsh_path or find_powershell()
    if not path:
        return False
    return Path(path).stem.lower() == "pwsh"


def build_powershell_command(command: str, pwsh_path: Optional[str] = None) -> list[str]:
    """Build a direct-spawn PowerShell argv for a command string.

    The command is a single argv element: the model's text reaches PowerShell
    verbatim with no intermediate shell to mangle $_, $?, backticks, etc.
    -NoProfile skips user profiles (deterministic, faster, no side effects).
    -NonInteractive prevents prompts from hanging the tool.
    """
    path = pwsh_path or find_powershell()
    if not path:
        # No PowerShell found — fall back to cmd.exe (legacy behaviour)
        return ["cmd.exe", "/c", command]
    return [path, "-NoProfile", "-NonInteractive", "-Command", command]


def is_macos() -> bool:
    """Check if we're running on macOS."""
    return platform.system() == "Darwin"


def get_default_sandbox_mode() -> SandboxMode:
    """Get the default sandbox mode from config.

    Returns:
        The default sandbox mode (defaults to PERMISSIVE_OPEN if not configured)
    """
    config_path = get_config_file()
    if not config_path.exists():
        return SandboxMode.PERMISSIVE_OPEN

    try:
        with open(config_path, "rb") as f:
            data = tomllib.load(f)

        sandbox_config = data.get("sandbox", {})
        default_mode = sandbox_config.get("default", "permissive-open")

        # Parse the mode string
        return parse_sandbox_mode(default_mode)
    except Exception:
        # On any error, use default
        return SandboxMode.PERMISSIVE_OPEN


def parse_sandbox_mode(mode_str: str) -> SandboxMode:
    """Parse a sandbox mode string.

    Args:
        mode_str: The mode string (e.g., "permissive-open", "off")

    Returns:
        The corresponding SandboxMode

    Raises:
        ValueError: If the mode string is invalid
    """
    mode_str = mode_str.lower().strip()
    mode_map = {
        "permissive-open": SandboxMode.PERMISSIVE_OPEN,
        "permissive-closed": SandboxMode.PERMISSIVE_CLOSED,
        "restrictive-open": SandboxMode.RESTRICTIVE_OPEN,
        "restrictive-closed": SandboxMode.RESTRICTIVE_CLOSED,
        "off": SandboxMode.OFF,
        "disabled": SandboxMode.OFF,  # alias
    }
    if mode_str not in mode_map:
        valid_modes = ", ".join(m.value for m in SandboxMode)
        raise ValueError(
            f"Invalid sandbox mode: {mode_str}. Valid modes: {valid_modes}"
        )
    return mode_map[mode_str]


def get_effective_sandbox_mode(
    session_override: Optional[SandboxMode] = None,
) -> SandboxMode:
    """Get the effective sandbox mode.

    Priority: session_override > config default > hardcoded default

    Args:
        session_override: Optional session-level override

    Returns:
        The effective sandbox mode
    """
    if session_override is not None:
        return session_override
    return get_default_sandbox_mode()


# ---------------------------------------------------------------------------
# Sandbox pinning (per-project persistent sandbox mode)
# ---------------------------------------------------------------------------
# Pins live in the project's own pins file (<project>/.agent13/pins.toml,
# [sandbox] section) managed by agent13.pins - see that module for the file
# format. The typed helpers below keep the SandboxMode enum out of the
# generic pin store.


def get_pinned_sandbox_mode(
    project_dir: Optional[Path] = None,
) -> Optional[SandboxMode]:
    """Get the pinned sandbox mode for a project directory.

    Args:
        project_dir: The project directory. Defaults to cwd.

    Returns:
        The pinned SandboxMode, or None if no pin exists.
    """
    from agent13.pins import SECTION_SANDBOX, get_pinned

    raw = get_pinned(SECTION_SANDBOX, project_dir)
    if raw is None:
        return None
    try:
        return parse_sandbox_mode(raw)
    except ValueError:
        return None


def pin_sandbox_mode(mode: SandboxMode, project_dir: Optional[Path] = None) -> None:
    """Pin a sandbox mode for a project directory.

    Args:
        mode: The sandbox mode to pin.
        project_dir: The project directory. Defaults to cwd.
    """
    from agent13.pins import SECTION_SANDBOX, set_pinned

    set_pinned(SECTION_SANDBOX, mode.value, project_dir)


def unpin_sandbox_mode(project_dir: Optional[Path] = None) -> bool:
    """Remove the sandbox pin for a project directory.

    Args:
        project_dir: The project directory. Defaults to cwd.

    Returns:
        True if a pin was removed, False if no pin existed.
    """
    from agent13.pins import SECTION_SANDBOX, remove_pin

    return remove_pin(SECTION_SANDBOX, project_dir)


def build_sandbox_command(
    command: str, mode: SandboxMode, project_dir: Optional[Path] = None
) -> list[str]:
    """Build a sandboxed command.

    Args:
        command: The command to run
        mode: The sandbox mode
        project_dir: The project directory (defaults to cwd)

    Returns:
        The command as a list of arguments (suitable for subprocess)

    Note:
        On non-macOS systems or with mode=OFF, returns the command unchanged
        (wrapped in shell for subprocess compatibility).
    """
    if not is_macos() or mode == SandboxMode.OFF:
        # No sandboxing on non-macOS or when disabled
        if sys.platform == "win32":
            # Direct-spawn PowerShell (single argv, no quoting layers)
            return build_powershell_command(command)
        return ["/bin/sh", "-c", command]

    if project_dir is None:
        project_dir = Path.cwd()

    profile_path = get_sandbox_profile_path(mode)

    # Build -D parameters for profile variable substitution
    # These replace hardcoded home-directory paths so profiles work
    # for any user, not just the developer.
    from agent13.config_paths import get_config_dir

    d_params = [
        f"PROJECT_DIR={project_dir.resolve()}",
        f"AGENT_DIR={get_config_dir().resolve()}",
        f"USER_CACHE={Path.home() / '.cache'}",
        f"USER_LIB_CACHE={Path.home() / 'Library' / 'Caches'}",
        f"USER_LOCAL={Path.home() / '.local' / 'share'}",
        f"USER_LOCAL_BIN={Path.home() / '.local' / 'bin'}",
        f"USER_HOME_SSH={Path.home() / '.ssh'}",
    ]

    # Build sandbox-exec command
    # sandbox-exec -f profile.sb -D K=V ... -- command
    cmd = ["sandbox-exec", "-f", str(profile_path)]
    for p in d_params:
        cmd.extend(["-D", p])
    cmd.extend(["--", "/bin/sh", "-c", command])
    return cmd


def run_sandboxed(
    command: str,
    mode: SandboxMode,
    timeout: float = 120.0,
    max_output: int = 100000,
    project_dir: Optional[Path] = None,
) -> dict:
    """Run a command in a sandbox.

    Args:
        command: The command to run
        mode: The sandbox mode
        timeout: Timeout in seconds (default 120)
        max_output: Output budget in bytes (default 100KB); a stream over
            the budget spills COMPLETELY to a temp file and the result
            carries its head + tail inline
        project_dir: The project directory (defaults to cwd)

    Returns:
        Dict with:
        - success: bool
        - exit_code: int
        - stdout: str
        - stderr: str
        - stdout_bytes/stderr_bytes: int (real totals)
        - truncated: bool (if output was spilled to a file)
        - timed_out: bool (if command timed out)
        - sandbox_mode: str (the mode used)
    """
    sandbox_cmd = build_sandbox_command(command, mode, project_dir)

    try:
        # Capture bytes, not text: text=True decodes with the *locale* code
        # page (cp1252 on Windows), which is not what native programs emit and
        # which raises UnicodeDecodeError on any byte it cannot map - losing
        # the whole command's output. _decode_output uses the OEM code page
        # with errors="replace", matching run_sandboxed_async.
        result = subprocess.run(
            sandbox_cmd,
            # stdin=DEVNULL: the tool is non-interactive. An inherited stdin
            # lets the child read the caller's terminal (swallowing keystrokes)
            # and, on the async path, lets it take the tty away entirely - see
            # the note in run_sandboxed_async.
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            cwd=str(project_dir) if project_dir else None,
        )

        # Capture through the SAME sink as the async path: the complete
        # stream goes to a spill file once it outgrows the budget, so the
        # "full output saved" marker is always true. subprocess.run cannot
        # stream, so this path bounds what is RETURNED, not what is held
        # (it has no production callers).
        out_cap = StreamCapture("command", max_output, "stdout")
        err_cap = StreamCapture("command", max_output, "stderr")
        out_cap.feed(result.stdout or b"")
        err_cap.feed(result.stderr or b"")
        stdout, stderr = out_cap.finish(), err_cap.finish()

        return {
            "success": result.returncode == 0,
            "exit_code": result.returncode,
            "stdout": stdout.text,
            "stderr": stderr.text,
            "stdout_bytes": stdout.total_bytes,
            "stderr_bytes": stderr.total_bytes,
            "truncated": stdout.spilled or stderr.spilled,
            "timed_out": False,
            "status": "completed",
            "output_encoding": "utf-8",
            "sandbox_mode": mode.value,
        }

    except subprocess.TimeoutExpired as e:
        # TimeoutExpired carries the output captured before the kill; route
        # it through the same capture so a large partial output spills to a
        # complete file instead of being sliced (it may be bytes even in
        # text mode).
        def _to_cap(data, stream: str) -> Captured:
            raw = b"" if data is None else (data if isinstance(data, bytes) else str(data).encode("utf-8", "replace"))
            cap = StreamCapture("command", max_output, stream)
            cap.feed(raw)
            return cap.finish()

        return _timeout_result(
            timeout, _to_cap(e.stdout, "stdout"), _to_cap(e.stderr, "stderr"), mode
        )
    except FileNotFoundError as e:
        return {
            "success": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Command not found: {e}",
            "truncated": False,
            "timed_out": False,
            "status": "error",
            "output_encoding": "utf-8",
            "sandbox_mode": mode.value,
        }
    except Exception as e:
        return {
            "success": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Error running command: {e}",
            "truncated": False,
            "timed_out": False,
            "status": "error",
            "output_encoding": "utf-8",
            "sandbox_mode": mode.value,
        }


def format_sandbox_mode_info(mode: SandboxMode) -> str:
    """Format a sandbox mode for display.

    Args:
        mode: The sandbox mode

    Returns:
        A human-readable description
    """
    caps = SANDBOX_CAPABILITIES[mode]

    lines = [
        f"Mode: {mode.value}",
        f"  File write: {caps.file_write}",
        f"  File read: {caps.file_read}",
        f"  Network: {'allowed' if caps.network else 'blocked'}",
    ]
    return "\n".join(lines)


def format_all_sandbox_modes() -> str:
    """Format all sandbox modes for display.

    Returns:
        A human-readable list of all modes
    """
    lines = ["Available sandbox modes:"]
    for mode in SandboxMode:
        caps = SANDBOX_CAPABILITIES[mode]
        network_str = "network" if caps.network else "no network"
        read_str = "read anywhere" if caps.file_read == "anywhere" else "read project"
        write_str = (
            "write anywhere" if caps.file_write == "anywhere" else "write project"
        )
        lines.append(f"  {mode.value}: {write_str}, {read_str}, {network_str}")
    return "\n".join(lines)


def validate_sandbox_profiles() -> list[str]:
    """Validate all sandbox profile files exist and are readable.

    Returns:
        List of error messages (empty if all valid)
    """
    errors = []
    for mode in SandboxMode:
        if mode == SandboxMode.OFF:
            continue  # No profile file for 'off' mode
        try:
            profile_path = get_sandbox_profile_path(mode)
            if not profile_path.exists():
                errors.append(f"Missing sandbox profile: {profile_path}")
            else:
                # Try to read the file
                profile_path.read_text()
        except Exception as e:
            errors.append(f"Error reading sandbox profile for {mode.value}: {e}")
    return errors


async def run_sandboxed_async(
    command: str,
    mode: SandboxMode,
    timeout: float = 120.0,
    max_output: int = 100000,
    project_dir: Optional[Path] = None,
) -> dict:
    """Run a command in a sandbox asynchronously.

    This is the async version of run_sandboxed that uses asyncio subprocess
    to avoid blocking the event loop.

    Args:
        command: The command to run
        mode: The sandbox mode
        timeout: Timeout in seconds (default 120)
        max_output: Output budget in bytes (default 100KB); a stream over
            the budget spills COMPLETELY to a temp file and the result
            carries its head + tail inline
        project_dir: The project directory (defaults to cwd)

    Returns:
        Dict with:
        - success: bool
        - exit_code: int
        - stdout: str
        - stderr: str
        - stdout_bytes/stderr_bytes: int (real totals)
        - truncated: bool (if output was spilled to a file)
        - timed_out: bool (if command timed out)
        - sandbox_mode: str (the mode used)
    """
    # Windows: direct-spawn PowerShell with the command as a single argv
    # element (no intermediate shell to mangle quotes/backslashes/$_).
    # CREATE_NEW_PROCESS_GROUP instead of start_new_session.
    # Unix uses create_subprocess_exec() with start_new_session for process groups
    if sys.platform == "win32":
        # CREATE_NO_WINDOW (0x08000000): Prevents console window from appearing
        # CREATE_NEW_PROCESS_GROUP (0x200): Allows process tree termination
        process = await asyncio.create_subprocess_exec(
            *build_powershell_command(command),
            # stdin=DEVNULL: inheriting the REPL's stdin pipe made Windows
            # children stall in C-level startup inside the REPL process tree
            # (120 s tool timeout; 0.35 s standalone). The tool is
            # non-interactive - interactive commands get an immediate EOF
            # (fast, actionable failure) instead of a silent hang.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=0x08000200,  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
            cwd=str(project_dir) if project_dir else None,
        )
    else:
        # Unix: use build_sandbox_command for sandbox-exec wrapper
        sandbox_cmd = build_sandbox_command(command, mode, project_dir)
        # Use start_new_session to create a new process group for clean termination
        process = await asyncio.create_subprocess_exec(
            *sandbox_cmd,
            # stdin=DEVNULL: the tool is non-interactive. This is not just
            # hygiene - an inherited tty stdin is a whole-app wedge. The child
            # is a session leader (start_new_session), so the shell it runs
            # (/bin/sh -c) adopts the inherited tty as its controlling
            # terminal; when it exits, macOS revokes the tty and the PARENT's
            # fds 0/1/2 are closed. Textual writes the UI to fd 2, so its
            # writer thread dies on the next write, its bounded queue fills,
            # and the event loop blocks forever in queue.put: frozen status
            # bar, ~100% CPU, no child process. Interactive commands now get
            # an immediate EOF instead (fast, actionable failure), matching
            # the Windows path above.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            cwd=str(project_dir) if project_dir else None,
        )

    # Pump both streams into a StreamCapture so partial output survives a
    # timeout kill AND the complete stream lands in a spill file once it
    # outgrows the budget - memory stays bounded, and the on-disk file is
    # the whole output (cancelling communicate() would discard data already
    # read).
    cap_out = StreamCapture("command", max_output, "stdout")
    cap_err = StreamCapture("command", max_output, "stderr")

    async def _pump(stream, cap: StreamCapture) -> None:
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                break
            cap.feed(chunk)

    pump_out = asyncio.create_task(_pump(process.stdout, cap_out))
    pump_err = asyncio.create_task(_pump(process.stderr, cap_err))

    try:
        timed_out = False
        try:
            await asyncio.wait_for(process.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            timed_out = True
            # Kill the process tree
            await _kill_process_tree(process)

        # Let the pumps drain to EOF (instant in the normal case; bounded
        # in case a stray grandchild still holds a pipe open)
        try:
            await asyncio.wait_for(asyncio.gather(pump_out, pump_err), timeout=5)
        except asyncio.TimeoutError:
            await _kill_process_tree(process)

        stdout, stderr = cap_out.finish(), cap_err.finish()

        if timed_out:
            return _timeout_result(timeout, stdout, stderr, mode)

        return {
            "success": process.returncode == 0,
            "exit_code": process.returncode,
            "stdout": stdout.text,
            "stderr": stderr.text,
            "stdout_bytes": stdout.total_bytes,
            "stderr_bytes": stderr.total_bytes,
            "truncated": stdout.spilled or stderr.spilled,
            "timed_out": False,
            "status": "completed",
            "output_encoding": "utf-8",
            "sandbox_mode": mode.value,
        }

    except asyncio.CancelledError:
        # The command task was cancelled (TUI exit, ESC) - kill the process
        # tree so the child cannot outlive the tool call, then re-raise.
        await _kill_process_tree(process)
        raise
    except FileNotFoundError as e:
        return {
            "success": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Command not found: {e}",
            "truncated": False,
            "timed_out": False,
            "status": "error",
            "output_encoding": "utf-8",
            "sandbox_mode": mode.value,
        }
    except Exception as e:
        # Best-effort: don't leave the child running on an unexpected error.
        await _kill_process_tree(process)
        return {
            "success": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Error running command: {e}",
            "truncated": False,
            "timed_out": False,
            "status": "error",
            "output_encoding": "utf-8",
            "sandbox_mode": mode.value,
        }
    finally:
        # Cancel in-flight pumps and close the streams + subprocess transport
        # on every path. asyncio only counts pipe transports as closed when
        # close() is called; left open, their __del__ at interpreter shutdown
        # warns "unclosed transport" and __repr__ raises
        # ValueError("I/O operation on closed pipe") on Windows.
        pump_out.cancel()
        pump_err.cancel()
        # StreamReader has no close(); close the underlying pipe transport.
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                pipe_transport = getattr(stream, "_transport", None)
                if pipe_transport is not None:
                    pipe_transport.close()
        transport = getattr(process, "_transport", None)
        if transport is not None:
            transport.close()


def _timeout_result(
    timeout: float,
    stdout: Captured,
    stderr: Captured,
    mode: SandboxMode,
) -> dict:
    """Build the result dict for a timed-out command, keeping partial output.

    Output captured before the kill is preserved exactly as the normal path
    captures it (head + marker + tail, complete stream on disk when it
    outgrew the budget) so the caller can see how far the command got.
    """
    message = (
        f"Command timed out after {timeout} seconds. If it legitimately "
        f"needs longer, re-run with a larger timeout (timeout is in "
        f"SECONDS: default 120, max {MAX_COMMAND_TIMEOUT:g})."
    )
    stderr_text = (stderr.text + "\n" if stderr.text else "") + message

    return {
        "success": False,
        "exit_code": -1,
        "stdout": stdout.text,
        "stderr": stderr_text,
        "stdout_bytes": stdout.total_bytes,
        "stderr_bytes": stderr.total_bytes,
        "truncated": stdout.spilled or stderr.spilled,
        "timed_out": True,
        "status": "timeout",
        "output_encoding": "utf-8",
        "sandbox_mode": mode.value,
    }


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill a process and all its children."""
    if proc.returncode is not None:
        return

    try:
        if sys.platform == "win32":
            # Windows: use taskkill for process tree
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            # Unix: kill the child's process group. Guard against the child
            # having been spawned in OUR OWN group (no start_new_session) -
            # a group-kill there would SIGKILL the agent itself. Fall back
            # to killing just the child in that case.
            try:
                child_pgid = os.getpgid(proc.pid)
            except (ProcessLookupError, OSError):
                child_pgid = None
            if child_pgid is not None and child_pgid != os.getpgrp():
                os.killpg(child_pgid, signal.SIGKILL)
            else:
                proc.kill()
        await proc.wait()
    except (ProcessLookupError, PermissionError, OSError, RuntimeError):
        # RuntimeError: event loop already closed (interpreter shutdown)
        pass  # Process already dead
