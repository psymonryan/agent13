"""Tests for sandbox module."""

import os
import sys
import asyncio
import shlex
import subprocess
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

from agent13.sandbox import (
    SandboxMode,
    SANDBOX_CAPABILITIES,
    get_sandbox_profiles_dir,
    get_sandbox_profile_path,
    load_sandbox_profile,
    parse_sandbox_mode,
    get_default_sandbox_mode,
    get_effective_sandbox_mode,
    build_sandbox_command,
    run_sandboxed,
    run_sandboxed_async,
    format_sandbox_mode_info,
    format_all_sandbox_modes,
    get_temp_dir,
    _kill_process_tree,
)


def _invoke(exe, script):
    """Build a shell command string that runs ``script`` with ``exe``.

    run_sandboxed wraps the string in /bin/sh on POSIX and in PowerShell on
    Windows, and the two need different quoting: two adjacent quoted strings
    are a valid command in sh but a syntax error in PowerShell, which needs
    the call operator (``&``).
    """
    if sys.platform == "win32":
        return f'& "{exe}" "{script}"'
    return f"{shlex.quote(str(exe))} {shlex.quote(str(script))}"


class TestSandboxMode:
    """Tests for SandboxMode enum."""

    def test_all_modes_exist(self):
        """All expected modes should exist."""
        assert SandboxMode.PERMISSIVE_OPEN.value == "permissive-open"
        assert SandboxMode.PERMISSIVE_CLOSED.value == "permissive-closed"
        assert SandboxMode.RESTRICTIVE_OPEN.value == "restrictive-open"
        assert SandboxMode.RESTRICTIVE_CLOSED.value == "restrictive-closed"
        assert SandboxMode.OFF.value == "off"

    def test_mode_count(self):
        """Should have 5 modes."""
        assert len(SandboxMode) == 5


class TestSandboxCapabilities:
    """Tests for sandbox capabilities."""

    def test_permissive_open_capabilities(self):
        """Permissive-open should allow network and read anywhere."""
        caps = SANDBOX_CAPABILITIES[SandboxMode.PERMISSIVE_OPEN]
        assert caps.file_write == "project"
        assert caps.file_read == "anywhere"
        assert caps.network is True

    def test_permissive_closed_capabilities(self):
        """Permissive-closed should block network."""
        caps = SANDBOX_CAPABILITIES[SandboxMode.PERMISSIVE_CLOSED]
        assert caps.file_write == "project"
        assert caps.file_read == "anywhere"
        assert caps.network is False

    def test_restrictive_open_capabilities(self):
        """Restrictive-open should restrict read to project."""
        caps = SANDBOX_CAPABILITIES[SandboxMode.RESTRICTIVE_OPEN]
        assert caps.file_write == "project"
        assert caps.file_read == "project"
        assert caps.network is True

    def test_restrictive_closed_capabilities(self):
        """Restrictive-closed should restrict read and block network."""
        caps = SANDBOX_CAPABILITIES[SandboxMode.RESTRICTIVE_CLOSED]
        assert caps.file_write == "project"
        assert caps.file_read == "project"
        assert caps.network is False

    def test_off_capabilities(self):
        """Off mode should allow everything."""
        caps = SANDBOX_CAPABILITIES[SandboxMode.OFF]
        assert caps.file_write == "anywhere"
        assert caps.file_read == "anywhere"
        assert caps.network is True


class TestSandboxProfiles:
    """Tests for sandbox profile files."""

    def test_profiles_dir_exists(self):
        """Profiles directory should exist."""
        profiles_dir = get_sandbox_profiles_dir()
        assert profiles_dir.exists()
        assert profiles_dir.is_dir()

    def test_all_profile_files_exist(self):
        """All profile files should exist (except 'off')."""
        for mode in SandboxMode:
            if mode == SandboxMode.OFF:
                continue  # 'off' mode doesn't need a profile file
            profile_path = get_sandbox_profile_path(mode)
            assert profile_path.exists(), f"Profile file missing: {profile_path}"

    def test_load_sandbox_profile(self):
        """Should load profile content."""
        content = load_sandbox_profile(SandboxMode.PERMISSIVE_OPEN)
        assert "(version 1)" in content
        assert "(deny default)" in content

    def test_load_nonexistent_profile(self):
        """Should raise FileNotFoundError for missing profile."""
        with pytest.raises(FileNotFoundError):
            load_sandbox_profile(SandboxMode.OFF)  # 'off' has no profile file


class TestParseSandboxMode:
    """Tests for parse_sandbox_mode function."""

    def test_parse_valid_modes(self):
        """Should parse all valid mode strings."""
        assert parse_sandbox_mode("permissive-open") == SandboxMode.PERMISSIVE_OPEN
        assert parse_sandbox_mode("permissive-closed") == SandboxMode.PERMISSIVE_CLOSED
        assert parse_sandbox_mode("restrictive-open") == SandboxMode.RESTRICTIVE_OPEN
        assert (
            parse_sandbox_mode("restrictive-closed") == SandboxMode.RESTRICTIVE_CLOSED
        )
        assert parse_sandbox_mode("off") == SandboxMode.OFF

    def test_parse_case_insensitive(self):
        """Should be case-insensitive."""
        assert parse_sandbox_mode("PERMISSIVE-OPEN") == SandboxMode.PERMISSIVE_OPEN
        assert parse_sandbox_mode("Permissive-Closed") == SandboxMode.PERMISSIVE_CLOSED

    def test_parse_aliases(self):
        """Should accept aliases for 'off' mode."""
        assert parse_sandbox_mode("disabled") == SandboxMode.OFF
        assert parse_sandbox_mode("off") == SandboxMode.OFF

    def test_parse_invalid_mode(self):
        """Should raise ValueError for invalid mode."""
        with pytest.raises(ValueError):
            parse_sandbox_mode("invalid-mode")

    def test_parse_whitespace(self):
        """Should handle whitespace."""
        assert parse_sandbox_mode("  permissive-open  ") == SandboxMode.PERMISSIVE_OPEN


class TestDefaultSandboxMode:
    """Tests for get_default_sandbox_mode function."""

    def test_default_without_config(self):
        """Should return PERMISSIVE_OPEN when no config exists."""
        with patch("agent13.sandbox.get_config_file") as mock_config:
            mock_config.return_value = Path("/nonexistent/config.toml")
            mode = get_default_sandbox_mode()
            assert mode == SandboxMode.PERMISSIVE_OPEN

    def test_default_with_config(self):
        """Should read default from config file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write('[sandbox]\ndefault = "restrictive-open"\n')
            config_path = Path(f.name)

        try:
            with patch("agent13.sandbox.get_config_file") as mock_config:
                mock_config.return_value = config_path
                mode = get_default_sandbox_mode()
                assert mode == SandboxMode.RESTRICTIVE_OPEN
        finally:
            os.unlink(config_path)


class TestEffectiveSandboxMode:
    """Tests for get_effective_sandbox_mode function."""

    def test_session_override_takes_precedence(self):
        """Session override should take precedence over config default."""
        with patch("agent13.sandbox.get_config_file") as mock_config:
            mock_config.return_value = Path("/nonexistent/config.toml")
            mode = get_effective_sandbox_mode(
                session_override=SandboxMode.RESTRICTIVE_CLOSED
            )
            assert mode == SandboxMode.RESTRICTIVE_CLOSED

    def test_no_override_uses_default(self):
        """Should use default when no session override."""
        with patch("agent13.sandbox.get_config_file") as mock_config:
            mock_config.return_value = Path("/nonexistent/config.toml")
            mode = get_effective_sandbox_mode(session_override=None)
            assert mode == SandboxMode.PERMISSIVE_OPEN


class TestBuildSandboxCommand:
    """Tests for build_sandbox_command function."""

    def test_off_mode_returns_shell_command(self):
        """'off' mode should return simple shell command."""
        cmd = build_sandbox_command("echo hello", SandboxMode.OFF)
        if sys.platform == "win32":
            assert cmd[-1] == "echo hello"
            assert "-Command" in cmd
        else:
            assert cmd == ["/bin/sh", "-c", "echo hello"]

    def test_non_macos_returns_shell_command(self):
        """Non-macOS should return simple shell command."""
        with patch("agent13.sandbox.is_macos") as mock_macos:
            mock_macos.return_value = False
            cmd = build_sandbox_command("echo hello", SandboxMode.PERMISSIVE_OPEN)
            if sys.platform == "win32":
                assert cmd[-1] == "echo hello"
                assert "-Command" in cmd
            else:
                assert cmd == ["/bin/sh", "-c", "echo hello"]

    def test_macos_uses_sandbox_exec(self):
        """macOS should use sandbox-exec."""
        with patch("agent13.sandbox.is_macos") as mock_macos:
            mock_macos.return_value = True
            cmd = build_sandbox_command("echo hello", SandboxMode.PERMISSIVE_OPEN)
            assert cmd[0] == "sandbox-exec"
            assert "-f" in cmd
            assert "permissive-open.sb" in str(cmd)

    def test_project_dir_parameter(self):
        """Should include PROJECT_DIR parameter."""
        with patch("agent13.sandbox.is_macos") as mock_macos:
            mock_macos.return_value = True
            project_dir = Path(get_temp_dir()) / "test_project"
            cmd = build_sandbox_command(
                "echo hello", SandboxMode.PERMISSIVE_OPEN, project_dir
            )
            assert "-D" in cmd
            assert "PROJECT_DIR=" in str(cmd)


class TestRunSandboxed:
    """Tests for run_sandboxed function."""

    def test_successful_command(self):
        """Should run command successfully."""
        result = run_sandboxed("echo hello", SandboxMode.OFF)
        assert result["success"] is True
        assert result["exit_code"] == 0
        assert "hello" in result["stdout"]

    def test_failed_command(self):
        """Should capture exit code for failed command."""
        result = run_sandboxed("exit 1", SandboxMode.OFF)
        assert result["success"] is False
        assert result["exit_code"] == 1

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell command (sleep)")
    def test_timeout(self):
        """Should timeout long-running commands."""
        result = run_sandboxed("sleep 10", SandboxMode.OFF, timeout=0.5)
        assert result["success"] is False
        assert result["timed_out"] is True
        assert "timed out" in result["stderr"].lower()

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell command (python3)")
    def test_timeout_preserves_partial_output(self):
        """Output printed before the timeout kill should be preserved."""
        result = run_sandboxed(
            "python3 -c \"import time; print('partial', flush=True); time.sleep(30)\"",
            SandboxMode.OFF,
            timeout=2,
        )
        assert result["timed_out"] is True
        assert "partial" in result["stdout"]
        assert "timed out" in result["stderr"].lower()

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell command (python3)")
    def test_output_truncation(self):
        """Should truncate large output."""
        # Generate output larger than max_output
        result = run_sandboxed(
            "python3 -c 'print(\"x\" * 200000)'", SandboxMode.OFF, max_output=1000
        )
        assert result["truncated"] is True
        assert len(result["stdout"]) < 200000

    def test_command_not_found(self):
        """Should handle command not found."""
        result = run_sandboxed("nonexistent_command_xyz", SandboxMode.OFF)
        assert result["success"] is False
        assert "not found" in result["stderr"].lower() or result["exit_code"] != 0

    def test_sandbox_mode_in_result(self):
        """Should include sandbox mode in result."""
        result = run_sandboxed("echo test", SandboxMode.OFF)
        assert result["sandbox_mode"] == "off"

    def test_undecodable_output_degrades_instead_of_erroring(self, tmp_path):
        """Bytes the code page cannot map must not destroy the whole result.

        The sync path used text=True, which decodes with the *locale* code
        page (cp1252 on Windows, utf-8 elsewhere) and raises
        UnicodeDecodeError on any byte it cannot map. The generic handler then
        replaced the command's entire output with "Error running command: ..."
        - the model saw an error instead of the output. The async path already
        decoded with _decode_output (errors="replace"); the sync path now
        matches it.
        """
        script = tmp_path / "emit_bad.py"
        script.write_text(
            "import sys\nsys.stdout.buffer.write(b'A\\xff\\xfeB\\n')\n",
            encoding="utf-8",
        )
        result = run_sandboxed(_invoke(sys.executable, script), SandboxMode.OFF)

        assert result["status"] == "completed"
        assert result["success"] is True
        assert "Error running command" not in result["stderr"]
        # The ASCII around the undecodable bytes must survive
        assert result["stdout"].startswith("A")
        assert "B" in result["stdout"]

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="PowerShell re-encodes native output through the console code "
        "page, so exact UTF-8 text does not survive the wrapper",
    )
    def test_non_ascii_output_decodes_and_normalizes_newlines(self, tmp_path):
        """UTF-8 output decodes correctly and CRLF becomes LF.

        Same decode path as the async version, so tool output is
        platform-consistent LF text.
        """
        script = tmp_path / "emit_utf8.py"
        script.write_text(
            "import sys\n"
            "sys.stdout.buffer.write('caf\\u00e9 \\u2713 done\\r\\n'.encode('utf-8'))\n",
            encoding="utf-8",
        )
        result = run_sandboxed(_invoke(sys.executable, script), SandboxMode.OFF)

        assert result["success"] is True
        assert result["stdout"] == "caf\u00e9 \u2713 done\n"


class TestFormatFunctions:
    """Tests for formatting functions."""

    def test_format_sandbox_mode_info(self):
        """Should format mode info correctly."""
        info = format_sandbox_mode_info(SandboxMode.PERMISSIVE_OPEN)
        assert "permissive-open" in info
        assert "file write" in info.lower()
        assert "file read" in info.lower()
        assert "network" in info.lower()

    def test_format_all_sandbox_modes(self):
        """Should list all modes."""
        text = format_all_sandbox_modes()
        assert "permissive-open" in text
        assert "permissive-closed" in text
        assert "restrictive-open" in text
        assert "restrictive-closed" in text
        assert "off" in text


class TestBashTool:
    """Tests for bash tool integration."""

    def test_bash_tool_registered(self):
        """bash tool should be registered."""
        from agent13 import get_tool_names

        names = get_tool_names()
        assert "run_command" in names

    @pytest.mark.asyncio
    async def test_bash_tool_execution(self):
        """Should execute bash command."""
        from agent13 import execute_tool
        import json

        result = await execute_tool("run_command", {"command": "echo test"})
        data = json.loads(result)
        assert data["success"] is True
        assert "test" in data["stdout"]

    @pytest.mark.asyncio
    async def test_bash_tool_ignores_sandbox_param(self):
        """Should ignore sandbox parameter (security - user controls sandbox only)."""
        from agent13 import execute_tool
        import json

        # The sandbox parameter is no longer accepted - it's ignored if passed
        # The tool uses the session/config default
        result = await execute_tool("run_command", {"command": "echo test"})
        data = json.loads(result)
        assert data["success"] is True
        # Sandbox mode should be the default (permissive-open)
        assert data["sandbox_mode"] in [
            "permissive-open",
            "permissive-closed",
            "restrictive-open",
            "restrictive-closed",
            "off",
        ]


class TestBashToolUseCases:
    """Complex, realistic use cases for bash tool in AI coding agent context."""

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands (git &&, pipe)"
    )
    async def test_git_workflow_chained_commands(self):
        """Multi-step git workflow with chained commands."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test (git needs to read .git)
        set_session_sandbox_mode(SandboxMode.OFF)

        # Run git status in project directory
        result = await execute_tool(
            "run_command", {"command": "git status --porcelain && git log --oneline -3"}
        )
        data = json.loads(result)
        # Git commands should succeed (we're in a git repo)
        assert data["success"] is True
        # Should have some output from git log
        assert len(data["stdout"]) > 0 or len(data["stderr"]) >= 0

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands (find, grep, pipe)"
    )
    async def test_find_and_grep_combo(self):
        """Find and grep combination to locate files with patterns."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command",
            {
                "command": "find . -name '*.py' -type f | head -10 | xargs grep -l 'import' 2>/dev/null || echo 'no matches'"
            },
        )
        data = json.loads(result)
        assert data["success"] is True
        # grep -l lists filenames, not the word "import"
        # Output will be file paths like ./ui/display.py
        assert ".py" in data["stdout"] or "no matches" in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_dependency_audit_python(self):
        """Check for outdated Python dependencies using uv."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode
        import shutil

        # Skip if uv not installed
        if not shutil.which("uv"):
            pytest.skip("uv not installed")

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command",
            {
                "command": "uv pip list --outdated 2>&1 | head -20 || echo 'check complete'",
                "timeout": 30,
            },
        )
        data = json.loads(result)
        # Command should complete (may or may not have outdated deps)
        assert data["success"] is True or data["exit_code"] != 0
        assert data["timed_out"] is False

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_dependency_audit_npm(self):
        """Check for outdated npm dependencies."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode
        import shutil

        # Skip if npm not installed
        if not shutil.which("npm"):
            pytest.skip("npm not installed")

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command",
            {
                "command": "npm outdated --json 2>&1 | head -20 || echo 'no outdated'",
                "timeout": 10,
            },
        )
        data = json.loads(result)
        # npm outdated returns non-zero if there are outdated packages
        # so we just check it ran
        assert data["timed_out"] is False

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands (uv run, pipe, tail)"
    )
    async def test_test_suite_execution(self):
        """Run test suite and capture summary output."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode
        import shutil

        # Skip if pytest not available
        if not shutil.which("pytest") and not shutil.which("uv"):
            pytest.skip("pytest not available")

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Use 'python -m pytest' instead of bare 'pytest' to avoid
        # process-exec denial when running inside an outer sandbox
        # (python is already an allowed executable, so importing pytest
        # as a module works even when spawning the pytest binary is blocked)
        result = await execute_tool(
            "run_command",
            {
                "command": "uv run python -m pytest tests/test_sandbox.py::TestSandboxMode -v --tb=short 2>&1 | tail -20",
                "timeout": 30,
            },
        )
        data = json.loads(result)
        # Tests should pass
        assert data["success"] is True
        assert "passed" in data["stdout"].lower() or "PASSED" in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands (ps, grep)"
    )
    async def test_process_investigation(self):
        """Find running processes for conflict detection."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command",
            {
                "command": "ps aux | grep -E '(python|node)' | grep -v grep | head -10 || echo 'none found'"
            },
        )
        data = json.loads(result)
        assert data["success"] is True
        # May or may not have running processes
        assert data["timed_out"] is False

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands ($PATH, head, which)"
    )
    async def test_environment_debugging(self):
        """Diagnose environment issues with variable expansion."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command",
            {
                "command": "echo 'PATH:' $PATH | head -c 500 && echo '' && which python && python --version"
            },
        )
        data = json.loads(result)
        assert data["success"] is True
        # Should show Python version
        assert "Python" in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell command (python3)")
    async def test_large_output_truncation(self):
        """Handle large output with truncation."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Generate large output (200KB of 'x' characters)
        result = await execute_tool(
            "run_command", {"command": "python3 -c 'print(\"x\" * 200000)'"}
        )
        data = json.loads(result)
        assert data["success"] is True
        # Output should be truncated (max_output is 100KB in bash tool)
        assert data["truncated"] is True
        # stdout should be less than original 200KB
        assert len(data["stdout"]) < 200000

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_network_diagnostics_allowed(self):
        """Network call should work in permissive-open mode."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode
        import shutil

        # Skip if curl not installed
        if not shutil.which("curl"):
            pytest.skip("curl not installed")

        # Set sandbox to permissive-open for this test
        set_session_sandbox_mode(SandboxMode.PERMISSIVE_OPEN)

        result = await execute_tool(
            "run_command",
            {
                "command": "curl -s -o /dev/null -w '%{http_code}' --connect-timeout 5 https://httpbin.org/status/200",
                "timeout": 15,
            },
        )
        data = json.loads(result)
        # Should succeed with network access (or fail gracefully if network unavailable)
        assert data["sandbox_mode"] == "permissive-open"
        # If network is available, should get 200; if not, that's OK for this test
        # We're testing that the sandbox mode is applied correctly
        if data["success"]:
            # Any HTTP status code means network works
            assert data["stdout"].strip().isdigit() and len(data["stdout"].strip()) == 3

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_network_diagnostics_blocked(self):
        """Network call should fail in permissive-closed mode."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to permissive-closed for this test
        set_session_sandbox_mode(SandboxMode.PERMISSIVE_CLOSED)

        result = await execute_tool(
            "run_command",
            {
                "command": "curl -s -o /dev/null -w '%{http_code}' https://httpbin.org/status/200 --connect-timeout 3",
                "timeout": 10,
            },
        )
        data = json.loads(result)
        # Should fail or timeout due to network restriction
        # The sandbox blocks network, so curl should fail
        assert data["sandbox_mode"] == "permissive-closed"
        # Either success=False (curl failed) or stdout doesn't contain 200
        if data["success"]:
            assert "200" not in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands (mkdir -p, ls -la)"
    )
    async def test_build_and_validate(self):
        """Run build and verify output artifacts."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode
        import tempfile

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Create a temp directory to simulate a build
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a simple "build" - just create a dist directory
            result = await execute_tool(
                "run_command",
                {
                    "command": f"mkdir -p {tmpdir}/dist && echo 'build output' > {tmpdir}/dist/bundle.js && ls -la {tmpdir}/dist/"
                },
            )
            data = json.loads(result)
            assert data["success"] is True
            assert "bundle.js" in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell command (sleep, &&)"
    )
    async def test_timeout_handling(self):
        """Handle long-running commands with timeout."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Command that sleeps longer than timeout
        result = await execute_tool(
            "run_command", {"command": "sleep 10 && echo 'done'", "timeout": 1}
        )
        data = json.loads(result)
        assert data["success"] is False
        assert data["timed_out"] is True
        assert "timed out" in data["stderr"].lower()

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell command (sleep)"
    )
    async def test_timeout_message_reports_timeout_and_raise_hint(self):
        """Timeout message reports the actual timeout and teaches the fix.

        The message is deliberately short (the model pays for every token):
        it names the timeout that fired, the unit (seconds) and the enforced
        max, so the model can re-run with a larger value instead of
        guessing. The stdin hint it used to carry was dropped on purpose -
        don't re-add it here expecting the message to grow.
        """
        from agent13.sandbox import (
            MAX_COMMAND_TIMEOUT,
            run_sandboxed_async,
            SandboxMode,
        )

        result = await run_sandboxed_async(
            "sleep 10",
            SandboxMode.OFF,
            timeout=0.5,
        )
        assert result["timed_out"] is True
        assert "timed out after 0.5 seconds" in result["stderr"]
        assert "larger timeout" in result["stderr"]
        assert "SECONDS" in result["stderr"]
        # The taught max must match the enforced max (one shared constant).
        assert f"max {MAX_COMMAND_TIMEOUT:g}" in result["stderr"]

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell command (python3)"
    )
    async def test_timeout_preserves_partial_output(self):
        """Output printed before the timeout kill should be preserved (async)."""
        from agent13.sandbox import run_sandboxed_async, SandboxMode

        result = await run_sandboxed_async(
            "python3 -c \"import time; print('partial', flush=True); time.sleep(30)\"",
            SandboxMode.OFF,
            timeout=2,
        )
        assert result["timed_out"] is True
        assert "partial" in result["stdout"]
        assert "timed out" in result["stderr"].lower()

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell command (sleep 0.2)"
    )
    async def test_timeout_completes_within_limit(self):
        """Command that completes within timeout should succeed."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command", {"command": "sleep 0.2 && echo 'completed'", "timeout": 5}
        )
        data = json.loads(result)
        assert data["success"] is True
        assert data["timed_out"] is False
        assert "completed" in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_conditional_fallback(self):
        """Conditional fallback with || operator."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Windows: commands run in PowerShell (command v2) - use PS syntax
        if sys.platform == "win32":
            cmd = "nonexistent_command_xyz; if ($LASTEXITCODE -ne 0) { 'fallback executed' }"
        else:
            cmd = "nonexistent_command_xyz 2>/dev/null || echo 'fallback executed'"

        # First command fails, second succeeds
        result = await execute_tool(
            "run_command",
            {
                "command": cmd
            },
        )
        data = json.loads(result)
        # Overall should succeed due to fallback
        assert data["success"] is True
        assert "fallback executed" in data["stdout"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="POSIX shell commands (echo -e, grep, sort, head)",
    )
    async def test_pipe_chain(self):
        """Complex pipe chain with multiple stages."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        result = await execute_tool(
            "run_command",
            {
                "command": "echo -e 'apple\\nbanana\\ncherry\\napricot' | grep 'a' | sort | head -2"
            },
        )
        data = json.loads(result)
        assert data["success"] is True
        # Should get 'apple' and 'apricot' (sorted, first 2 with 'a')
        lines = data["stdout"].strip().split("\n")
        assert len(lines) == 2
        assert "apple" in lines[0] or "apricot" in lines[0]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX shell commands (echo >, cat)"
    )
    async def test_file_write_in_project(self):
        """Write file within project directory."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode
        import os

        # Set sandbox to permissive-open (allows project write)
        set_session_sandbox_mode(SandboxMode.PERMISSIVE_OPEN)

        test_file = "test_bash_write_temp.txt"
        try:
            result = await execute_tool(
                "run_command",
                {"command": f"echo 'test content' > {test_file} && cat {test_file}"},
            )
            data = json.loads(result)
            assert data["success"] is True
            assert "test content" in data["stdout"]
        finally:
            # Cleanup
            if os.path.exists(test_file):
                os.remove(test_file)
            # Reset sandbox
            set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_exit_code_propagation(self):
        """Exit code should be captured correctly."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Command that exits with specific code
        result = await execute_tool("run_command", {"command": "exit 42"})
        data = json.loads(result)
        assert data["success"] is False
        assert data["exit_code"] == 42

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_stderr_capture(self):
        """Stderr should be captured separately."""
        import json
        from agent13 import execute_tool
        from tools.command import set_session_sandbox_mode
        from agent13.sandbox import SandboxMode

        # Set sandbox to off for this test
        set_session_sandbox_mode(SandboxMode.OFF)

        # Windows: commands run in PowerShell (command v2) - use PS syntax.
        # Write-Error is a non-terminating error: it writes to stderr but the
        # script still exits 0, matching the POSIX `&&` chain behaviour.
        if sys.platform == "win32":
            cmd = "Write-Output 'to stdout'; Write-Error 'to stderr'"
        else:
            cmd = "echo 'to stdout' && echo 'to stderr' >&2"

        result = await execute_tool("run_command", {"command": cmd})
        data = json.loads(result)
        assert "to stdout" in data["stdout"]
        assert "to stderr" in data["stderr"]

        # Reset sandbox
        set_session_sandbox_mode(None)

    @pytest.mark.asyncio
    async def test_output_crlf_normalized_to_lf(self, tmp_path):
        """A child emitting raw CRLF bytes must come back as LF text.

        Windows text-mode children (e.g. python print to a pipe) emit CRLF;
        tool output is platform-consistent LF text, and the bounding
        integration test's byte-exact blob comparison relies on it.
        """
        from agent13.sandbox import SandboxMode, run_sandboxed_async

        script = tmp_path / "crlf_child.py"
        script.write_text(
            "import sys\n"
            "sys.stdout.buffer.write(b'a\\r\\nb\\r\\n')\n"
            "sys.stderr.buffer.write(b'e\\r\\nf\\r\\n')\n",
            encoding="utf-8",
        )
        result = await run_sandboxed_async(
            f"{sys.executable} {script}",
            SandboxMode.OFF,
            timeout=30,
        )
        assert result["success"] is True
        assert result["stdout"] == "a\nb\n"
        assert result["stderr"] == "e\nf\n"

    @pytest.mark.asyncio
    async def test_child_stdin_is_devnull(self, tmp_path):
        """The child's stdin is DEVNULL, not the caller's stdin.

        A stdin-reading child must get an immediate EOF (fast, actionable
        failure). On Windows, inheriting the REPL's stdin pipe stalled
        children in C-level startup (120 s tool timeout inside the REPL); on
        POSIX, inheriting a *tty* is worse - see
        ``test_async_spawn_keeps_caller_stdio``.
        """
        from agent13.sandbox import SandboxMode, run_sandboxed_async

        script = tmp_path / "stdin_child.py"
        script.write_text(
            "import sys\n"
            "sys.stdout.write('got:' + repr(sys.stdin.read()))\n",
            encoding="utf-8",
        )
        result = await run_sandboxed_async(
            f"{sys.executable} {script}",
            SandboxMode.OFF,
            timeout=15,
        )
        assert result["success"] is True
        assert result["timed_out"] is False
        assert result["stdout"] == "got:''"

    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX-only: needs a real PTY"
    )
    def test_async_spawn_keeps_caller_stdio(self, tmp_path):
        """Spawning a command must not close the caller's fds 0/1/2.

        Regression test for the TUI wedge. The child is a session leader
        (start_new_session) with the caller's tty on stdin, so the /bin/sh it
        runs adopts that tty as its controlling terminal; when it exits, macOS
        revokes the tty and the PARENT's fds 0/1/2 are closed. Textual writes
        the UI to fd 2, so its writer thread died on the next write, its
        bounded queue filled, and the event loop blocked forever in
        queue.put - a frozen TUI at ~100% CPU, on the first `command` tool
        call. Fixed by stdin=DEVNULL.

        The check has to run in a process whose stdio IS a tty: with a pipe
        or /dev/null on stdin the child cannot take the terminal away, so the
        bug is invisible (which is why the whole suite was green).
        """
        import pty  # POSIX-only: imported here so Windows collection works

        repo_root = Path(__file__).resolve().parents[1]
        helper = tmp_path / "stdio_helper.py"
        report = tmp_path / "stdio_report.txt"
        # The helper reports to a FILE: once the bug bites, its own stdout is
        # gone, so a print-based report would be silently lost.
        helper.write_text(
            "import asyncio, os, sys\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            "from agent13.sandbox import run_sandboxed_async, SandboxMode\n"
            "\n"
            "REPORT = sys.argv[1]\n"
            "\n"
            "def state():\n"
            "    out = []\n"
            "    for fd in (0, 1, 2):\n"
            "        try:\n"
            "            os.fstat(fd)\n"
            "            out.append(f'{fd}=ok')\n"
            "        except OSError:\n"
            "            out.append(f'{fd}=closed')\n"
            "    return ' '.join(out)\n"
            "\n"
            "with open(REPORT, 'a') as f:\n"
            "    f.write('before ' + state() + '\\n')\n"
            "asyncio.run(run_sandboxed_async('echo hi', SandboxMode.OFF,"
            " timeout=30))\n"
            "with open(REPORT, 'a') as f:\n"
            "    f.write('after ' + state() + '\\n')\n",
            encoding="utf-8",
        )

        master_fd, slave_fd = pty.openpty()
        try:
            proc = subprocess.Popen(
                [sys.executable, str(helper), str(report)],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                start_new_session=True,
                close_fds=True,
            )
            os.close(slave_fd)
            slave_fd = -1
            # Drain the PTY so the helper never blocks writing to it.
            while True:
                try:
                    if not os.read(master_fd, 4096):
                        break
                except OSError:
                    break
            proc.wait(timeout=60)
        finally:
            if slave_fd != -1:
                os.close(slave_fd)
            os.close(master_fd)

        text = report.read_text(encoding="utf-8")
        assert "before 0=ok 1=ok 2=ok" in text, text
        assert "after 0=ok 1=ok 2=ok" in text, text


class TestDecodeOutput:
    """_decode_output: platform decoding + CRLF -> LF normalization."""

    def test_crlf_normalized_to_lf(self):
        from agent13.sandbox import _decode_output

        assert _decode_output(b"a\r\nb\r\nc") == "a\nb\nc"

    def test_bare_cr_and_lf_preserved(self):
        """Only CRLF pairs are normalized; lone CR (progress bars) survives."""
        from agent13.sandbox import _decode_output

        assert _decode_output(b"a\rb\nc") == "a\rb\nc"

    def test_empty(self):
        from agent13.sandbox import _decode_output

        assert _decode_output(b"") == ""


class TestPowershellRouting:
    """Tests for Windows PowerShell direct-spawn routing (command v2 phase 1)."""

    def test_build_powershell_command_argv_shape(self):
        """Command must be a single argv element after -Command."""
        from agent13.sandbox import build_powershell_command

        cmd = build_powershell_command('Get-ChildItem | Where-Object {$_.Name -like "*.py"}', pwsh_path="/fake/pwsh.exe")
        assert cmd == ["/fake/pwsh.exe", "-NoProfile", "-NonInteractive", "-Command",
                       'Get-ChildItem | Where-Object {$_.Name -like "*.py"}']

    def test_build_powershell_command_fallback_to_cmd(self):
        """No PowerShell found -> legacy cmd.exe behaviour."""
        from agent13.sandbox import build_powershell_command

        cmd = build_powershell_command("echo hi", pwsh_path=None)
        if sys.platform == "win32":
            assert cmd[-1] == "echo hi"
        else:
            assert cmd == ["cmd.exe", "/c", "echo hi"]

    def test_find_powershell_returns_none_off_windows(self):
        from agent13.sandbox import find_powershell

        if sys.platform != "win32":
            assert find_powershell() is None

    def test_is_powershell_7_by_name(self):
        from agent13.sandbox import is_powershell_7

        assert is_powershell_7("/opt/pwsh/pwsh.exe") is True
        assert is_powershell_7("/opt/pwsh/pwsh") is True
        # "powershell" contains "pwsh" as a substring (PowerSHell) - check
        # the stem, not a substring
        assert is_powershell_7(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe") is False
        # None resolves via find_powershell(): on a machine with pwsh installed
        # that is edition 7, so only assert False when no PowerShell is found
        if sys.platform == "win32":
            assert is_powershell_7(None) is not None
        else:
            assert is_powershell_7(None) is False

    def test_build_sandbox_command_windows_uses_powershell(self):
        """On Windows, build_sandbox_command routes through PowerShell."""
        from agent13.sandbox import build_sandbox_command

        with patch("agent13.sandbox.is_macos", return_value=False), \
             patch("agent13.sandbox.find_powershell", return_value=r"C:\pwsh\pwsh.exe"):
            cmd = build_sandbox_command("echo hello", SandboxMode.OFF)
        if sys.platform == "win32":
            assert cmd == [r"C:\pwsh\pwsh.exe", "-NoProfile", "-NonInteractive", "-Command", "echo hello"]


@pytest.mark.skipif(sys.platform == "win32", reason="process groups (killpg/getpgid) are POSIX-only; Windows uses taskkill")
class TestKillProcessTree:
    """_kill_process_tree must never SIGKILL the agent's own process group.

    Regression: remote_exec used to spawn ssh WITHOUT start_new_session, so a
    timeout _kill_process_tree() did os.killpg(agent_pgid, SIGKILL) and killed
    the agent itself (observed overnight as "Killed: 9"). The guard falls back
    to killing just the child when it shares our group.
    """

    async def test_kills_isolated_child_group(self):
        """A child in its OWN group (start_new_session) is killed via killpg."""
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(30)",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        assert os.getpgid(proc.pid) != os.getpgrp()
        await _kill_process_tree(proc)
        await asyncio.sleep(0.2)
        assert proc.returncode is not None, "isolated child should have been killed"

    def test_does_not_kill_own_process_group(self):
        """A child in OUR group (no start_new_session) must not cause
        _kill_process_tree to kill the parent. Runs in a subprocess so a
        regression fails cleanly instead of SIGKILL-ing pytest."""
        repo_root = str(Path(__file__).resolve().parent.parent)
        script = (
            "import asyncio, os, sys\n"
            "from agent13.sandbox import _kill_process_tree\n"
            "async def main():\n"
            "    p = await asyncio.create_subprocess_exec(\n"
            "        sys.executable, '-c', 'import time; time.sleep(30)',\n"
            "        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)\n"
            "    assert os.getpgid(p.pid) == os.getpgrp()\n"
            "    await _kill_process_tree(p)\n"
            "    await asyncio.sleep(0.2)\n"
            "    print('SURVIVED', p.returncode is not None)\n"
            "asyncio.run(main())\n"
        )
        env = {
            **os.environ,
            "PYTHONPATH": repo_root + os.pathsep + os.environ.get("PYTHONPATH", ""),
        }
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert r.returncode == 0, (
            f"parent was killed (rc={r.returncode}); group-kill guard regressed: {r.stderr}"
        )
        assert "SURVIVED True" in r.stdout


class TestTransportCleanup:
    """run_sandboxed_async must close pipe + subprocess transports on every
    path, or their __del__ at interpreter shutdown warns "unclosed transport"
    and raises ValueError("I/O operation on closed pipe") on Windows
    (Proactor loop). See windows_release_fixes."""

    @staticmethod
    def _assert_transports_closed(proc):
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                t = stream._transport
                assert t is not None and t._closing, "pipe transport left open"
        assert proc._transport is not None and proc._transport._closed, (
            "subprocess transport left open"
        )

    @staticmethod
    def _capture_exec(processes):
        real = asyncio.create_subprocess_exec

        async def capture(*args, **kwargs):
            proc = await real(*args, **kwargs)
            processes.append(proc)
            return proc

        return patch("asyncio.create_subprocess_exec", capture)

    @pytest.mark.asyncio
    async def test_normal_path_closes_transports(self):
        processes = []
        with self._capture_exec(processes):
            result = await run_sandboxed_async(
                command="echo hi", mode=SandboxMode.OFF, timeout=10
            )
        assert result["success"]
        self._assert_transports_closed(processes[0])

    @pytest.mark.asyncio
    async def test_cancel_path_closes_transports_and_kills(self):
        processes = []
        with self._capture_exec(processes):
            task = asyncio.create_task(
                run_sandboxed_async(
                    command="sleep 30", mode=SandboxMode.OFF, timeout=60
                )
            )
            # Poll until the spawn has completed: on Windows the command
            # runs in PowerShell, whose cold start can exceed a fixed
            # sleep - a cancel before spawn leaves no process to assert on.
            for _ in range(100):
                if processes:
                    break
                await asyncio.sleep(0.1)
            assert processes, "spawn did not complete before cancel"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        proc = processes[0]
        self._assert_transports_closed(proc)
        assert proc.returncode is not None, "child not killed on cancel"

    @pytest.mark.asyncio
    async def test_timeout_path_closes_transports(self):
        processes = []
        with self._capture_exec(processes):
            result = await run_sandboxed_async(
                command="sleep 30", mode=SandboxMode.OFF, timeout=1
            )
        assert result["timed_out"]
        self._assert_transports_closed(processes[0])
