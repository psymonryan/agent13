"""Integration tests for the streaming capture, through the real tool path.

The reproduction from the 2026-12-14 report: a command emitting 2,000,000
bytes. Before the fix the tool-result bounding layer spilled the
ALREADY-truncated 100,214-byte envelope and called it "full output ... for
reference". After the fix the sandbox's capture spills the COMPLETE stream
and the model-facing marker names that complete file.

These run through execute_tool("run_command", ...) so the bounding layer is in
the loop: the assertions cover BOTH layers - the file is complete and the
envelope no longer triggers a second (misleading) spill.
"""

import json
import os
import re
import sys

import pytest

EMITTED = 2_000_000
# POSIX only, same pattern as the neighbouring large-output tests in
# test_sandbox.py. The unit tests (test_stream_capture.py) run everywhere.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX shell command"
)


@pytest.mark.asyncio
async def test_two_mb_command_spills_a_complete_file():
    from agent13 import execute_tool
    from agent13.sandbox import SandboxMode
    from tools.command import set_session_sandbox_mode

    set_session_sandbox_mode(SandboxMode.OFF)
    try:
        result = await execute_tool(
            "run_command",
            {"command": "head -c 2000000 /dev/zero | tr '\\0' 'a'"},
        )
        data = json.loads(result)
        assert data["success"] is True
        assert data["truncated"] is True
        assert data["stdout_bytes"] == EMITTED

        # The marker names the complete file; it is exactly the emitted size.
        m = re.search(
            r"full output saved to (\S+) for reference", data["stdout"]
        )
        assert m, f"no spill pointer in stdout: {data['stdout'][:200]}"
        path = m.group(1)
        assert os.path.getsize(path) == EMITTED

        # The marker reports the REAL total, not a post-truncation size.
        assert "of 2000000" in data["stdout"]

        # Exactly ONE pointer: the envelope (head+tail+marker) stays under
        # the default [tools] max_result_chars, so the bounding layer does
        # not add a second "full output saved" for a truncated copy.
        assert data["stdout"].count("full output saved to") == 1

        # The head is the real start of the stream.
        assert data["stdout"].startswith("a")
    finally:
        set_session_sandbox_mode(None)


@pytest.mark.asyncio
async def test_timeout_with_large_output_spills_too():
    """A command that times out after emitting a lot still spills the
    complete partial output (the timeout path shares the capture)."""
    from agent13 import execute_tool
    from agent13.sandbox import SandboxMode
    from tools.command import set_session_sandbox_mode

    set_session_sandbox_mode(SandboxMode.OFF)
    try:
        result = await execute_tool(
            "run_command",
            {
                "command": (
                    "head -c 500000 /dev/zero | tr '\\0' 'b'; sleep 30"
                ),
                "timeout": 2,
            },
        )
        data = json.loads(result)
        assert data["status"] == "timeout"
        assert data["timed_out"] is True
        assert data["stdout_bytes"] >= 500_000
        m = re.search(
            r"full output saved to (\S+) for reference", data["stdout"]
        )
        assert m, f"no spill pointer in stdout: {data['stdout'][:200]}"
        assert os.path.getsize(m.group(1)) == data["stdout_bytes"]
    finally:
        set_session_sandbox_mode(None)
