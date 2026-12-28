"""Non-pretty batch (-p --pretty off) separates reasoning from output.

The plain-text callbacks used to print reasoning raw with no label and a
single newline before the first content token, so a model that
interleaves reasoning_content and content (or ends its reasoning without
a trailing newline) left thinking and answer run together on one line.
The callbacks now track block state and separate every transition with
a blank line + label.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent13.cli import run_batch_with_display


async def _drive(capsys, sequence):
    """Run the batch entry point with a stub run_batch driving *sequence*.

    Each entry is ("reasoning"|"token"|"tool"|"result"|"complete", text).
    Returns the captured stdout.
    """

    async def fake_run_batch(agent, prompt, **rest):
        for kind, text in sequence:
            if kind == "reasoning":
                await rest["on_reasoning"](text)
            elif kind == "token":
                await rest["on_token"](text)
            elif kind == "tool":
                await rest["on_tool_call"](text, {})
            elif kind == "result":
                await rest["on_tool_result"](text)
            elif kind == "complete":
                await rest["on_complete"]()

    with patch("agent13.cli.run_batch", fake_run_batch):
        await run_batch_with_display(
            client=MagicMock(),
            model="test-model",
            prompt="ignored by stub",
            pretty=False,
        )
    return capsys.readouterr().out


@pytest.mark.asyncio
async def test_reasoning_then_content_is_labeled(capsys):
    """The normal case: Thinking: block, blank line, Assistant: block."""
    out = await _drive(
        capsys,
        [
            ("reasoning", "let me think"),
            ("reasoning", " about this"),
            ("token", "The answer."),
            ("complete", ""),
        ],
    )
    assert "Thinking: let me think about this" in out
    assert "Thinking: let me think about this\n\nAssistant:\nThe answer." in out


@pytest.mark.asyncio
async def test_interleaved_reasoning_never_glues_to_answer(capsys):
    """Content -> reasoning -> content gets a blank line + label each way."""
    out = await _drive(
        capsys,
        [
            ("token", "First "),
            ("reasoning", "hmm"),
            ("token", "second."),
            ("complete", ""),
        ],
    )
    assert "First Thinking" not in out
    assert "hmmsecond" not in out
    assert "First \n\nThinking: hmm" in out
    assert "hmm\n\nAssistant:\nsecond." in out


@pytest.mark.asyncio
async def test_reasoning_before_tool_call_ends_its_line(capsys):
    """A [Tool: ...] line starts on its own line after reasoning."""
    out = await _drive(
        capsys,
        [
            ("reasoning", "think"),
            ("tool", "read_file"),
            ("result", "contents"),
            ("token", "answer"),
            ("complete", ""),
        ],
    )
    assert "think\n[Tool: read_file" in out
    assert "[Result: contents]" in out
