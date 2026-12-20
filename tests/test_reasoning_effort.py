"""Reasoning-effort control: /reasoning levels, the /thinking rename, ? prefix.

The back-end reasoning_effort request parameter (verified honoured by the
llama.cpp back-end 2026-11-27: "none" -> zero reasoning content) gets three
surfaces: the /reasoning command (session level + project pin), the ? prefix
(one-shot, travels with the queue item), and the /thinking rename of the
widget-folding command.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import AsyncOpenAI
from pytest_httpserver import HTTPServer
from werkzeug import Response

from agent13.commands import (
    complete_param,
    execute_collapse,
    execute_reasoning_effort,
    get_command,
    run_command,
)
from agent13.core import (
    Agent,
    DEFAULT_QUICK_VALUE,
    QUICK_FALLBACK_LEVEL,
    REASONING_EFFORT_LEVELS,
    is_variant_suffix,
)
from agent13.durable_records import DurableRecords
from agent13.pins import (
    get_pinned_reasoning_effort,
    get_pinned_reasoning_quick,
    pin_reasoning_effort,
    pin_reasoning_quick,
    set_pinned,
    SECTION_REASONING_EFFORT,
    SECTION_REASONING_QUICK,
    unpin_reasoning_effort,
)
from agent13.queue import AgentQueue


@pytest.fixture(autouse=True)
def isolated_config_dir(tmp_path, monkeypatch):
    """Isolate the config dir AND the project dir for every test in this module.

    Pins live in the project's own ``.agent13/pins.toml``, so the cwd has to
    be a temp dir too - otherwise a pin written here lands in the repo.
    """
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(tmp_path / "config"))
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)


def _stub_agent(level="off"):
    return SimpleNamespace(reasoning_effort_level=level)


def _agent(level=None):
    """A real Agent with the pin read suppressed (isolation is the test's job)."""
    with patch("agent13.pins.get_pinned_reasoning_effort", return_value=None):
        agent = Agent(MagicMock(), model="test-model")
    if level is not None:
        agent.reasoning_effort_level = level
    return agent


class TestReasoningEffortCommand:
    def test_sets_each_graded_level(self):
        for level in ("none", "low", "medium", "high", "xhigh", "max"):
            agent = _stub_agent()
            result = execute_reasoning_effort(agent, level)
            assert result.success is True
            assert agent.reasoning_effort_level == level
            assert level in result.message

    def test_off_sends_nothing(self):
        agent = _stub_agent("high")
        result = execute_reasoning_effort(agent, "off")
        assert result.success is True
        assert agent.reasoning_effort_level == "off"
        assert "suffix" in result.message

    def test_no_args_shows_status(self):
        result = execute_reasoning_effort(_stub_agent("low"), "")
        assert result.success is True
        assert "low" in result.message

    def test_invalid_level_is_actionable(self):
        result = execute_reasoning_effort(_stub_agent(), "turbo")
        assert result.success is False
        assert "turbo" in result.message
        # The error teaches the valid levels
        assert "none" in result.message and "off" in result.message

    def test_pin_round_trip(self):
        agent = _stub_agent("none")
        result = execute_reasoning_effort(agent, "pin")
        assert result.success is True
        assert get_pinned_reasoning_effort() == "none"

        result = execute_reasoning_effort(agent, "unpin")
        assert result.success is True
        assert get_pinned_reasoning_effort() is None

    def test_pin_off_is_refused(self):
        result = execute_reasoning_effort(_stub_agent("off"), "pin")
        assert result.success is False
        assert get_pinned_reasoning_effort() is None

    def test_status_shows_pin_and_session_divergence(self):
        pin_reasoning_effort("none")
        result = execute_reasoning_effort(_stub_agent("high"), "")
        assert "high" in result.message
        assert "none" in result.message

    def test_reachable_through_run_command(self):
        agent = _stub_agent()
        result = run_command("reasoning", agent, "low")
        assert result is not None
        assert agent.reasoning_effort_level == "low"


class TestResolveReasoningEffort:
    def test_off_resolves_to_none(self):
        assert _agent("off")._resolve_reasoning_effort() is None

    def test_session_level_resolves(self):
        assert _agent("low")._resolve_reasoning_effort() == "low"

    def test_one_shot_beats_session_level(self):
        agent = _agent("high")
        item = SimpleNamespace(reasoning_once="none")
        assert agent._resolve_reasoning_effort(item) == "none"

    def test_one_shot_off_overrides_with_nothing(self):
        # quick=off: ? must send NO parameter even when the session level
        # would send one - "off" is an override-with-nothing, not a fall-through.
        agent = _agent("high")
        item = SimpleNamespace(reasoning_once="off")
        assert agent._resolve_reasoning_effort(item) is None

    def test_item_without_override_uses_session(self):
        agent = _agent("medium")
        item = SimpleNamespace(reasoning_once=None)
        assert agent._resolve_reasoning_effort(item) == "medium"

    def test_no_item_uses_session(self):
        assert _agent("high")._resolve_reasoning_effort() == "high"

    def test_pin_applied_at_construction(self):
        pin_reasoning_effort("none")
        agent = Agent(MagicMock(), model="test-model")
        assert agent.reasoning_effort_level == "none"

    def test_unknown_stored_pin_ignored(self):
        set_pinned(SECTION_REASONING_EFFORT, "turbo")
        agent = Agent(MagicMock(), model="test-model")
        assert agent.reasoning_effort_level == "off"


class TestQueueTransport:
    @pytest.mark.asyncio
    async def test_reasoning_once_travels_with_the_item(self):
        agent = _agent()
        await agent.add_message("hello", reasoning_once="none")
        assert agent.queue.items[0].reasoning_once == "none"

    @pytest.mark.asyncio
    async def test_default_is_none(self):
        agent = _agent()
        await agent.add_message("hello")
        assert agent.queue.items[0].reasoning_once is None


class TestThinkingRename:
    def test_catalogue_thinking_is_the_local_fold(self):
        cmd = get_command("thinking")
        assert cmd is not None
        assert cmd.handler is None  # front-ends dispatch it locally
        assert cmd.completions == ["hide", "show", "pin", "unpin"]

    def test_catalogue_reasoning_is_the_effort_command(self):
        cmd = get_command("reasoning")
        assert cmd is not None
        assert cmd.handler is not None

    def test_thinking_in_both_local_command_sets(self):
        from agent13.repl import _REPL_LOCAL_COMMANDS
        from ui.tui import _TUI_LOCAL_COMMANDS

        assert "thinking" in _REPL_LOCAL_COMMANDS
        assert "thinking" in _TUI_LOCAL_COMMANDS
        assert "reasoning" not in _REPL_LOCAL_COMMANDS
        assert "reasoning" not in _TUI_LOCAL_COMMANDS

    def test_collapse_usage_says_thinking(self):
        result = execute_collapse("reasoning", "bogus", False, lambda v: None)
        assert "/thinking hide" in result.message
        assert "/reasoning" not in result.message


def _make_tui_app():
    """An AgentTUI with a stub agent (the test_tui_mcp_connect pattern)."""
    from ui.tui import AgentTUI as ChatApp

    with patch("ui.tui.get_config", return_value=MagicMock()):
        app = ChatApp(
            client=MagicMock(),
            model="test-model",
            model_names=["test-model"],
            provider="test",
        )

    agent = MagicMock()
    agent.durable_records = DurableRecords()
    agent.model = "test-model"
    agent.provider_name = "test"
    # Real string, not a MagicMock auto-attr: the ? prefix reads it via
    # getattr and a mock would leak into the assertion.
    agent.reasoning_quick_level = "low"
    agent.mcp = None
    agent._mcp = None
    agent._mcp_server_configs = []
    agent._ensure_mcp = AsyncMock(return_value=None)
    agent.add_message = AsyncMock()
    agent.queue = AgentQueue()
    agent.is_pausing = False
    agent.is_paused = False
    agent.status = MagicMock()
    agent.status.value = "idle"
    agent.tool_stats = MagicMock()
    agent.tool_stats.total_calls = 0
    agent.auto_context_chain_used = 0
    agent.reasoning_effort_level = "off"

    async def _run_forever():
        import asyncio

        await asyncio.Event().wait()

    agent.run = _run_forever
    app.agent = agent
    return app


class TestPrefixTUI:
    @pytest.mark.asyncio
    async def test_question_mark_prefix_sends_the_quick_level(self):
        app = _make_tui_app()
        async with app.run_test() as pilot:
            input_field = app.query_one("#input-field")
            input_field.focus()
            await pilot.pause()

            await pilot.press(*"?What did you mean by estate")
            await pilot.press("enter")
            await pilot.pause(0.3)

            agent_add = app.agent.add_message
            assert agent_add.await_count == 1
            kwargs = agent_add.await_args.kwargs
            assert kwargs.get("reasoning_once") == "low"  # the quick default
            (text_arg,), _ = agent_add.await_args
            assert text_arg == "What did you mean by estate"

    @pytest.mark.asyncio
    async def test_question_mark_prefix_uses_a_changed_quick_level(self):
        app = _make_tui_app()
        app.agent.reasoning_quick_level = "none"
        async with app.run_test() as pilot:
            input_field = app.query_one("#input-field")
            input_field.focus()
            await pilot.pause()

            await pilot.press(*"?What did you mean by estate")
            await pilot.press("enter")
            await pilot.pause(0.3)

            kwargs = app.agent.add_message.await_args.kwargs
            assert kwargs.get("reasoning_once") == "none"

    @pytest.mark.asyncio
    async def test_plain_message_has_no_override(self):
        app = _make_tui_app()
        async with app.run_test() as pilot:
            input_field = app.query_one("#input-field")
            input_field.focus()
            await pilot.pause()

            await pilot.press(*"plain message")
            await pilot.press("enter")
            await pilot.pause(0.3)

            kwargs = app.agent.add_message.await_args.kwargs
            assert kwargs.get("reasoning_once") is None

    @pytest.mark.asyncio
    async def test_bare_question_mark_is_literal(self):
        app = _make_tui_app()
        async with app.run_test() as pilot:
            input_field = app.query_one("#input-field")
            input_field.focus()
            await pilot.pause()

            await pilot.press("?")
            await pilot.press("enter")
            await pilot.pause(0.3)

            agent_add = app.agent.add_message
            assert agent_add.await_count == 1
            (text_arg,), _ = agent_add.await_args
            assert text_arg == "?"
            assert agent_add.await_args.kwargs.get("reasoning_once") is None


def make_sse_response(with_reasoning=False, model="test-model"):
    """SSE chunks simulating a chat completion stream (optionally reasoning)."""
    chunks = []
    if with_reasoning:
        chunks.append(
            {
                "choices": [
                    {"delta": {"reasoning_content": "hmm let me think"}, "index": 0}
                ]
            }
        )
    chunks.append({"choices": [{"delta": {"content": "Hello"}, "index": 0}]})
    chunks.append(
        {"choices": [{"delta": {"content": "!"}, "index": 0, "finish_reason": "stop"}]}
    )
    chunks.append(
        {
            "choices": [{"delta": {}, "index": 0, "finish_reason": None}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
    )
    lines = []
    for chunk in chunks:
        chunk["id"] = "chatcmpl-test"
        chunk["model"] = model
        chunk["object"] = "chat.completion.chunk"
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines)


@pytest.fixture
def wire(httpserver: HTTPServer):
    """A real OpenAI client on a mock server that captures request bodies."""
    captured = []

    def capturing_handler(request):
        captured.append(request.get_json(force=True))
        return Response(make_sse_response(), content_type="text/event-stream")

    httpserver.expect_request(
        "/v1/chat/completions", method="POST"
    ).respond_with_handler(capturing_handler)
    client = AsyncOpenAI(
        api_key="test-key", base_url=httpserver.url_for("/v1"), max_retries=0
    )
    return client, captured


class TestWire:
    @pytest.mark.asyncio
    async def test_none_reaches_the_wire(self, wire):
        client, captured = wire
        agent = Agent(client, model="test-model")
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}],
            source="assistant",
            reasoning_effort="none",
        ):
            pass

        assert len(captured) == 1
        assert captured[0]["reasoning_effort"] == "none"

    @pytest.mark.asyncio
    async def test_off_sends_no_parameter(self, wire):
        client, captured = wire
        agent = Agent(client, model="test-model")
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}], source="assistant"
        ):
            pass

        assert len(captured) == 1
        assert "reasoning_effort" not in captured[0]

    @pytest.mark.asyncio
    async def test_graded_level_reaches_the_wire(self, wire):
        client, captured = wire
        agent = Agent(client, model="test-model")
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}],
            source="assistant",
            reasoning_effort="high",
        ):
            pass

        assert captured[0]["reasoning_effort"] == "high"

    @pytest.mark.asyncio
    async def test_model_override_reaches_the_wire_without_the_parameter(
        self, wire
    ):
        # The variant path: the MODEL NAME carries the method, so no
        # reasoning_effort parameter is sent alongside it.
        client, captured = wire
        agent = Agent(client, model="test-model")
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}],
            source="assistant",
            model_override="test-model:nothink",
        ):
            pass

        assert captured[0]["model"] == "test-model:nothink"
        assert "reasoning_effort" not in captured[0]

    @pytest.mark.asyncio
    async def test_no_override_keeps_the_agent_model(self, wire):
        client, captured = wire
        agent = Agent(client, model="test-model")
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}],
            source="assistant",
            model_override=None,
        ):
            pass

        assert captured[0]["model"] == "test-model"

    @pytest.mark.asyncio
    async def test_quiet_none_stream_leaves_the_guard_alone(self, wire):
        client, captured = wire
        agent = Agent(client, model="test-model")
        assert agent.reasoning_none_ignored is False
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}],
            source="assistant",
            reasoning_effort="none",
        ):
            pass

        # The wire fixture answers without reasoning content: nothing tripped.
        assert agent.reasoning_none_ignored is False
        assert agent.reasoning_effort_sent == "none"

    @pytest.mark.asyncio
    async def test_reasoning_content_on_a_none_stream_trips_the_guard(
        self, httpserver: HTTPServer
    ):
        httpserver.expect_request(
            "/v1/chat/completions", method="POST"
        ).respond_with_data(
            make_sse_response(with_reasoning=True), content_type="text/event-stream"
        )
        client = AsyncOpenAI(
            api_key="test-key", base_url=httpserver.url_for("/v1"), max_retries=0
        )
        agent = Agent(client, model="test-model")
        async for _ in agent._stream_and_emit(
            [{"role": "user", "content": "hi"}],
            source="assistant",
            reasoning_effort="none",
        ):
            pass

        assert agent.reasoning_none_ignored is True
        assert agent.reasoning_effort_sent == "none"


class TestPersistence:
    @pytest.mark.asyncio
    async def test_level_survives_save_and_load(self, tmp_path):
        from agent13.persistence import load_context, save_context

        agent = _agent("none")
        await agent.add_message("hello")
        path = tmp_path / "save.ctx"
        save_context(agent, path)

        fresh = _agent("off")
        assert fresh.reasoning_effort_level == "off"
        load_context(fresh, path)
        assert fresh.reasoning_effort_level == "none"

    def test_unknown_saved_value_falls_back_to_off(self, tmp_path):
        from agent13.persistence import load_context, save_context

        path = tmp_path / "save.ctx"
        save_context(_agent("low"), path)

        data = json.loads(path.read_text())
        data["reasoning_effort"] = "turbo"
        path.write_text(json.dumps(data))

        fresh = _agent("off")
        load_context(fresh, path)
        assert fresh.reasoning_effort_level == "off"

    def test_older_save_without_the_field_defaults_to_off(self, tmp_path):
        from agent13.persistence import load_context, save_context

        path = tmp_path / "save.ctx"
        save_context(_agent("low"), path)

        data = json.loads(path.read_text())
        del data["reasoning_effort"]
        path.write_text(json.dumps(data))

        fresh = _agent("off")
        load_context(fresh, path)
        assert fresh.reasoning_effort_level == "off"


class TestQuickLevel:
    """The quick dial: what the ? one-shot prefix sends. The default is the
    model-VARIANT suffix :nothink; changed via /reasoning quick <value>,
    pinned per project."""

    def test_default_is_the_nothink_variant(self):
        assert _agent().reasoning_quick_level == DEFAULT_QUICK_VALUE
        assert DEFAULT_QUICK_VALUE == ":nothink"

    def test_the_two_constants_are_not_interchangeable(self):
        # DEFAULT_QUICK_VALUE is a SUFFIX (append to the model name);
        # QUICK_FALLBACK_LEVEL is a LEVEL (a reasoning_effort value). Collapsing
        # them would put reasoning_effort=":nothink" on the wire.
        assert is_variant_suffix(DEFAULT_QUICK_VALUE) is True
        assert is_variant_suffix(QUICK_FALLBACK_LEVEL) is False
        assert QUICK_FALLBACK_LEVEL in REASONING_EFFORT_LEVELS

    def test_quick_shows_the_default(self):
        result = execute_reasoning_effort(_stub_agent(), "quick")
        assert result.success is True
        assert DEFAULT_QUICK_VALUE in result.message

    def test_quick_set_each_level(self):
        for level in ("off", "none", "low", "medium", "high", "xhigh", "max"):
            agent = _stub_agent()
            result = execute_reasoning_effort(agent, f"quick {level}")
            assert result.success is True, level
            assert agent.reasoning_quick_level == level

    def test_quick_invalid_level_is_actionable(self):
        result = execute_reasoning_effort(_stub_agent(), "quick turbo")
        assert result.success is False
        assert "turbo" in result.message

    def test_quick_pin_round_trip(self):
        agent = _stub_agent()
        execute_reasoning_effort(agent, "quick none")
        result = execute_reasoning_effort(agent, "quick pin")
        assert result.success is True
        assert get_pinned_reasoning_quick() == "none"

        result = execute_reasoning_effort(agent, "quick unpin")
        assert result.success is True
        assert get_pinned_reasoning_quick() is None

    def test_quick_pin_off_is_refused(self):
        agent = _stub_agent()
        execute_reasoning_effort(agent, "quick off")
        result = execute_reasoning_effort(agent, "quick pin")
        assert result.success is False
        assert get_pinned_reasoning_quick() is None

    def test_quick_unpin_without_pin_reports_cleanly(self):
        result = execute_reasoning_effort(_stub_agent(), "quick unpin")
        assert result.success is False

    def test_bare_reasoning_shows_both_dials(self):
        result = execute_reasoning_effort(_stub_agent("high"), "")
        assert result.success is True
        assert "high" in result.message
        assert f"Quick: {DEFAULT_QUICK_VALUE}" in result.message

    def test_quick_pin_applied_at_construction(self):
        pin_reasoning_quick("none")
        agent = Agent(MagicMock(), model="test-model")
        assert agent.reasoning_quick_level == "none"

    def test_quick_unknown_stored_pin_ignored(self):
        set_pinned(SECTION_REASONING_QUICK, "turbo")
        agent = Agent(MagicMock(), model="test-model")
        assert agent.reasoning_quick_level == DEFAULT_QUICK_VALUE

    @pytest.mark.asyncio
    async def test_quick_level_survives_save_and_load(self, tmp_path):
        from agent13.persistence import load_context, save_context

        agent = _agent()
        agent.reasoning_quick_level = "none"
        await agent.add_message("hello")
        path = tmp_path / "save.ctx"
        save_context(agent, path)

        fresh = _agent()
        assert fresh.reasoning_quick_level == DEFAULT_QUICK_VALUE
        load_context(fresh, path)
        assert fresh.reasoning_quick_level == "none"

    @pytest.mark.asyncio
    async def test_quick_unknown_saved_value_falls_back_to_the_default(self, tmp_path):
        from agent13.persistence import load_context, save_context

        path = tmp_path / "save.ctx"
        save_context(_agent(), path)

        data = json.loads(path.read_text())
        data["reasoning_quick_level"] = "turbo"
        path.write_text(json.dumps(data))

        fresh = _agent()
        load_context(fresh, path)
        assert fresh.reasoning_quick_level == DEFAULT_QUICK_VALUE

    @pytest.mark.asyncio
    async def test_an_old_save_keeping_low_keeps_low(self, tmp_path):
        # "explicitly chose low" and "was the old default" are indistinguishable
        # in a save, so a stored level is honoured - only the unconfigured
        # default moved to the variant.
        from agent13.persistence import load_context, save_context

        path = tmp_path / "save.ctx"
        save_context(_agent(), path)

        data = json.loads(path.read_text())
        data["reasoning_quick_level"] = "low"
        path.write_text(json.dumps(data))

        fresh = _agent()
        load_context(fresh, path)
        assert fresh.reasoning_quick_level == "low"


class TestQuickVariantMethod:
    """The model-variant quick method.

    A quick value may be a VARIANT SUFFIX (":nothink") - "append this to
    whatever model I am on", so the setting is portable across models.
    Resolution happens at SEND time against the provider's model list; a
    suffix that does not resolve falls back to the level default (choice B:
    a model switch resets the method to the level).
    """

    def _variant_agent(self, models, model="test-model"):
        agent = _agent()
        agent.model = model
        agent.available_models = list(models)
        return agent

    def test_is_variant_suffix_accepts_a_leading_colon(self):
        assert is_variant_suffix(":nothink") is True
        assert is_variant_suffix(":medium") is True

    def test_is_variant_suffix_rejects_levels_and_junk(self):
        for bad in ("low", "off", ":", "", ":two words", None, 5):
            assert is_variant_suffix(bad) is False

    def test_model_variants_lists_only_this_models_suffixes(self):
        agent = self._variant_agent(
            ["test-model", "test-model:nothink", "other-model:nothink"]
        )
        assert agent.model_variants() == [":nothink"]

    def test_quick_accepts_a_variant_suffix(self):
        agent = self._variant_agent(["test-model:nothink"])
        result = execute_reasoning_effort(agent, "quick :nothink")
        assert result.success is True
        assert agent.reasoning_quick_level == ":nothink"
        # The status says what will actually happen on the wire.
        assert "test-model:nothink" in result.message

    def test_quick_variant_that_does_not_resolve_says_so(self):
        agent = self._variant_agent(["test-model"])
        result = execute_reasoning_effort(agent, "quick :nothink")
        assert result.success is True
        assert "fall back" in result.message
        assert "low" in result.message

    def test_quick_variant_case_is_preserved(self):
        # The provider's model list is case-sensitive: the value must reach
        # it verbatim, so the command must not lowercase it.
        agent = self._variant_agent(["test-model:NoThink"])
        execute_reasoning_effort(agent, "quick :NoThink")
        assert agent.reasoning_quick_level == ":NoThink"

    def test_quick_bad_value_is_still_rejected(self):
        agent = self._variant_agent(["test-model:nothink"])
        result = execute_reasoning_effort(agent, "quick :")
        assert result.success is False

    def test_quick_variant_pins(self):
        agent = self._variant_agent(["test-model:nothink"])
        execute_reasoning_effort(agent, "quick :nothink")
        result = execute_reasoning_effort(agent, "quick pin")
        assert result.success is True
        assert get_pinned_reasoning_quick() == ":nothink"

    def test_pinning_an_unresolvable_variant_pins_but_warns(self):
        # Pinning is still right (the pin follows the model), but the user
        # must not be left believing this model will honour it.
        agent = self._variant_agent(["test-model"])
        execute_reasoning_effort(agent, "quick :nothink")
        result = execute_reasoning_effort(agent, "quick pin")
        assert result.success is True
        assert get_pinned_reasoning_quick() == ":nothink"
        assert "Note:" in result.message

    def test_bare_reasoning_shows_the_resolved_variant(self):
        agent = self._variant_agent(["test-model:nothink"])
        agent.reasoning_quick_level = ":nothink"
        result = execute_reasoning_effort(agent, "")
        assert "test-model:nothink" in result.message

    def test_variant_pin_applied_at_construction(self):
        pin_reasoning_quick(":nothink")
        agent = Agent(MagicMock(), model="test-model")
        assert agent.reasoning_quick_level == ":nothink"

    @pytest.mark.asyncio
    async def test_variant_survives_save_and_load(self, tmp_path):
        from agent13.persistence import load_context, save_context

        agent = _agent()
        agent.reasoning_quick_level = ":nothink"
        await agent.add_message("hello")
        path = tmp_path / "save.ctx"
        save_context(agent, path)

        fresh = _agent()
        load_context(fresh, path)
        assert fresh.reasoning_quick_level == ":nothink"

    def test_variant_beats_the_parameter_when_it_resolves(self):
        agent = self._variant_agent(["test-model:nothink"])
        item = SimpleNamespace(reasoning_once=":nothink")
        assert agent._resolve_model_override(item) == "test-model:nothink"
        # The variant's own template governs -> no parameter at all.
        assert agent._resolve_reasoning_effort(item) is None

    def test_unresolved_variant_falls_back_to_the_level(self):
        agent = self._variant_agent(["test-model"])
        item = SimpleNamespace(reasoning_once=":nothink")
        assert agent._resolve_model_override(item) is None
        assert agent._resolve_reasoning_effort(item) == QUICK_FALLBACK_LEVEL

    def test_the_unconfigured_default_is_the_variant_on_the_wire(self):
        # The point of the default: an untouched `?` on a provider that lists
        # the variant sends NO parameter (the variant's template governs) and
        # rides the base model's KV cache instead of re-prefilling the prefix.
        agent = self._variant_agent(["test-model", "test-model:nothink"])
        assert agent.reasoning_quick_level == DEFAULT_QUICK_VALUE
        item = SimpleNamespace(reasoning_once=agent.reasoning_quick_level)
        assert agent._resolve_model_override(item) == "test-model:nothink"
        assert agent._resolve_reasoning_effort(item) is None

    def test_the_default_falls_back_to_the_level_without_the_variant(self):
        agent = self._variant_agent(["test-model"])
        assert agent.reasoning_quick_level == DEFAULT_QUICK_VALUE
        item = SimpleNamespace(reasoning_once=agent.reasoning_quick_level)
        assert agent._resolve_model_override(item) is None
        assert agent._resolve_reasoning_effort(item) == QUICK_FALLBACK_LEVEL

    def test_variant_resolution_follows_a_model_switch(self):
        # Nothing is cached: the same setting resolves against whatever
        # model the agent is on when the turn is sent.
        agent = self._variant_agent(["test-model:nothink"])
        agent.model = "other-model"
        item = SimpleNamespace(reasoning_once=":nothink")
        assert agent._resolve_model_override(item) is None

    def test_a_plain_level_never_produces_a_model_override(self):
        agent = self._variant_agent(["test-model:nothink"])
        item = SimpleNamespace(reasoning_once="low")
        assert agent._resolve_model_override(item) is None
        assert agent._resolve_reasoning_effort(item) == "low"


class TestReasoningCompletion:
    """Two-level tab completion. The machinery is SPAN-based: partial is
    everything after "/reasoning " and the match replaces that span, so
    second-level matches carry the "quick " prefix."""

    def test_top_level_offers_quick(self):
        options = complete_param("reasoning", MagicMock(), "", "/reasoning")
        assert "quick" in options
        assert "pin" in options

    def test_first_arg_partial_matches_quick(self):
        options = complete_param("reasoning", MagicMock(), "qu", "/reasoning qu")
        assert options == ["quick"]

    def test_after_quick_space_offers_prefixed_levels(self):
        # The exact user flow: "/reasoning quick " + Tab (partial = "quick ")
        options = complete_param(
            "reasoning", MagicMock(), "quick ", "/reasoning quick "
        )
        assert "quick low" in options
        assert "quick none" in options
        assert "quick pin" in options
        # every match keeps the prefix so the span replace stays correct
        assert all(o.startswith("quick ") for o in options)

    def test_after_quick_partial_filters_prefixed(self):
        options = complete_param(
            "reasoning", MagicMock(), "quick l", "/reasoning quick l"
        )
        assert options == ["quick low"]

    def test_quick_word_alone_offers_prefixed_levels(self):
        options = complete_param(
            "reasoning", MagicMock(), "quick", "/reasoning quick"
        )
        assert "quick" in options
        assert "quick low" in options

    def test_top_level_partial_still_filters_levels(self):
        options = complete_param("reasoning", MagicMock(), "no", "/reasoning no")
        assert options == ["none"]

    def test_completion_offers_the_models_variants(self):
        agent = MagicMock()
        agent.model_variants.return_value = [":nothink"]
        options = complete_param("reasoning", agent, "quick ", "/reasoning quick ")
        assert "quick :nothink" in options
        # Still span-safe: every match carries the typed prefix.
        assert all(o.startswith("quick ") for o in options)

    def test_completion_filters_variants_by_prefix(self):
        agent = MagicMock()
        agent.model_variants.return_value = [":nothink"]
        options = complete_param("reasoning", agent, "quick :", "/reasoning quick :")
        assert options == ["quick :nothink"]

    def test_completion_without_variants_is_unchanged(self):
        agent = MagicMock()
        agent.model_variants.return_value = []
        options = complete_param("reasoning", agent, "quick ", "/reasoning quick ")
        assert "quick low" in options
        assert not any(o.startswith("quick :") for o in options)


def test_levels_tuple_is_the_one_vocabulary():
    assert REASONING_EFFORT_LEVELS == (
        "off",
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )


def test_unpin_without_pin_reports_cleanly():
    # Isolated config dir -> no pins file exists at all
    assert unpin_reasoning_effort() is False
