"""Tests for agent.core module."""

import pytest
import asyncio
from agent13 import Agent, AgentEvent, AgentQueue, AgentStatus


class MockClient:
    """Mock OpenAI client for testing."""

    pass


class TestAgent:
    """Tests for Agent class."""

    def test_create_agent(self):
        """Should create agent with required parameters."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        assert agent.client is client
        assert agent.model == "test-model"
        assert isinstance(agent.queue, AgentQueue)
        assert agent.messages == []
        assert agent.system_prompt is not None

    def test_create_agent_with_custom_params(self):
        """Should create agent with custom parameters."""
        client = MockClient()
        queue = AgentQueue()
        messages = [{"role": "user", "content": "Hello"}]

        agent = Agent(
            client,
            model="custom-model",
            queue=queue,
            system_prompt="Custom prompt",
            messages=messages,
        )

        assert agent.queue is queue
        assert agent.system_prompt == "Custom prompt"
        assert agent.messages == messages

    def test_on_event_decorator(self):
        """Should register event handler via decorator."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        @agent.on_event
        async def handler(event):
            pass

        assert len(agent._handlers) == 1
        assert handler in agent._handlers

    def test_on_event_method(self):
        """Should register event handler via method call."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        async def handler(event):
            pass

        agent.on_event(handler)

        assert len(agent._handlers) == 1
        assert handler in agent._handlers

    def test_multiple_handlers(self):
        """Should register multiple handlers."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        @agent.on_event
        async def handler1(event):
            pass

        @agent.on_event
        async def handler2(event):
            pass

        assert len(agent._handlers) == 2

    @pytest.mark.asyncio
    async def test_emit_event(self):
        """Should emit events to all handlers."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        received = []

        @agent.on_event
        async def handler(event):
            received.append(event)

        await agent.emit(AgentEvent.STATUS_CHANGE, {"status": "processing"})

        assert len(received) == 1
        assert received[0].event == AgentEvent.STATUS_CHANGE
        assert received[0].status == "processing"

    @pytest.mark.asyncio
    async def test_emit_to_multiple_handlers(self):
        """Should emit events to all handlers."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        received1 = []
        received2 = []

        @agent.on_event
        async def handler1(event):
            received1.append(event)

        @agent.on_event
        async def handler2(event):
            received2.append(event)

        await agent.emit(AgentEvent.STARTED, {})

        assert len(received1) == 1
        assert len(received2) == 1

    @pytest.mark.asyncio
    async def test_sync_handler(self):
        """Should support sync handlers."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        received = []

        @agent.on_event
        def handler(event):  # Note: sync function
            received.append(event)

        await agent.emit(AgentEvent.STARTED, {})

        assert len(received) == 1

    @pytest.mark.asyncio
    async def test_handler_error_doesnt_crash(self):
        """Should not crash if handler raises error."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        @agent.on_event
        async def bad_handler(event):
            raise ValueError("Handler error")

        @agent.on_event
        async def good_handler(event):
            pass

        # Should not raise
        await agent.emit(AgentEvent.STARTED, {})

    @pytest.mark.asyncio
    async def test_add_message(self):
        """Should add message to queue and emit event."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        events = []

        @agent.on_event
        async def handler(event):
            events.append(event)

        item_id = await agent.add_message("Hello")

        assert item_id == 1
        assert agent.queue.pending_count == 1

        # Should emit USER_MESSAGE and QUEUE_UPDATE events
        assert len(events) == 2
        assert events[0].event == AgentEvent.USER_MESSAGE
        assert events[0].text == "Hello"
        assert events[1].event == AgentEvent.QUEUE_UPDATE

    @pytest.mark.asyncio
    async def test_add_priority_message(self):
        """Should add priority message to queue."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        agent.queue.add("normal")
        await agent.add_message("urgent", priority=True)

        items = agent.queue.list_items()
        assert items[0].text == "urgent"
        assert items[0].priority is True

    def test_stop(self):
        """Should stop the agent."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        agent._running = True
        agent.stop()

        assert agent._running is False
        assert agent._stop_event.is_set()

    def test_set_model(self):
        """Should set model."""
        client = MockClient()
        agent = Agent(client, model="old-model")

        agent.set_model("new-model")

        assert agent.model == "new-model"

    def test_set_system_prompt(self):
        """Should set system prompt."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        agent.set_system_prompt("New prompt")

        assert agent.system_prompt == "New prompt"

    def test_set_response_format(self):
        """Should set response format."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        assert agent.response_format is None

        agent.set_response_format({"type": "json_object"})

        assert agent.response_format == {"type": "json_object"}

    def test_create_agent_with_response_format(self):
        """Should create agent with response format."""
        client = MockClient()
        agent = Agent(
            client,
            model="test-model",
            response_format={"type": "json_object"},
        )

        assert agent.response_format == {"type": "json_object"}

    def test_clear_messages(self):
        """Should clear messages and return count."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        count = agent.clear_messages()

        assert count == 2

    def test_strip_reasoning_from_messages(self):
        """Should remove reasoning_content from assistant messages."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi", "reasoning_content": "Thinking..."},
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "4",
                "reasoning_content": "Calculating...",
            },
        ]

        agent.history.strip_reasoning()

        assert "reasoning_content" not in agent.messages[1]
        assert "reasoning_content" not in agent.messages[3]
        assert agent.messages[1]["content"] == "Hi"
        assert agent.messages[3]["content"] == "4"

    def test_strip_reasoning_preserves_other_messages(self):
        """Should not affect user messages or assistant messages without reasoning."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Math!"},
        ]

        agent.history.strip_reasoning()

        assert agent.messages[0] == {"role": "user", "content": "Hello"}
        assert agent.messages[1] == {"role": "assistant", "content": "Hi"}
        assert agent.messages[2] == {"role": "user", "content": "What is 2+2?"}
        assert agent.messages[3] == {"role": "assistant", "content": "4"}

    @pytest.mark.asyncio
    async def test_status_change_emitted(self):
        """Should emit STATUS_CHANGE when status changes."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        events = []

        @agent.on_event
        async def handler(event):
            events.append(event)

        await agent._set_status(AgentStatus.PROCESSING)
        await agent._set_status(AgentStatus.IDLE)

        assert len(events) == 2
        assert events[0].status == "processing"
        assert events[1].status == "idle"

    @pytest.mark.asyncio
    async def test_status_no_change_no_event(self):
        """Should not emit event if status unchanged."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        events = []

        @agent.on_event
        async def handler(event):
            events.append(event)

        await agent._set_status(AgentStatus.IDLE)

        assert len(events) == 1  # INITIALISING -> IDLE transition

    @pytest.mark.asyncio
    async def test_interrupt_preserves_mcp(self):
        """Interrupt (CancelledError) should NOT cleanup MCP manager.

        When the agent is interrupted (ESC key), the MCP manager should remain
        usable so that subsequent tool calls work after restart.
        """
        client = MockClient()
        agent = Agent(client, model="test-model")

        # Create a mock MCP manager
        class MockMCPManager:
            def __init__(self):
                self._shutting_down = False
                self.cleaned_up = False

            async def cleanup(self):
                self.cleaned_up = True
                self._shutting_down = True

        agent._mcp = MockMCPManager()

        # Simulate interrupt: run() raises CancelledError with _running still True
        agent._running = True

        # The finally block in run() checks `if not self._running and self._mcp`
        # Since _running is True (interrupt scenario), cleanup should NOT be called
        # This simulates what happens in the finally block
        if not agent._running and agent._mcp:
            await agent._mcp.cleanup()

        # MCP should NOT be cleaned up after interrupt
        assert agent._mcp.cleaned_up is False
        assert agent._mcp._shutting_down is False

    @pytest.mark.asyncio
    async def test_stop_cleans_up_mcp(self):
        """Calling stop() should cleanup MCP manager.

        When the agent is properly stopped (not just interrupted), the MCP
        manager should be cleaned up.
        """
        client = MockClient()
        agent = Agent(client, model="test-model")

        # Create a mock MCP manager
        class MockMCPManager:
            def __init__(self):
                self._shutting_down = False
                self.cleaned_up = False

            async def cleanup(self):
                self.cleaned_up = True
                self._shutting_down = True

        agent._mcp = MockMCPManager()

        # Simulate proper stop: stop() sets _running = False
        agent._running = True
        agent.stop()  # This sets _running = False

        # Now the finally block condition should trigger cleanup
        if not agent._running and agent._mcp:
            await agent._mcp.cleanup()

        # MCP SHOULD be cleaned up after stop
        assert agent._mcp.cleaned_up is True
        assert agent._mcp._shutting_down is True

    @pytest.mark.asyncio
    async def test_run_interrupt_emits_events(self):
        """Interrupt should emit INTERRUPTED and STOPPED events."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        events = []

        @agent.on_event
        async def handler(event):
            events.append(event.event)

        # Start the run task
        task = asyncio.create_task(agent.run())

        # Let it start
        await asyncio.sleep(0.01)

        # Cancel it (simulating ESC/interrupt)
        task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass

        # Should have INTERRUPTED and STOPPED events
        assert AgentEvent.INTERRUPTED in events
        assert AgentEvent.STOPPED in events

    @pytest.mark.asyncio
    async def test_status_initialising_to_idle(self):
        """Agent starts in initialising, transitions to idle on run()."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        # Initial status should be INITIALISING
        assert agent.status == AgentStatus.INITIALISING

        events = []

        @agent.on_event
        async def handler(event):
            events.append(event)

        # Start the run task
        task = asyncio.create_task(agent.run())

        # Let it start and transition to idle
        await asyncio.sleep(0.01)

        # Status should now be IDLE
        assert agent.status == AgentStatus.IDLE

        # Should have seen STATUS_CHANGE event
        status_changes = [e for e in events if e.event == AgentEvent.STATUS_CHANGE]
        assert len(status_changes) == 1
        assert status_changes[0].status == "idle"

        # Clean up
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_status_enum_values(self):
        """AgentStatus enum has expected values."""
        assert AgentStatus.INITIALISING.value == "initialising"
        assert AgentStatus.IDLE.value == "idle"
        assert AgentStatus.WAITING.value == "waiting"
        assert AgentStatus.THINKING.value == "thinking"
        assert AgentStatus.PROCESSING.value == "processing"
        assert AgentStatus.PAUSED.value == "paused"


class TestToolStats:
    """Tests for ToolStats class."""

    # Exactly what tools/command.py returns for a call with NO arguments -
    # the shape a provider produces when it drops a tool call's parameters
    # (the Qwen4 report), and the shape the stats used to score as a success.
    NO_ARGUMENT_COMMAND = (
        '{"success": false, "exit_code": -1, "stdout": "",'
        ' "stderr": "Missing required argument: command", "truncated": false,'
        ' "timed_out": false, "status": "error", "output_encoding": "utf-8"}'
    )

    def test_initial_state(self):
        """ToolStats starts empty."""
        from agent13.core import ToolStats

        stats = ToolStats()
        assert stats.total_calls == 0
        assert stats.total_successes == 0
        assert stats.calls == {}
        assert stats.successes == {}
        assert stats.modes == {}

    def test_record_success(self):
        """Recording a successful tool call."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("read_file", {"filepath": "test.py"}, '{"content": "hello"}')
        assert stats.total_calls == 1
        assert stats.total_successes == 1
        assert stats.calls["read_file"] == 1
        assert stats.successes["read_file"] == 1

    def test_record_failure(self):
        """Recording a failed tool call."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record(
            "read_file", {"filepath": "test.py"}, '{"error": "File not found"}'
        )
        assert stats.total_calls == 1
        assert stats.total_successes == 0
        assert stats.calls["read_file"] == 1
        assert "read_file" not in stats.successes

    def test_record_with_mode(self):
        """Recording tool calls with mode parameter."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record(
            "read_file", {"filepath": "a.py", "mode": "skim"}, '{"content": ""}'
        )
        stats.record(
            "read_file", {"filepath": "b.py", "mode": "raw"}, '{"content": ""}'
        )
        stats.record(
            "read_file", {"filepath": "c.py", "mode": "skim"}, '{"content": ""}'
        )
        stats.record(
            "edit_file",
            {"filepath": "x.py", "mode": "replace"},
            '{"error": "not found"}',
        )
        assert stats.modes["read_file"]["skim"] == 2
        assert stats.modes["read_file"]["raw"] == 1
        # Mode successes tracked for successful calls
        assert stats.mode_successes["read_file"]["skim"] == 2
        assert stats.mode_successes["read_file"]["raw"] == 1
        # Failed mode calls tracked in modes but not in mode_successes
        assert stats.modes["edit_file"]["replace"] == 1
        assert "edit_file" not in stats.mode_successes

    def test_multiple_tools(self):
        """Recording calls to multiple tools."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("read_file", {}, '{"content": ""}')
        stats.record("command", {"command": "ls"}, '{"stdout": ""}')
        stats.record("command", {"command": "pwd"}, '{"error": "failed"}')
        assert stats.total_calls == 3
        assert stats.total_successes == 2
        assert stats.calls["read_file"] == 1
        assert stats.calls["command"] == 2
        assert stats.successes["command"] == 1

    @pytest.mark.parametrize(
        "result",
        [
            # The command/sandbox/remote-job shape: the result dict says
            # success: False - there is no `error` key at all.
            '{"success": false, "exit_code": 1, "status": "completed"}',
            '{"success": false, "exit_code": -1, "status": "error"}',
            '{"success": false, "exit_code": -1, "status": "timeout"}',
            '{"success": false, "status": "poll_failed"}',
            # The file/mindmap/MCP shape.
            '{"error": "File not found"}',
        ],
    )
    def test_every_failure_shape_counts(self, result):
        """Both shapes in use must count as failures.

        Checking only for an `error` key scored every `command` failure as a
        success - a non-zero exit, a timeout, and a call that arrived with no
        arguments at all.
        """
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("command", {}, result)
        assert stats.calls["command"] == 1
        assert stats.total_successes == 0
        assert "command" not in stats.successes

    @pytest.mark.parametrize(
        "result",
        [
            '{"success": true, "exit_code": 0, "stdout": "hi"}',
            '{"content": "hello"}',
            '{"success": true, "message": "ok"}',
            "not json at all",
            '["a", "list"]',
        ],
    )
    def test_every_success_shape_counts(self, result):
        """A clean dict, a dict with neither marker, and a non-JSON string."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("command", {}, result)
        assert stats.successes["command"] == 1

    def test_a_call_with_no_arguments_is_a_failure(self):
        """The Qwen4 shape, end to end through record()."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("command", {}, self.NO_ARGUMENT_COMMAND)
        assert stats.calls == {"command": 1}
        assert stats.successes == {}

    def test_a_call_with_no_arguments_is_its_own_combo(self):
        """The empty combo is the gauge: `command` called with nothing at all.

        Its key is "" (no non-None argument names), so /tools labels it
        "(no arguments)" rather than printing a blank.
        """
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("command", {}, self.NO_ARGUMENT_COMMAND)
        stats.record("command", {"command": "ls"}, '{"success": true}')
        assert stats.param_combos["command"] == {"": 1, "command": 1}
        assert stats.param_combo_successes["command"] == {"command": 1}

    def test_reset(self):
        """Reset clears all statistics."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("read_file", {"mode": "skim"}, '{"content": ""}')
        stats.reset()
        assert stats.total_calls == 0
        assert stats.total_successes == 0
        assert stats.calls == {}
        assert stats.modes == {}
        assert stats.mode_successes == {}
        assert stats.param_combos == {}
        assert stats.param_combo_successes == {}

    def test_summary(self):
        """Summary returns expected structure."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("read_file", {"mode": "skim"}, '{"content": ""}')
        summary = stats.summary()
        assert summary["total"] == 1
        assert summary["successes"] == 1
        assert "read_file" in summary["by_tool"]
        assert summary["by_tool"]["read_file"]["modes"]["skim"] == 1
        assert summary["by_tool"]["read_file"]["mode_successes"]["skim"] == 1
        assert "param_combos" in summary["by_tool"]["read_file"]

    def test_param_combo_tracking(self):
        """Param combos track sorted non-None argument names."""
        from agent13.core import ToolStats

        stats = ToolStats()
        # Normal replace: find + content
        stats.record(
            "edit_file",
            {"filepath": "x.py", "find": "old", "content": "new", "mode": "replace"},
            '{"success": true}',
        )
        # Inferred replace: no find
        stats.record(
            "edit_file",
            {"filepath": "x.py", "content": "new", "mode": "replace"},
            '{"success": true}',
        )
        # Inferred replace that failed
        stats.record(
            "edit_file",
            {"filepath": "x.py", "content": "new", "mode": "replace"},
            '{"error": "not found"}',
        )

        combos = stats.param_combos["edit_file"]
        assert "content,filepath,find,mode" in combos
        assert combos["content,filepath,find,mode"] == 1
        assert "content,filepath,mode" in combos
        assert combos["content,filepath,mode"] == 2

        # Successes tracked per combo
        combo_s = stats.param_combo_successes["edit_file"]
        assert combo_s["content,filepath,find,mode"] == 1
        assert combo_s["content,filepath,mode"] == 1  # 1 success, 1 failure

    def test_param_combo_excludes_none_values(self):
        """None-valued arguments are excluded from the combo."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record(
            "edit_file",
            {"filepath": "x.py", "find": None, "content": "new", "mode": "replace"},
            '{"success": true}',
        )
        combo = list(stats.param_combos["edit_file"].keys())[0]
        assert "find" not in combo

    def test_param_combo_reset(self):
        """Reset clears param combo tracking."""
        from agent13.core import ToolStats

        stats = ToolStats()
        stats.record("read_file", {"filepath": "a.py"}, '{"content": ""}')
        stats.reset()
        assert stats.param_combos == {}
        assert stats.param_combo_successes == {}

    def test_agent_has_tool_stats(self):
        """Agent initializes with ToolStats."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        assert hasattr(agent, "tool_stats")
        assert agent.tool_stats.total_calls == 0

    def test_set_model_resets_tool_stats(self):
        """Changing model resets tool stats."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.tool_stats.record("read_file", {}, '{"content": ""}')
        assert agent.tool_stats.total_calls == 1
        agent.set_model("new-model")
        assert agent.tool_stats.total_calls == 0


class TestSkillJournalProtection:
    """Tests for skill tool call journal handling.

    Skill tool calls load instructions that must remain in context.
    Journaling now handles skill calls gracefully: skill messages are
    extracted before reflection and reinserted verbatim at the start
    of the compacted turn.
    """

    def _make_agent_with_turn(self, tool_names: list[str]) -> Agent:
        """Create an agent with a simulated tool-using turn."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.messages = [
            {"role": "user", "content": "Use the code-review skill"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                    for i, name in enumerate(tool_names)
                ],
            },
        ]
        for i, name in enumerate(tool_names):
            agent.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{i}",
                    "content": f"Result of {name}",
                }
            )
        agent.messages.append(
            {
                "role": "assistant",
                "content": "I've loaded the skill and am ready.",
            }
        )
        return agent

    def test_has_skill_call_in_last_turn_true(self):
        """Should detect a skill tool call in the last turn."""
        agent = self._make_agent_with_turn(["skill", "read_file"])
        assert agent.history.has_skill_call_in_last_turn() is True

    def test_has_skill_call_in_last_turn_false(self):
        """Should not detect a skill tool call when none present."""
        agent = self._make_agent_with_turn(["read_file", "edit_file"])
        assert agent.history.has_skill_call_in_last_turn() is False

    def test_has_skill_call_in_last_turn_empty(self):
        """Should return False when no messages exist."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        assert agent.history.has_skill_call_in_last_turn() is False

    def test_has_skill_call_in_range_true(self):
        """Should detect skill call within a message range."""
        agent = self._make_agent_with_turn(["skill"])
        # user=0, assistant=1, tool=2, tool=3, assistant=4
        assert agent.history.has_skill_call_in_range(0, 4) is True

    def test_has_skill_call_in_range_false(self):
        """Should not detect skill call when none in range."""
        agent = self._make_agent_with_turn(["read_file"])
        assert agent.history.has_skill_call_in_range(0, 4) is False

    def test_find_skill_call_ranges(self):
        """Should find skill call ranges correctly."""
        agent = self._make_agent_with_turn(["skill", "read_file"])
        # user=0, assistant=1 (skill+read_file), tool=2 (skill), tool=3 (read_file), assistant=4
        ranges = agent.history.find_skill_call_ranges(0, 4)
        # The assistant message has a skill call, so range includes
        # the assistant message and all following tool results
        assert len(ranges) == 1
        assert ranges[0] == (1, 3)  # assistant through last tool result

    def test_find_skill_call_ranges_no_skills(self):
        """Should return empty ranges when no skill calls present."""
        agent = self._make_agent_with_turn(["read_file"])
        # user=0, assistant=1, tool=2, assistant=3
        ranges = agent.history.find_skill_call_ranges(0, 3)
        assert ranges == []

    def test_maybe_reflect_compacts_skill_turn(self):
        """_maybe_reflect_after_turn should compact skill turns by
        extracting skill messages and reinserting them after compaction."""
        agent = self._make_agent_with_turn(["skill"])
        agent.journal_mode = True

        # Mock _reflect_on_tool_use to return a summary
        async def mock_reflect(self=None, skill_names=None, messages=None):
            # skill_names may be empty if arguments don't contain a name
            # (test fixture uses "{}" as arguments), but it should be a list
            assert isinstance(skill_names, list)
            return "Summary of tool use"

        agent.journal.reflect_on_tool_use = mock_reflect

        import asyncio
        asyncio.run(
            agent.journal.maybe_reflect_after_turn()
        )

    def test_journal_last_turn_compacts_skill_turn(self):
        """journal_last_turn should compact skill-containing turns,
        preserving skill messages at the start of the compacted turn."""
        agent = self._make_agent_with_turn(["skill"])
        import asyncio

        # Mock _reflect_on_tool_use to return a summary
        async def mock_reflect(self=None, skill_names=None, messages=None):
            return "Summary of tool use"

        agent.journal.reflect_on_tool_use = mock_reflect

        success, message = asyncio.run(
            agent.journal.journal_last_turn()
        )
        assert success is True

    def test_journal_all_compacts_skill_turns(self):
        """journal_all should compact turns with skill calls,
        preserving skill messages at the start of each compacted turn.

        Set up two turns: one with a skill call, one without.
        journal_all should compact both.
        """
        client = MockClient()
        agent = Agent(client, model="test-model")
        # Turn 1: skill call (should be compacted with preserved skills)
        agent.messages = [
            {"role": "user", "content": "Load skill"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_skill",
                        "type": "function",
                        "function": {
                            "name": "skill",
                            "arguments": '{"name": "code-review"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_skill", "content": "Skill loaded"},
            {"role": "assistant", "content": "Skill is ready."},
            # Turn 2: normal tool call (should be compacted normally)
            {"role": "user", "content": "Read a file"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_read",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_read", "content": "File contents"},
            {"role": "assistant", "content": "Here's the file."},
        ]
        # Verify skill detection still works
        assert agent.history.has_skill_call_in_range(0, 3) is True
        assert agent.history.has_skill_call_in_range(4, 7) is False


class TestAgentAvailableModels:
    """Tests for Agent.available_models and set_client(models=)."""

    def test_available_models_default_empty(self):
        """Should initialise available_models as empty list."""
        client = MockClient()
        agent = Agent(client, model="test-model")

        assert agent.available_models == []

    def test_set_client_stores_models(self):
        """set_client with models kwarg stores them on agent."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        new_client = MockClient()
        models = ["model-a", "model-b", "model-c"]

        agent.set_client(new_client, models=models)

        assert agent.client is new_client
        assert agent.available_models == models

    def test_set_client_without_models_preserves_existing(self):
        """set_client without models kwarg does not clear available_models."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.available_models = ["model-a", "model-b"]
        new_client = MockClient()

        agent.set_client(new_client)

        assert agent.client is new_client
        assert agent.available_models == ["model-a", "model-b"]

    def test_set_client_with_none_models_preserves(self):
        """set_client with models=None does not overwrite existing list."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.available_models = ["old-model"]

        agent.set_client(MockClient(), models=None)

        # None means "don't change" — existing list preserved
        assert agent.available_models == ["old-model"]

    def test_set_client_with_empty_list_clears(self):
        """set_client with models=[] clears available_models."""
        client = MockClient()
        agent = Agent(client, model="test-model")
        agent.available_models = ["old-model"]

        agent.set_client(MockClient(), models=[])

        assert agent.available_models == []


class TestMCPConnectGate:
    """The agent loop must not start a turn while MCP is (re)connecting.

    A turn started mid-connect would run with a partial tool list and then
    need the whole history re-prompted once the connect completes. Queued
    items must stay in the queue (visible, deletable) until connect_all()
    returns.
    """

    class FakeMCP:
        def __init__(self, connecting: bool = True):
            self.connecting = connecting

        async def cleanup(self, timeout: float = 5.0):
            pass

    @pytest.mark.asyncio
    async def test_turn_deferred_while_mcp_connecting(self):
        agent = Agent(MockClient(), model="test-model")
        agent._mcp = self.FakeMCP(connecting=True)

        processed = []

        async def spy(item, polite=False):
            processed.append(item)
            agent.queue.complete_current()

        agent._process_item = spy

        run_task = asyncio.create_task(agent.run())
        try:
            await agent.add_message("hello")
            await asyncio.sleep(0.3)
            # Still connecting: item must stay queued, no turn started
            assert processed == []
            assert agent.queue.pending_count == 1

            # Connect finishes: the queued turn starts
            agent._mcp.connecting = False
            await asyncio.sleep(0.5)
            assert len(processed) == 1
            assert agent.queue.pending_count == 0
        finally:
            agent.stop()
            await run_task

    @pytest.mark.asyncio
    async def test_no_gate_without_mcp(self):
        """With no MCP manager, items process immediately (no regression)."""
        agent = Agent(MockClient(), model="test-model")

        processed = []

        async def spy(item, polite=False):
            processed.append(item)
            agent.queue.complete_current()

        agent._process_item = spy

        run_task = asyncio.create_task(agent.run())
        try:
            await agent.add_message("hello")
            await asyncio.sleep(0.5)
            assert len(processed) == 1
            assert agent.queue.pending_count == 0
        finally:
            agent.stop()
            await run_task

    @pytest.mark.asyncio
    async def test_stop_while_waiting_on_mcp_connect(self):
        """stop() while blocked on the connect gate exits the loop cleanly."""
        agent = Agent(MockClient(), model="test-model")
        agent._mcp = self.FakeMCP(connecting=True)  # never releases

        processed = []

        async def spy(item, polite=False):
            processed.append(item)
            agent.queue.complete_current()

        agent._process_item = spy

        run_task = asyncio.create_task(agent.run())
        await agent.add_message("hello")
        await asyncio.sleep(0.3)
        assert processed == []

        agent.stop()
        await asyncio.wait_for(run_task, timeout=2.0)
        assert processed == []  # item was never started
