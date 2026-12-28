"""One LLM turn: the request/stream loop, the tool loop, and the policies.

Extracted from Agent._llm_turn (856 lines) on 2026-12-13.  The turn needs the
agent - its messages, queue, polite lock, status and ~17 helpers - so it is
handed the agent rather than a slice of it; what the extraction buys is a home
for the turn and a place to put seams inside it.  Agent._llm_turn is a
forwarding adapter, kept because it is the seam tests drive and patch.

Import direction: core -> turn is LOCAL (inside the adapter, to avoid a
cycle); turn -> core is at module level.
"""

import asyncio
import json
import re
import time

from agent13.core import AgentStatus
from agent13.debug_log import (
    is_debug_enabled,
    log_assistant_response,
    log_error,
    log_queue_interrupt,
    log_tool_call,
    log_tool_result,
    log_tps_event,
)
from agent13.events import AgentEvent
from agent13.llm import (
    LLMError,
    append_assistant_message,
    categorize_error,
    detect_tool_calls_in_reasoning,
    is_transient_backend_error,
    is_unrecoverable_stream_error,
)
from tools import ToolResult


# Seconds of stream silence (no visible tokens, only keep-alive chunks) before
# core emits TOOL_CALL_PENDING. Providers that buffer whole tool calls (mlx-lm)
# send a keep-alive every ~10s while generating; 5s means the placeholder
# appears on the first keep-alive past the threshold. Normal responses start
# streaming content within ~1s of the role chunk, so they never trip this.
TOOL_CALL_PENDING_SILENCE = 5.0

# Max number of times to re-issue an LLM stream that came back empty
# (zero bytes). The first retry is the real fix: after a long pause the
# pooled HTTP connection has gone stale, and re-issuing on a fresh
# connection recovers. The extra attempt is insurance against a
# transient backend hiccup; more just delays surfacing the failure.
_MAX_EMPTY_STREAM_RETRIES = 2
# Delay before the second retry (the first is immediate - a fresh
# connection is the fix, there is nothing to wait for). Don't hammer a
# struggling backend.
_EMPTY_STREAM_RETRY_BACKOFF = 0.5

# Agent-level retries for a TRANSIENT backend refusal - a 5xx (llama-swap's
# memory ceiling), a dropped connection, a timeout, a rate limit. The SDK
# retries twice itself, but its backoff totals ~1-2s, which is far too short
# for a memory ceiling that clears only when another model unloads. Three
# attempts over about a minute, then the turn PARKS resumable: a refusal that
# persists must not be hammered all night, and must never be mistaken for a
# turn that completed (see is_transient_backend_error in llm.py).
_MAX_API_RETRIES = 3
_API_RETRY_BACKOFF = (5, 15, 45)

# Configuration constants
REASONING_TOOL_CALL_NOTIFICATION_DURATION = 30.0  # seconds


def _end_turn_requested(name: str, display_text) -> bool:
    """Does this tool result ask the turn to end here?

    Today only ask_user's CANCEL carries the marker (``end_turn: true``),
    and only for that tool - the name gate keeps a stray marker in some
    other tool's JSON from ending a turn. Detection parses the recorded
    result: the executor json-encodes dict results (the command tool's
    convention), so display_text is the encoded dict.
    """
    if name != "ask_user":
        return False
    try:
        parsed = (
            json.loads(display_text) if isinstance(display_text, str) else display_text
        )
    except (ValueError, TypeError):
        return False
    return isinstance(parsed, dict) and parsed.get("end_turn") is True


def _sanitize_json_args(tool_name: str, raw: str) -> str:
    """Validate and re-serialise tool call arguments for message history.

    Streaming may accumulate malformed JSON (truncated responses, bad escapes,
    unterminated strings).  Storing raw corrupts every subsequent API call —
    the backend re-parses the full message history and 500s on bad JSON.

    Round-trip through json.loads/dumps to guarantee valid JSON in storage.
    Falls back to '{}' on any parse failure so the message sequence is
    always API-safe, independent of tool execution error handling.
    """
    try:
        return json.dumps(json.loads(raw)) if raw else "{}"
    except (json.JSONDecodeError, TypeError):
        log_error(
            Exception("malformed tool call arguments"),
            {
                "context": "sanitize_json_args",
                "name": tool_name,
                "arguments": raw[:200] if raw else "",
            },
        )
        return "{}"


class Turn:
    """One turn of the agent loop.  See run()."""

    def __init__(
        self,
        agent,
        _polite_acquired: bool = False,
        reasoning_effort: str | None = None,
        model_override: str | None = None,
    ) -> None:
        """Set up one turn of the agent loop.

        Args:
            agent: The Agent whose turn this is - the turn reads its messages,
                queue, polite lock, status and helpers.
            _polite_acquired: Whether the polite lock was acquired by run().
                If True, the lock is released after each LLM stream (before
                tool execution) and re-acquired before the next stream. This
                frees the GPU for other agents during long-running tools.
            reasoning_effort: Optional reasoning_effort request parameter for
                USER turns. System turns (wrap-up, compaction, goal questions)
                omit it - their callers pass nothing and the default None
                sends no parameter.
            model_override: Optional model name for THIS turn's calls (a
                resolved `?` variant, eg "...:nothink"). None = agent.model.
                The variant carries its own template, so reasoning_effort is
                None whenever this is set.
        """
        self.agent = agent
        self._polite_acquired = _polite_acquired
        self._reasoning_effort = reasoning_effort
        self._model_override = model_override
        # Per-turn state.  On the instance, not in run()'s locals, because the
        # error handler asks "did THIS attempt emit anything?" AFTER an
        # exception - a local of the method that raised would be gone.  The
        # attempt loop resets content/reasoning/tool_calls per attempt; the
        # retry budget must survive a retry, so it is reset once, here.
        self.content = ""
        self.reasoning = ""
        self.tool_calls = None
        self.finish_reason: str | None = None
        self.started_tool_ids: set = set()
        self.api_retries = 0
        self._stream_error_retried = False

    async def run(self) -> None:
        """Execute one LLM turn (may include multiple tool call rounds).

        A turn continues until the LLM responds without tool calls.
        Uses streaming for all phases to capture reasoning tokens.
        """
        self.agent._jit_repair_loaded_turn()
        if is_debug_enabled():
            log_tps_event("agent_llm_turn_start", {"note": "Starting new LLM turn"})
        while self.agent._running:
            try:
                await self._acquire_polite_if_needed()

                await self._stream_with_retry()

                self._release_polite_if_held()

                # Handle tool calls if present
                if self.tool_calls:
                    if await self._run_tool_calls() == "break":
                        break
                    continue

                if await self._run_reasoning_tool_calls():
                    continue

                action = await self._degenerate_guard()
                if action == "continue":
                    continue
                if action == "break":
                    break

                await self._finalize()
                break

            except Exception as e:
                if await self._handle_stream_error(e):
                    continue
                break

    async def _acquire_polite_if_needed(self) -> None:
        """Take the shared provider lock before a stream, in polite mode.

        On the first iteration run() already acquired it, so is_held() is
        True and we skip; on later iterations (after tool execution) we
        re-acquire here.
        """
        if self._polite_acquired and self.agent.polite_lock is not None:
            if not self.agent.polite_lock.is_held():
                await self.agent._acquire_polite(resume_status=AgentStatus.WAITING)

    async def _stream_with_retry(self) -> None:
        """Issue the request and consume the stream, retrying what can be.

        Leaves the attempt in self.content / self.reasoning /
        self.tool_calls / self.finish_reason - on the instance, not in
        locals, so the error handler can still ask whether THIS attempt
        emitted anything after a raise.

        Empty-stream retry: after a long pause the pooled HTTP connection
        has gone stale (the server's keep-alive timeout elapsed while we
        were idle), so the stream can end with zero bytes.  For a streaming
        request that is indistinguishable from an empty completion - no
        exception is raised - so we detect \"nothing came back\" and
        re-issue on a fresh connection.
        """
        _empty_retries = 0
        while True:
            self.content = ""
            self.reasoning = ""
            self.tool_calls = None
            # Terminal finish_reason for this stream attempt (the
            # degeneration guard's cap-hit signal). Reset per retry:
            # a stale value from an empty-stream attempt must not
            # classify the next attempt's end.
            self.finish_reason = None
            # Tool-call ids we've already emitted TOOL_CALL_STARTED for, so
            # the early "name known" signal fires exactly once per tool call.
            self.started_tool_ids = set()
            # Silent-stream detection: providers that buffer whole tool
            # calls (e.g. mlx-lm) stream nothing visible while generating
            # them - only payload-less keep-alive chunks. Track the last
            # time a visible token arrived so a long silence can be
            # reported to the UI as "a tool call is likely being prepared".
            # None until the first chunk arrives: prompt-processing time
            # (request sent -> first chunk) is normal waiting, not silence.
            _last_visible_t: float | None = None
            _pending_emitted = False

            if is_debug_enabled():
                log_tps_event(
                    "agent_stream_start",
                    {"note": "Starting _stream_and_emit"},
                )

            # Track first tokens for status transitions
            _first_reasoning = True
            _first_content = True

            # Record context size at stream start so the safe point can
            # estimate the true current context (prompt_tokens alone is
            # stale - it predates the tool results added after this call).
            self.agent._context_gauge.record_stream_start(len(self.agent.messages))

            # Stream via _stream_and_emit which handles STREAM_START
            # and TOKEN_USAGE centrally (DRY).
            async for event_type, data in self.agent._stream_and_emit(
                self.agent.messages,
                source="assistant",
                reasoning_effort=self._reasoning_effort,
                model_override=self._model_override,
            ):
                if event_type == "content":
                    self.content += data
                    _last_visible_t = time.time()
                    # Visible tokens are flowing: re-arm the silent-stream
                    # signal. A placeholder shown during an earlier silence
                    # was a false alarm (slow start / pre-thinking gap),
                    # but a LATER silence in the same stream (e.g.
                    # thinking -> buffered tool call) must signal again.
                    _pending_emitted = False
                    # Transition to PROCESSING on first content token
                    if _first_content:
                        _first_content = False
                        await self.agent._set_status(AgentStatus.PROCESSING)
                    await self.agent.emit(
                        AgentEvent.ASSISTANT_TOKEN,
                        {
                            "text": data,
                        },
                    )
                elif event_type == "reasoning":
                    self.reasoning += data
                    _last_visible_t = time.time()
                    # Re-arm the silent-stream signal (same as content).
                    _pending_emitted = False
                    # Transition to THINKING on first reasoning token
                    if _first_reasoning and data.strip():
                        _first_reasoning = False
                        await self.agent._set_status(AgentStatus.THINKING)
                    await self.agent.emit(
                        AgentEvent.ASSISTANT_REASONING,
                        {
                            "text": data,
                        },
                    )
                elif event_type == "keepalive":
                    # Payload-less chunk: the stream is alive but the
                    # server is suppressing output. The first chunk only
                    # starts the clock (generation has begun); silence
                    # AFTER it means the model is almost certainly
                    # generating a (buffered) tool call - tell the UI so
                    # the user isn't left staring at nothing.
                    if _last_visible_t is None:
                        _last_visible_t = time.time()
                        continue
                    _silent_for = time.time() - _last_visible_t
                    if (
                        not _pending_emitted
                        and _silent_for > TOOL_CALL_PENDING_SILENCE
                    ):
                        _pending_emitted = True
                        if is_debug_enabled():
                            log_tps_event(
                                "agent_tool_call_pending",
                                {
                                    "silent_for": round(_silent_for, 1),
                                    "note": "stream alive, no visible tokens - "
                                    "provider likely buffering a tool call",
                                },
                            )
                        await self.agent.emit(AgentEvent.TOOL_CALL_PENDING, {})
                elif event_type == "tool_call":
                    # Early signal: the model has committed to a tool (name
                    # known) but its arguments are still streaming. Emit once
                    # per tool-call id so the UI can show the tool name
                    # immediately instead of waiting for the full argument
                    # stream to finish (which can be long — e.g. a big
                    # write_file whose file content IS the arguments).
                    tc_id = data.get("id")
                    if tc_id is not None and tc_id not in self.started_tool_ids:
                        self.started_tool_ids.add(tc_id)
                        # The name is now known - any TOOL_CALL_PENDING
                        # placeholder is superseded by the named widget.
                        _pending_emitted = True
                        if is_debug_enabled():
                            log_tps_event(
                                "agent_tool_call_started",
                                {
                                    "name": data.get("name", ""),
                                    "id": tc_id,
                                    "note": "name known, args still streaming",
                                },
                            )
                        await self.agent.emit(
                            AgentEvent.TOOL_CALL_STARTED,
                            {"name": data.get("name", ""), "id": tc_id},
                        )
                elif event_type == "tool_calls_complete":
                    self.tool_calls = data["tool_calls"]
                    # Transition to TOOLING state when tools are about to execute
                    await self.agent._set_status(AgentStatus.TOOLING)
                    if is_debug_enabled():
                        log_tps_event(
                            "agent_tool_calls_complete",
                            {
                                "tool_count": len(self.tool_calls),
                                "tool_names": [
                                    tc.get("name") for tc in self.tool_calls
                                ],
                            },
                        )
                elif event_type == "finish":
                    # Terminal finish_reason (from llm.py's
                    # choices-bearing terminal chunk - the usage-only
                    # chunk has empty choices). Missing = no signal;
                    # the guard stays conservative.
                    self.finish_reason = data.get("finish_reason")
            # Non-empty stream: break out of the retry loop.
            if self.content or self.reasoning or self.tool_calls is not None:
                break

            # Empty stream: stale pooled connection (or a genuinely
            # empty completion). Re-issue on a fresh connection.
            if _empty_retries < _MAX_EMPTY_STREAM_RETRIES and self.agent._running:
                _empty_retries += 1
                if is_debug_enabled():
                    log_tps_event(
                        "agent_empty_stream_retry",
                        {
                            "attempt": _empty_retries,
                            "note": "stream ended with zero bytes - "
                            "retrying on a fresh connection",
                        },
                    )
                await self.agent.emit(
                    AgentEvent.NOTIFICATION,
                    {
                        "message": (
                            "Empty response from the model - retrying "
                            "on a fresh connection"
                        ),
                        "level": "info",
                    },
                )
                await self.agent._close_llm_connections()
                # First retry is immediate (a fresh connection is
                # the fix); delay the second so we don't hammer a
                # struggling backend.
                if _empty_retries > 1:
                    await asyncio.sleep(_EMPTY_STREAM_RETRY_BACKOFF)
                continue

            # Retries exhausted: surface the empty response and
            # leave the turn recoverable via /resume (the history
            # may be dangling on a tool result).
            if is_debug_enabled():
                log_tps_event(
                    "agent_empty_stream_exhausted",
                    {
                        "retries": _empty_retries,
                        "note": "stream kept coming back empty - "
                        "turn paused, use /resume to retry",
                    },
                )
            retries_note = (
                f" after {_empty_retries} retries" if _empty_retries else ""
            )
            await self.agent.emit(
                AgentEvent.NOTIFICATION,
                {
                    "message": (
                        "The model returned an empty response"
                        f"{retries_note} - turn paused, "
                        "use /resume to retry"
                    ),
                    "level": "warning",
                },
            )
            self.agent.mark_incomplete_turn(True)
            break

    def _release_polite_if_held(self) -> None:
        """Give the lock back once the stream is done.

        The GPU is no longer needed - tool execution runs without the lock
        so other agents can use it.  With no tool calls the turn ends here
        and the lock is already free for the next agent.
        """
        if self._polite_acquired and self.agent.polite_lock is not None:
            if self.agent.polite_lock.is_held():
                self.agent.polite_lock.release()

    async def _run_tool_calls(self) -> str:
        """Run every tool call this round asked for.

        Returns "continue" for the next LLM round, or "break" when the
        mid-turn threshold check decided the turn stops here.
        """
        # A tool-calls round is a clean completion: it breaks the
        # consecutive-degenerate-ends streak (plan decision 3).
        self.agent._degenerate_streak = 0
        # Set when a tool asks the turn to end (ask_user cancel).
        end_turn = False
        # If a restart just happened, this is what it did first.
        # The parsed calls are in hand here, which is why the
        # probe hangs off this site.
        self.agent._probe_first_actions(self.tool_calls)
        if is_debug_enabled():
            log_tps_event(
                "agent_tool_calls_detected",
                {
                    "tool_count": len(self.tool_calls),
                    "content_length": len(self.content),
                    "reasoning_length": len(self.reasoning),
                    "note": "NO ASSISTANT_COMPLETE will be emitted - loop will continue",
                },
            )
        # Add assistant message with tool calls to history
        # Include reasoning for within-turn continuity
        # Sanitize tool call arguments before storage — streaming
        # may accumulate malformed JSON (truncated, bad escapes)
        # which poisons every subsequent API call with 500s.
        msg = {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": _sanitize_json_args(
                            tc["name"], tc["arguments"]
                        ),
                    },
                }
                for tc in self.tool_calls
            ],
        }
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        self.agent.messages.append(msg)

        # Execute each tool call
        # seq: 1-based number of the call within the current user
        # turn (continues across the turn's LLM iterations),
        # carried in the TOOL_CALL and TOOL_RESULT payloads so the
        # UIs can pair a result with its call when a batch's
        # results render after all its calls.
        for tc in self.tool_calls:
            self.agent._turn_tool_seq += 1
            seq = self.agent._turn_tool_seq
            # Check if stop requested - exit tool loop immediately
            if not self.agent._running:
                break

            # Note: we do NOT check for interrupts inside the tool
            # loop. All tools in the batch must complete before we
            # check for interrupts at a natural boundary (after all
            # tool results are in). This ensures API message validity
            # (all tool_calls must have matching tool results).
            #
            # Known limitation: if the user presses Escape during
            # tool execution, CancelledError propagates out of
            # _execute_tool_async() but the underlying thread (for
            # sync tools) or subprocess (for command tool) continues
            # running in the background. Python threads cannot be
            # killed. The tool result is discarded when the queue item
            # is completed, but side effects (file writes, subprocess
            # output) are not rolled back. Future fix: track
            # subprocess PIDs and SIGTERM on interrupt.

            name = tc["name"]
            args_str = tc["arguments"]

            # Parse arguments with better error handling
            try:
                arguments = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError as e:
                log_error(
                    e,
                    {
                        "context": "tool_args_parse",
                        "name": name,
                        "arguments": args_str[:200] if args_str else "",
                    },
                )
                # Use empty dict and let the tool handle missing args
                arguments = {}
            # Emit tool call BEFORE execution so UI can show it immediately
            log_tool_call(name, arguments)
            await self.agent.emit(
                AgentEvent.TOOL_CALL,
                {
                    "name": name,
                    "arguments": arguments,
                    "seq": seq,
                },
            )

            # Execute the tool
            result = await self.agent._execute_tool_async(name, arguments)

            # Extract display text (TUI/stats expect str, not ToolResult)
            display_text = (
                result.text if isinstance(result, ToolResult) else result
            )

            if _end_turn_requested(name, display_text):
                end_turn = True

            # Record tool statistics
            self.agent.tool_stats.record(name, arguments, display_text)

            # Emit result
            log_tool_result(name, display_text)
            await self.agent.emit(
                AgentEvent.TOOL_RESULT,
                {
                    "name": name,
                    "result": display_text,
                    "seq": seq,
                },
            )

            # Add tool result to messages (handles vision routing)
            tool_msg, extra_msgs = await self.agent._build_tool_result_content(
                result, name, tc["id"]
            )
            self.agent.messages.append(tool_msg)
            for msg in extra_msgs:
                self.agent.messages.append(msg)

        # A cancelled ask_user ENDS the turn here: the result is already
        # recorded above (history stays valid - every tool_call answered -
        # and a batch's remaining calls still ran), and another LLM round
        # would only spend tokens acknowledging a cancel the user just
        # performed (2026-12-23: cancel should go back to idle).
        if end_turn:
            log_tps_event(
                "agent_ask_user_cancelled",
                {"note": "turn ended by the user's cancel, no ack round"},
            )
            return "break"

        # Safe pause point - check if pause requested.
        # Mid-turn resume: the loop continues to the next LLM
        # call below, so report WAITING rather than IDLE.
        await self.agent._wait_if_paused(resume_status=AgentStatus.WAITING)

        # Check for interrupt messages at natural boundary
        # (after all tool results are in, before next LLM call)
        # Inject interrupt into current turn to preserve KV cache
        if self.agent.queue.has_interrupt:
            interrupt_items = self.agent.queue.pop_interrupt_items()

            # Log the interruption
            log_queue_interrupt(
                self.agent.queue.current.id if self.agent.queue.current else None
            )

            # Inject a fake assistant+user pair for each interrupt.
            # The fake assistant preserves the role sequence so the
            # LLM backend's LCP/KV-cache still sees a valid prefix
            # (assistant→user instead of bare user mid-turn).
            for item in interrupt_items:
                self.agent.messages.append(
                    {
                        "role": "assistant",
                        "content": "[Interrupted]",
                        "interrupt": True,
                    }
                )
                self.agent.messages.append(
                    {
                        "role": "user",
                        "content": item.text,
                        "interrupt": True,
                    }
                )
                # Notify UI that message was injected mid-turn
                await self.agent.emit(
                    AgentEvent.INTERRUPT_INJECTED,
                    {
                        "text": item.text,
                        "item_id": item.id,
                    },
                )

            # Stay in turn - continue to next LLM call with the
            # injected message in context. This preserves the KV
            # cache because reasoning tokens are not stripped.
            return "continue"

        # Refresh the model's clock at the same boundary. Not a
        # queue item: a queued nudge would become its own turn if
        # the agent went idle first, and it would race the steer
        # above for the last word before the LLM call.
        if self.agent._datetime_nudge_due():
            self.agent._inject_datetime_nudge()

        # Auto-context threshold check at safe point.
        # Use the estimated CURRENT context (prompt_tokens is stale
        # here - it predates the tool results just added). If over
        # the threshold, run the configured action (compact, or
        # report-and-compact) and either chain-restart or go idle;
        # action=none pauses so the user can intervene.
        estimated_context = self.agent._estimate_current_context_tokens()
        # Publish the live context estimate so the UI can show it
        # (with a "~") until the next LLM call reports the grounded
        # count via TOKEN_USAGE.
        await self.agent.emit(
            AgentEvent.CONTEXT_ESTIMATE,
            {"estimated_tokens": estimated_context},
        )
        if self.agent._should_check_threshold(estimated_context):
            action = await self.agent._handle_threshold_check(estimated_context)
            if action == "break":
                return "break"
            if action == "pause_wait":
                # Mid-turn resume: the loop continues to the next
                # LLM call, so report WAITING rather than IDLE.
                await self.agent._wait_if_paused(
                    resume_status=AgentStatus.WAITING
                )
                return "continue"

        # Continue loop for next LLM call
        if is_debug_enabled():
            log_tps_event(
                "agent_loop_continue",
                {
                    "note": "Continuing to next LLM call after tool execution",
                },
            )
        # Transition back to WAITING for next LLM call
        await self.agent._set_status(AgentStatus.WAITING)
        return "continue"

    async def _run_reasoning_tool_calls(self) -> bool:
        """Run tool calls the model wrote into its REASONING field.

        Gated by tool_calls_in_reasoning: `off` does not even scan,
        `notify` reports but never executes, and only the exact value
        `execute` strips them out of the reasoning text and runs them.
        True means they ran - the caller takes the next round; False
        means nothing ran and the caller falls through to the final
        answer path.
        """
        # Tool calls the model wrote into its REASONING field instead
        # of the standard tool_calls (the Qwen workaround). Gated,
        # because the heuristic can turn a model merely DISCUSSING a
        # tool into a real call - the misfire we caught executed
        # `command` with no arguments at all.
        #
        # EXECUTING is strictly opt-in: only the exact value
        # "execute" runs anything, so an unrecognised value can never
        # fall through to the dangerous end of the switch.
        #   off     - do not even scan
        #   notify  - say so, but never execute. Falls through as a
        #             normal stop: nothing ran, so there is no tool
        #             round to continue.
        #   execute - detect, strip and run them
        mode = self.agent.tool_calls_in_reasoning
        scanning = mode in ("notify", "execute")
        executing = mode == "execute"
        reasoning_tool_calls = (
            detect_tool_calls_in_reasoning(self.reasoning) if scanning else None
        )

        if reasoning_tool_calls and not executing:
            if is_debug_enabled():
                log_tps_event(
                    "agent_tool_calls_in_reasoning_detected",
                    {
                        "tool_count": len(reasoning_tool_calls),
                        "tool_names": [
                            tc.get("name") for tc in reasoning_tool_calls
                        ],
                        "mode": "notify",
                    },
                )
            names = ", ".join(str(tc.get("name")) for tc in reasoning_tool_calls)
            await self.agent.emit(
                AgentEvent.NOTIFICATION,
                {
                    "message": (
                        f"\u26a0\ufe0f  Tool calls in reasoning field: {names} "
                        "- NOT executing (/tool-calls-in-reasoning execute "
                        "to run them)"
                    ),
                    "duration": REASONING_TOOL_CALL_NOTIFICATION_DURATION,
                    "level": "warning",
                },
            )
            # Report only: leave it as a normal stop with no tool round.
            reasoning_tool_calls = None

        if reasoning_tool_calls:
            # Same streak reset as the structured tool-calls branch:
            # this is also a tool round (the Qwen workaround path).
            self.agent._degenerate_streak = 0
            # Tool calls detected in reasoning - handle them
            if is_debug_enabled():
                log_tps_event(
                    "agent_tool_calls_in_reasoning_detected",
                    {
                        "tool_count": len(reasoning_tool_calls),
                        "tool_names": [
                            tc.get("name") for tc in reasoning_tool_calls
                        ],
                    },
                )

            # Show notification about this issue
            notification_message = (
                "⚠️  Tool calls detected in reasoning field. "
                "This model sometimes places tool calls in reasoning instead of "
                "using the standard format. Executing detected tools."
            )
            await self.agent.emit(
                AgentEvent.NOTIFICATION,
                {
                    "message": notification_message,
                    "duration": REASONING_TOOL_CALL_NOTIFICATION_DURATION,
                    "level": "warning",
                },
            )

            # Clean reasoning content by removing tool call information
            # This prevents confusion in subsequent LLM calls
            clean_reasoning = self.reasoning
            for tc in reasoning_tool_calls:
                # Remove tool call patterns from reasoning
                # Remove common tool call patterns
                patterns = [
                    r"<tool_call>.*?</tool_call>",
                    r"<arg_key>.*?</arg_key>",
                    r"\"tool\":\s*\"[^\"]+\"",
                    r"\"function\":\s*\"[^\"]+\"",
                ]
                for pattern in patterns:
                    clean_reasoning = re.sub(
                        pattern,
                        "",
                        clean_reasoning,
                        flags=re.DOTALL | re.IGNORECASE,
                    )
            clean_reasoning = clean_reasoning.strip()

            # Add assistant message with cleaned reasoning and tool calls
            self.agent.messages.append(
                {
                    "role": "assistant",
                    "content": self.content,
                    "tool_calls": [
                        {
                            "id": f"tc_reasoning_{i}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"]),
                            },
                        }
                        for i, tc in enumerate(reasoning_tool_calls)
                    ],
                }
            )

            if clean_reasoning:
                # Notify about extracted reasoning instead of adding synthetic message
                await self.agent.emit(
                    AgentEvent.NOTIFICATION,
                    {
                        "message": f"Extracted reasoning from tool call: {clean_reasoning[:200]}{'...' if len(clean_reasoning) > 200 else ''}",
                        "duration": 10.0,
                        "level": "info",
                    },
                )

            # Transition to TOOLING state
            await self.agent._set_status(AgentStatus.TOOLING)

            # Execute each detected tool call (i stays for the
            # tc_reasoning_{i} ids; seq is the per-turn number)
            for i, tc in enumerate(reasoning_tool_calls):
                self.agent._turn_tool_seq += 1
                seq = self.agent._turn_tool_seq
                name = tc["name"]
                arguments = tc["arguments"]

                # Emit tool call event
                log_tool_call(name, arguments)
                await self.agent.emit(
                    AgentEvent.TOOL_CALL,
                    {
                        "name": name,
                        "arguments": arguments,
                        "seq": seq,
                    },
                )

                # Execute the tool
                result = await self.agent._execute_tool_async(name, arguments)

                # Extract display text (TUI/stats expect str, not ToolResult)
                display_text = (
                    result.text if isinstance(result, ToolResult) else result
                )

                # Record tool statistics
                self.agent.tool_stats.record(name, arguments, display_text)

                # Emit result
                log_tool_result(name, display_text)
                await self.agent.emit(
                    AgentEvent.TOOL_RESULT,
                    {
                        "name": name,
                        "result": display_text,
                        "seq": seq,
                    },
                )

                # Add tool result to messages (handles vision routing)
                tool_msg, extra_msgs = await self.agent._build_tool_result_content(
                    result, name, f"tc_reasoning_{i}"
                )
                self.agent.messages.append(tool_msg)
                for msg in extra_msgs:
                    self.agent.messages.append(msg)

            # Continue loop for next LLM call
            if is_debug_enabled():
                log_tps_event(
                    "agent_loop_continue",
                    {
                        "note": "Continuing after handling reasoning tool calls",
                    },
                )
            await self.agent._set_status(AgentStatus.WAITING)
            return True
        return False

    async def _degenerate_guard(self) -> str:
        """Keep going, give the turn up, or fall through to the final answer.

        The three answers are the original loop's three paths: a nudge
        continues the turn, a stop ends it here (no final append -
        _apply_degenerate_outcome already recorded the incomplete marker),
        and "none" means an ordinary stream end.
        """
        # Degeneration guard: classify the no-tool-calls stream end
        # (cap-hit or whitespace wall). "none" falls through to the
        # normal append below; "nudge"/"stop" hand the appends over
        # to _apply_degenerate_outcome (keep-or-drop + injected
        # nudge, or snapshot + incomplete marker) and its return
        # value drives the loop.
        decision = self.agent._classify_degenerate_end(
            self.content, self.reasoning, self.finish_reason
        )
        if decision != "none":
            keep_going = await self.agent._apply_degenerate_outcome(
                decision, self.content, self.reasoning, self.finish_reason
            )
            if keep_going:
                # Nudged: loop continues - the next LLM call rides
                # the warm KV prefix (partial + nudge in history).
                return "continue"
            # Stop: turn given up (the apply set the incomplete-turn
            # marker; /resume retries it from the history tail).
            return "break"
        return "none"

    async def _finalize(self) -> None:
        """Record the final answer: append it to history and announce it."""
        # No tool calls - add final response to history
        # Always include reasoning for within-turn continuity; stripping
        # happens between turns via _strip_reasoning_from_messages()
        # only when remove_reasoning is enabled.
        if self.content or self.reasoning:
            append_assistant_message(self.agent.messages, self.content, self.reasoning)
            log_assistant_response(self.content, self.reasoning if self.reasoning else None)
            if is_debug_enabled():
                log_tps_event(
                    "agent_assistant_complete",
                    {
                        "content_length": len(self.content),
                        "reasoning_length": len(self.reasoning) if self.reasoning else 0,
                        "note": "ASSISTANT_COMPLETE will be emitted",
                    },
                )
            await self.agent.emit(
                AgentEvent.ASSISTANT_COMPLETE,
                {
                    "text": self.content,
                    "reasoning": self.reasoning,
                },
            )

    async def _handle_stream_error(self, e: Exception) -> bool:
        """Categorise a failed attempt: retry it, or park and end the turn.

        True re-issues the same request (the caller continues the loop);
        False ends the turn (the caller breaks out).  A transient refusal
        is only retried while THIS attempt put nothing in front of the
        user - content already shown cannot be un-shown.
        """
        # Categorize the error for better user feedback
        llm_error = categorize_error(e) if not isinstance(e, LLMError) else e
        log_error(e, {"context": "llm_turn"})

        # Did THIS attempt put anything in front of the user? Content
        # already shown cannot be un-shown, so a re-issue would append
        # a second answer underneath a partial one. A started tool call
        # counts too: its widget is already in the chat.
        emitted = bool(
            self.content or self.reasoning or self.tool_calls or self.started_tool_ids
        )

        # A TRANSIENT refusal is retried, not turned into a normal turn
        # end. Re-entering the turn loop re-issues the SAME request
        # with the SAME history; tool execution lives after the stream
        # and is driven by the per-attempt `tool_calls`, so nothing
        # re-runs. Only safe while this attempt emitted nothing.
        if (
            not emitted
            and self.api_retries < _MAX_API_RETRIES
            and self.agent._running
            and is_transient_backend_error(e)
        ):
            self.api_retries += 1
            delay = _API_RETRY_BACKOFF[
                min(self.api_retries, len(_API_RETRY_BACKOFF)) - 1
            ]
            if is_debug_enabled():
                log_tps_event(
                    "agent_api_retry",
                    {
                        "attempt": self.api_retries,
                        "max": _MAX_API_RETRIES,
                        "error_type": llm_error.error_type,
                        "status": getattr(e, "status_code", None),
                        "delay": delay,
                    },
                )
            # Say so out loud: the wait can be 45s, and a session that
            # looks hung is what this whole change is about.
            await self.agent.emit(
                AgentEvent.NOTIFICATION,
                {
                    "message": (
                        f"Backend error ({llm_error.error_type}) - "
                        f"retrying in {delay}s "
                        f"(attempt {self.api_retries}/{_MAX_API_RETRIES})"
                    ),
                    "level": "warning",
                },
            )
            # Interruptible: ESC cancels the task, and /stop clears
            # _running, which the loop head then honours.
            await asyncio.sleep(delay)
            return True

        # A mid-stream TOOL-CALL failure with nothing delivered is re-issued
        # ONCE. The server forbids re-running calls it already delivered; with
        # nothing out there is a fresh generation, and the tool-call
        # corruption clears on a clean re-issue. One shot: a second failure
        # falls through to the park below instead of looping.
        if (
            not emitted
            and not self._stream_error_retried
            and self.agent._running
            and is_unrecoverable_stream_error(e)
        ):
            self._stream_error_retried = True
            if is_debug_enabled():
                log_tps_event(
                    "agent_stream_error_retried",
                    {
                        "error_type": llm_error.error_type,
                        "note": "tool-call failure, nothing delivered, one-shot retry",
                    },
                )
            await self.agent.emit(
                AgentEvent.NOTIFICATION,
                {
                    "message": (
                        f"Backend error ({llm_error.error_type}) - retrying once"
                    ),
                    "level": "warning",
                },
            )
            return True

        await self.agent.emit(
            AgentEvent.ERROR,
            {
                "message": str(llm_error),
                "error_type": llm_error.error_type,
                "exception": e,
            },
        )

        # PARK instead of ending the turn as if it had completed. Two
        # shapes land here: retries exhausted or output already
        # delivered (transient), and the SDK's mid-stream APIError,
        # which the backend says must not be replayed at all. This is
        # the empty-stream exhaustion path's shape, and it converges on
        # the same /resume machinery: the dangling user message stays
        # in history and the resume re-runs the turn from it.
        if is_transient_backend_error(e) or is_unrecoverable_stream_error(e):
            if is_debug_enabled():
                log_tps_event(
                    "agent_api_error_parked",
                    {
                        "error_type": llm_error.error_type,
                        "attempts": self.api_retries,
                        "emitted": emitted,
                        "note": "turn paused, use /resume to retry",
                    },
                )
            await self.agent.emit(
                AgentEvent.NOTIFICATION,
                {
                    "message": (
                        f"Backend error ({llm_error.error_type}) - "
                        "turn paused, use /resume to retry"
                    ),
                    "level": "warning",
                },
            )
            self.agent.mark_incomplete_turn(True)

        return False
