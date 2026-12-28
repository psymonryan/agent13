"""Unit tests for the status bar renderer (agent13/status_bar.py).

Pure snapshots, no TUI: the review #4 decomposition made every segment a
function of a StatusSnapshot, so the bar's formatting is testable without
mounting widgets. These pin each segment's on/off behaviour and the
assembly order of the right side.
"""

from agent13.status_bar import (
    StatusSnapshot,
    format_tokens,
    render_bar,
    render_left,
    render_right,
    seg_ctx,
    seg_elapsed,
    seg_mcp,
    seg_jnl,
    seg_pol,
    seg_rsn,
    seg_tools,
    seg_trn,
    seg_tps,
    spinner_char,
    status_text,
)


def snap(**overrides) -> StatusSnapshot:
    base = dict(
        spinner_speed="off",
        processing=False,
        agent_status="idle",
        model_display="prov/model",
    )
    base.update(overrides)
    return StatusSnapshot(**base)


class TestFormatTokens:
    def test_under_thousand(self):
        assert format_tokens(999) == "999"

    def test_k_suffix(self):
        assert format_tokens(1000) == "1.0k"
        assert format_tokens(1500) == "1.5k"


class TestSpinner:
    FRAMES = ("⠋", "⠙", "⠹")

    def test_off_speed_static_when_processing(self):
        assert spinner_char(snap(spinner_speed="off", processing=True)) == "..."

    def test_off_speed_idle_is_empty(self):
        assert spinner_char(snap(spinner_speed="off")) == ""

    def test_frame_while_processing(self):
        s = snap(spinner_speed="fast", processing=True, spinner_frames=TestSpinner.FRAMES, spinner_index=1)
        assert spinner_char(s) == "⠙"

    def test_no_frame_during_polite_wait(self):
        s = snap(
            spinner_speed="fast",
            processing=True,
            spinner_frames=TestSpinner.FRAMES,
            polite_wait_elapsed=2.0,
        )
        assert spinner_char(s) == ""

    def test_frame_while_pausing(self):
        s = snap(spinner_speed="fast", is_pausing=True, spinner_frames=TestSpinner.FRAMES, spinner_index=0)
        assert spinner_char(s) == "⠋"

    def test_idle_with_frames_is_empty(self):
        s = snap(spinner_speed="fast", spinner_frames=TestSpinner.FRAMES)
        assert spinner_char(s) == ""


class TestStatusText:
    def test_chain_order(self):
        assert status_text(snap(is_pausing=True, is_paused=True)) == "pausing"
        assert status_text(snap(agent_stopped=True, is_paused=True)) == "stopped"
        assert status_text(snap(is_paused=True, agent_status="thinking")) == "paused"
        assert status_text(snap(agent_status="thinking")) == "thinking"

    def test_polite_overlay_wins(self):
        s = snap(is_pausing=True, polite_wait_elapsed=5.7)
        assert status_text(s) == "wait: 5s"


class TestRenderLeft:
    def test_minimal(self):
        assert render_left(snap()) == "idle | prov/model"

    def test_spinner_focus_and_queue(self):
        s = snap(
            spinner_speed="off",
            processing=True,
            agent_status="thinking",
            focus_name="edmac",
            queue_pending=2,
        )
        assert render_left(s) == "... thinking | prov/model | focus: edmac | Queue: 2"

    def test_polite_wait_counts_the_blocked_item(self):
        s = snap(polite_wait_elapsed=1.0, queue_pending=0, queue_current_present=True)
        assert render_left(s) == "wait: 1s | prov/model | Queue: 1"


class TestSegElapsed:
    def test_goal_window_wins_and_shows_time_left(self):
        s = snap(goal_active=True, goal_remaining=3723, task_clock_has_value=True, task_clock_elapsed=99)
        assert seg_elapsed(s) == "grn: -1:02 | "

    def test_dur_when_no_window(self):
        s = snap(task_clock_has_value=True, task_clock_elapsed=3723)
        assert seg_elapsed(s) == "dur: 1:02 | "

    def test_empty_when_neither(self):
        assert seg_elapsed(snap()) == ""


class TestSegCtx:
    def test_grounded_count(self):
        assert seg_ctx(snap(prompt_tokens=1500)) == "Ctx: 1.5k"

    def test_estimate_gets_tilde(self):
        s = snap(context_is_estimated=True, estimated_context=1500)
        assert seg_ctx(s) == "Ctx: ~1.5k"

    def test_alert_style_from_the_displayed_number(self):
        s = snap(
            prompt_tokens=176_000,
            auto_context_threshold=220_000,
            ctx_warn_fg="yellow",
        )
        assert seg_ctx(s) == "[yellow]Ctx: 176.0k[/]"

    def test_disabled_threshold_no_style(self):
        s = snap(prompt_tokens=176_000, auto_context_threshold=0, ctx_warn_fg="yellow")
        assert seg_ctx(s) == "Ctx: 176.0k"


class TestSmallSegments:
    def test_trn_hidden_until_nonzero(self):
        assert seg_trn(snap()) == ""
        assert seg_trn(snap(chain_total=2, chain_used=1, turn_count=5)) == " | trn: 2:1:5"

    def test_mcp_and_jnl(self):
        assert seg_mcp(snap()) == ""
        assert seg_mcp(snap(mcp_connected=True)) == " | mcp: on"
        assert seg_jnl(snap()) == ""
        assert seg_jnl(snap(journal_mode=True)) == " | jnl: on"

    def test_mcp_connecting_has_no_segment(self):
        """The right side never shows a connecting state (removed 2026-12-23:
        the eye reads the LEFT word, the segment was invisible in practice -
        video evidence). Connecting lives in status_text, pinned below."""
        assert seg_mcp(snap(mcp_connecting=True)) == ""
        # A reload while some servers are connected still shows 'on' -
        # connecting no longer has a right-side presence at all.
        assert seg_mcp(snap(mcp_connecting=True, mcp_connected=True)) == " | mcp: on"

    def test_status_text_shows_mcp_while_connecting(self):
        """The run loop gates turns while connect_all is in flight, so the
        agent is NOT idle - the left word says 'mcp..' (dots = in progress;
        user decision 2026-12-23, replacing the removed right-side
        segment)."""
        assert status_text(snap(mcp_connecting=True)) == "mcp.."

    def test_status_text_connecting_does_not_override_processing(self):
        """A mid-turn reload connects in the background; the turn is real,
        so the word stays 'processing'."""
        s = snap(mcp_connecting=True, processing=True, agent_status="processing")
        assert status_text(s) == "processing"

    def test_status_text_pause_and_stop_beat_connecting(self):
        assert status_text(snap(mcp_connecting=True, is_pausing=True)) == "pausing"
        assert status_text(snap(mcp_connecting=True, is_paused=True)) == "paused"
        assert status_text(snap(mcp_connecting=True, agent_stopped=True)) == "stopped"

    def test_pol(self):
        assert seg_pol(snap()) == ""
        assert seg_pol(snap(polite_interval=30)) == " | pol: 30"

    def test_rsn_hidden_when_off(self):
        assert seg_rsn(snap()) == ""
        assert seg_rsn(snap(reasoning_effort_level="high")) == " | rsn: high"

    def test_tools_devel_only(self):
        assert seg_tools(snap(tools_successes=3, tools_calls=4)) == ""
        assert seg_tools(snap(devel_mode=True, tools_successes=3, tools_calls=4)) == " | Tools: 3/4"
        assert seg_tools(snap(devel_mode=True, tools_calls=0)) == ""

    def test_tps_valid_range_only(self):
        assert seg_tps(snap(last_tps=12.34)) == " | tps: 12.3"
        assert seg_tps(snap(last_tps=0)) == ""
        # An absurd value renders NOTHING here - the anomaly log is the
        # TUI's side effect, not the renderer's.
        assert seg_tps(snap(last_tps=600)) == ""


class TestAssembly:
    def test_right_side_order(self):
        s = snap(
            goal_active=True,
            goal_remaining=3723,
            context_is_estimated=True,
            estimated_context=150_000,
            chain_total=2,
            chain_used=1,
            turn_count=5,
            mcp_connected=True,
            journal_mode=True,
            polite_interval=30,
            reasoning_effort_level="high",
            devel_mode=True,
            tools_successes=3,
            tools_calls=4,
            last_tps=12.34,
        )
        assert render_right(s) == (
            "grn: -1:02 | Ctx: ~150.0k | trn: 2:1:5 | mcp: on | jnl: on | "
            "pol: 30 | rsn: high | Tools: 3/4 | tps: 12.3"
        )

    def test_render_bar_returns_both_sides(self):
        left, right = render_bar(snap())
        assert left == "idle | prov/model"
        assert right == "Ctx: 0"
