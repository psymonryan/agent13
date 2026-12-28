"""Status bar rendering - pure functions over one snapshot.

The TUI's status bar was a ~187-line inline method that read ~20
reactives/attributes directly, fired two side effects on EVERY repaint
(the `_grn_shown` flag and the TPS sanity log - 10x/s while the spinner
ticks) and had no testable seam short of a mounted TUI. This module is
the review #4 deepening (2026-12-15): the rendering half of the bar.

`StatusSnapshot` is gathered ONCE per repaint by the TUI - the only place
that knows the Agent's shape for the bar, mirroring `StatusSource` in
agent13/status.py - and `render_bar` returns the (left, right) strings.
No I/O, no widgets, NO side effects: the TUI owns the two side effects
(the goal-countdown repaint flag and the TPS anomaly log) and the two
Static.update calls. The re-entrancy guard and the watcher/timer triggers
are unchanged: the snapshot still READS reactives, so the guard still
matters.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent13 import goal as goal_rules
from agent13.status import ctx_alert_style


@dataclass
class StatusSnapshot:
    """Everything the bar renders, gathered once per repaint."""

    # --- left: spinner + status text + model + focus + queue ---
    spinner_speed: str = "off"
    spinner_frames: tuple[str, ...] = ()
    spinner_index: int = 0
    processing: bool = False
    is_pausing: bool = False
    is_paused: bool = False
    agent_stopped: bool = False
    agent_status: str = ""
    polite_wait_elapsed: float | None = None
    model_display: str = ""
    focus_name: str = ""
    queue_pending: int = 0
    queue_current_present: bool = False

    # --- right: grn/dur, Ctx, trn, mcp, jnl, pol, rsn, Tools, tps ---
    goal_active: bool = False
    goal_remaining: float = 0.0
    task_clock_has_value: bool = False
    task_clock_elapsed: float = 0.0
    context_is_estimated: bool = False
    estimated_context: int = 0
    prompt_tokens: int = 0
    auto_context_threshold: int = 0
    ctx_warn_fg: str = ""
    ctx_warn_bg: str = ""
    ctx_crit_fg: str = ""
    ctx_crit_bg: str = ""
    chain_total: int = 0
    chain_used: int = 0
    turn_count: int = 0
    mcp_connected: bool = False
    mcp_connecting: bool = False  # connect_all in flight (startup or reload)
    journal_mode: bool = False
    polite_interval: int | None = None
    devel_mode: bool = False
    tools_successes: int = 0
    tools_calls: int = 0
    last_tps: float = 0.0
    reasoning_effort_level: str = "off"


def format_tokens(n: int) -> str:
    """Token count with a k suffix for thousands."""
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def spinner_char(snap: StatusSnapshot) -> str:
    """The spinner character: static "..." when the speed is off but
    processing, a frame while processing (never during a polite wait),
    a frame while pausing, nothing otherwise."""
    if snap.spinner_speed == "off":
        return "..." if snap.processing else ""
    frames = snap.spinner_frames
    if not frames:
        return ""
    if snap.is_pausing:
        return frames[snap.spinner_index % len(frames)]
    if snap.processing and snap.polite_wait_elapsed is None:
        return frames[snap.spinner_index % len(frames)]
    return ""


def status_text(snap: StatusSnapshot) -> str:
    """The left side's status word. The polite-wait overlay WINS: while
    waiting for the shared lock, the wait is what the user needs to see."""
    if snap.is_pausing:
        text = "pausing"
    elif snap.agent_stopped:
        text = "stopped"
    elif snap.is_paused:
        text = "paused"
    elif snap.mcp_connecting and not snap.processing:
        # The run loop gates turns while connect_all is in flight, so the
        # agent ISN'T idle - the left word is what the eye reads, and
        # "idle" there was the whole complaint (video, 2026-12-23). A
        # mid-turn reload keeps showing "processing": the turn is real.
        text = "mcp.."
    else:
        text = snap.agent_status
    if snap.polite_wait_elapsed is not None:
        text = f"wait: {int(snap.polite_wait_elapsed)}s"
    return text


def render_left(snap: StatusSnapshot) -> str:
    """`spinner status | model [focus] [Queue]`."""
    focus_info = f" | focus: {snap.focus_name}" if snap.focus_name else ""
    # When polite-waiting, the current item is dequeued but blocked on the
    # lock - it hasn't started processing. Count it so the user sees
    # "Queue: 1" (not 0) for their blocked message.
    queue_count = snap.queue_pending
    if snap.polite_wait_elapsed is not None and snap.queue_current_present:
        queue_count += 1
    queue_info = f" | Queue: {queue_count}" if queue_count > 0 else ""
    return (
        f"{spinner_char(snap)} {status_text(snap)} | "
        f"{snap.model_display}{focus_info}{queue_info}".strip()
    )


def seg_elapsed(snap: StatusSnapshot) -> str:
    """`grn: -H:MM` while a goal window is armed, else `dur: H:MM` once the
    task clock has a value, else "". The two answer different questions;
    pairing them as a fraction lied (see the old body's comment)."""
    if snap.goal_active:
        left = goal_rules.format_window(snap.goal_remaining)
        return f"grn: -{left} | "
    if snap.task_clock_has_value:
        elapsed = goal_rules.format_window(snap.task_clock_elapsed)
        return f"dur: {elapsed} | "
    return ""


def seg_ctx(snap: StatusSnapshot) -> str:
    """`Ctx: N` - the live estimate (with "~") while estimated, the grounded
    count otherwise. The alert style is derived from the SAME number the bar
    displays, so the colour can never contradict the digits."""
    if snap.context_is_estimated:
        total_str = f"~{format_tokens(snap.estimated_context)}"
    else:
        total_str = format_tokens(snap.prompt_tokens)
    ctx_str = f"Ctx: {total_str}"
    ctx_value = (
        snap.estimated_context if snap.context_is_estimated else snap.prompt_tokens
    )
    ctx_style = ctx_alert_style(
        ctx_value,
        snap.auto_context_threshold,
        snap.ctx_warn_fg,
        snap.ctx_warn_bg,
        snap.ctx_crit_fg,
        snap.ctx_crit_bg,
    )
    if ctx_style:
        ctx_str = f"[{ctx_style}]{ctx_str}[/]"
    return ctx_str


def seg_trn(snap: StatusSnapshot) -> str:
    """`trn: total:turn:turns` - hidden while both counters are zero
    (brand-new session)."""
    if snap.chain_used > 0 or snap.turn_count > 0:
        return f" | trn: {snap.chain_total}:{snap.chain_used}:{snap.turn_count}"
    return ""


def seg_mcp(snap: StatusSnapshot) -> str:
    return " | mcp: on" if snap.mcp_connected else ""


def seg_jnl(snap: StatusSnapshot) -> str:
    return " | jnl: on" if snap.journal_mode else ""


def seg_pol(snap: StatusSnapshot) -> str:
    if snap.polite_interval is None:
        return ""
    return f" | pol: {snap.polite_interval}"


def seg_rsn(snap: StatusSnapshot) -> str:
    # "off" is the default state and stays hidden, same convention as trn:.
    if snap.reasoning_effort_level == "off":
        return ""
    return f" | rsn: {snap.reasoning_effort_level}"


def seg_tools(snap: StatusSnapshot) -> str:
    # Devel mode only, and only once something has been called.
    if snap.devel_mode and snap.tools_calls > 0:
        return f" | Tools: {snap.tools_successes}/{snap.tools_calls}"
    return ""


def seg_tps(snap: StatusSnapshot) -> str:
    """Shown only in the valid range; an absurd value renders NOTHING here -
    the anomaly log is the TUI's side effect, not the renderer's."""
    if 0 < snap.last_tps <= 500:
        return f" | tps: {snap.last_tps:.1f}"
    return ""


def render_right(snap: StatusSnapshot) -> str:
    """dur/grn | Ctx | trn | mcp | jnl | pol | rsn | Tools | tps."""
    return (
        f"{seg_elapsed(snap)}{seg_ctx(snap)}{seg_trn(snap)}{seg_mcp(snap)}"
        f"{seg_jnl(snap)}{seg_pol(snap)}{seg_rsn(snap)}{seg_tools(snap)}"
        f"{seg_tps(snap)}".strip()
    )


def render_bar(snap: StatusSnapshot) -> tuple[str, str]:
    """The bar's two sides: (left, right)."""
    return render_left(snap), render_right(snap)
