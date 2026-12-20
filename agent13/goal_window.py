"""The /grind goal window's state machine - stateful, I/O-free.

The pure decision RULES (what to ask, how to parse the answer, whether the
answer can progress) live in agent13/goal.py; the EFFECTS (queueing items,
history surgery, record reads, logging, emits) stay on the Agent. This
module owns the state - the deadline latch, the sticky goal text, the two
question flags, the question turn's token accounting, the last injected
item - and the transitions between them, so the flag machine is testable
without a live Agent.

Extracted from core.py's goal section on 2026-12-15 (review #3 deepening).
The Agent keeps thin forwarders - the private-named ones included, WITH
setters - because tests/test_goal.py drives the old seam directly
(`agent._goal_deadline = ...`) and persistence.py writes `agent._goal_text`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field as dc_field

from agent13 import goal as goal_rules
from agent13.prompts import AUTO_CONTEXT_CONTINUE_HINT


@dataclass
class ExpiredEvent:
    """What the Agent needs to log when an expired window is closed.

    The chain counter is NOT in it: that counter is owned by auto-context,
    so zeroing it is an Agent-side effect of the transition, made visible
    rather than hidden inside the window.
    """

    window_s: float
    had_goal_text: bool
    question_was_pending: bool


@dataclass
class AnswerDecision:
    """The outcome of the question->answer transition.

    ``action`` is one of ``"stop"`` (the answer says the user is needed;
    ``waiting`` lists what), ``"cancelled"`` (the window closed while the
    answer was being handled), or ``"continue"`` (``item`` is the text to
    queue, ``source`` says where it came from).
    """

    action: str
    waiting: list = dc_field(default_factory=list)
    item: str = ""
    source: str = ""
    step: str = ""
    parse_ok: bool = False
    carried_tools: bool = False


class GoalWindow:
    """State and transitions of one /grind window. No I/O, no queue."""

    def __init__(self) -> None:
        self._text = ""  # Sticky: only clear() empties it
        self._deadline = 0.0  # epoch; 0.0 = no window
        self._set_at = 0.0  # epoch; the window length is deadline - this
        # A question turn is in flight / its answer is unparsed. Persisted so
        # a restart cannot resurrect a cancelled question (load clears both).
        self._question_pending = False
        self._answer_pending = False
        # The question turn's token cost, accumulated while a question is in
        # flight so tps_goal_idle can report what the loop costs: prompt is
        # the MAX seen (the context size of the round-trip) and completion is
        # the SUM (everything generated, including a restart's continuation).
        self._question_tokens = {"prompt": 0, "completion": 0}
        # The last continuation message the harness injected (the rendered
        # GOAL_ITEM line). Only the misattribution detector reads it.
        self._last_item = ""

    # --- state (properties so the Agent's forwarders stay trivial) ---

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        self._text = value

    @property
    def deadline(self) -> float:
        return self._deadline

    @deadline.setter
    def deadline(self, value: float) -> None:
        self._deadline = value

    @property
    def set_at(self) -> float:
        return self._set_at

    @set_at.setter
    def set_at(self, value: float) -> None:
        self._set_at = value

    @property
    def question_pending(self) -> bool:
        return self._question_pending

    @question_pending.setter
    def question_pending(self, value: bool) -> None:
        self._question_pending = value

    @property
    def answer_pending(self) -> bool:
        return self._answer_pending

    @answer_pending.setter
    def answer_pending(self, value: bool) -> None:
        self._answer_pending = value

    @property
    def question_tokens(self) -> dict:
        """A COPY - the log payloads snapshot the accounting."""
        return dict(self._question_tokens)

    @question_tokens.setter
    def question_tokens(self, value: dict) -> None:
        self._question_tokens = dict(value)

    @property
    def last_item(self) -> str:
        return self._last_item

    @last_item.setter
    def last_item(self, value: str) -> None:
        self._last_item = value

    @property
    def active(self) -> bool:
        """True while a goal window is open. Deadline-only: the text is
        optional, so an empty text must not disarm the window."""
        return self._deadline > 0 and time.time() < self._deadline

    @property
    def remaining(self) -> float:
        """Seconds left in the window (0.0 when none). User-facing only."""
        if not self.active:
            return 0.0
        return max(0.0, self._deadline - time.time())

    @property
    def window_length(self) -> float:
        """The window's length in seconds (0.0 once it has expired)."""
        if self._deadline <= 0 or self._set_at <= 0:
            return 0.0
        return self._deadline - self._set_at

    # --- transitions ---

    def arm(self, seconds: float, text: str | None = None) -> None:
        """Arm (or re-arm) the window, keeping the text unless one is given.

        Sticky text is what removes the need for a sentinel: there is no
        empty state to fill, and a sentinel such as "continue towards your
        goal" would refer to a goal the model cannot see.
        """
        now = time.time()
        self._deadline = now + seconds
        self._set_at = now
        if text is not None:
            self._text = text

    def stop(self) -> None:
        """`/grind off`: close the window, KEEPING the goal text.

        Everything the window owns except the text: the deadline, the window
        length and both question flags. The text survives because it is what
        a later bare ``/grind 4h`` re-arms - "off" stops the clock, it does
        not forget what the user asked for. Only :meth:`clear` forgets.
        """
        self._deadline = 0.0
        self._set_at = 0.0
        self._question_pending = False
        self._answer_pending = False

    def clear(self) -> None:
        """`/grind clear`: stop the window AND forget the goal text.

        The only path that empties the text. Stopping is part of it: a window
        with no goal would keep grinding toward the record's ticket list,
        which is not what a user who just asked to forget is asking for.
        """
        self.stop()
        self._text = ""

    def expire(self) -> ExpiredEvent | None:
        """Close an expired window, once. Returns the event for the Agent to
        log (and to zero the chain counter for), or None when not expired.

        The deadline is its own latch: clearing it makes the transition
        one-shot without a new field, so the chain counter is zeroed exactly
        once and then accumulates again - the budget binds for the wind-down.

        _set_at goes too: it feeds only the window length, and leaving it
        would make deadline - set_at negative (a window that reads
        backwards). The goal TEXT survives - it is what /grind re-arms and
        what the status line shows. The two question flags go with it, for
        the same reason load_context clears them: a question whose window
        has closed is not resumable, and leaving the flag set would let the
        NEXT window consume the old answer as if it had just been given.
        """
        if self._deadline and time.time() >= self._deadline:
            event = ExpiredEvent(
                window_s=self._deadline - self._set_at,
                had_goal_text=bool(self._text),
                question_was_pending=self._question_pending,
            )
            self._deadline = 0.0
            self._set_at = 0.0
            self._question_pending = False
            self._answer_pending = False
            return event
        return None

    # --- question/answer machine ---

    def begin_question(self) -> None:
        """A question turn is starting: fresh token accounting, flag set."""
        self._question_tokens = {"prompt": 0, "completion": 0}
        self._question_pending = True

    def note_tokens(self, prompt: int, completion: int) -> None:
        """Attribute a question turn's cost; only while one is in flight.

        Prompt is the MAX (the round-trip's context size, so a restart's
        second call does not double-count it) and completion is the SUM
        (everything generated, including a restart's continuation).
        """
        if self._question_pending:
            self._question_tokens["prompt"] = max(
                self._question_tokens["prompt"], prompt
            )
            self._question_tokens["completion"] += completion

    def on_question_turn_end(self) -> None:
        """The question turn ended - completed, or cancelled by ESC - so its
        answer is in history, unparsed. The transition lives here rather
        than in process_item so a cancelled question turn cannot leave the
        flag reading "in flight" forever: the idle hook would then do nothing
        at every turn end and the window would stop silently, which is the
        failure the window exists to prevent.
        """
        if self._question_pending:
            self._question_pending = False
            self._answer_pending = True

    def resolve(
        self,
        answer_text: str,
        carried_tools: bool,
        has_record: bool,
        active: bool,
    ) -> AnswerDecision:
        """The question->answer decision. Pure apart from the two pieces of
        bookkeeping this transition owns: clearing ``answer_pending`` (its
        first act, as it was inline) and remembering ``last_item``.

        ``carried_tools`` means the model kept working instead of answering:
        the pair stays in history (it is part of that work) and the run
        continues. ``active`` is checked AFTER the stop branch, as it always
        was: an expired window whose answer says "waiting on the user" still
        notifies.
        """
        self._answer_pending = False
        answer = goal_rules.parse_answer(answer_text)
        proceed = goal_rules.can_progress(answer)
        step = goal_rules.next_step(answer)
        if carried_tools:
            proceed, step = True, ""
        if not proceed:
            return AnswerDecision(
                "stop",
                waiting=goal_rules.waiting_on(answer),
                parse_ok=answer is not None,
                carried_tools=carried_tools,
            )
        if not active:
            # /grind off or clear (or the deadline) landed while the answer
            # was being handled: a cancelled window must not start a goal turn.
            return AnswerDecision("cancelled")
        text = goal_rules.goal_item(self._text, step, has_record)
        if not text:
            text = AUTO_CONTEXT_CONTINUE_HINT
        source = "step" if step else ("record" if has_record else "continue_hint")
        # Remember what the harness put in the transcript: the wrap-up quotes
        # this line when it writes h., and the detector needs to know it.
        self._last_item = text
        return AnswerDecision(
            "continue",
            item=text,
            source=source,
            step=step,
            parse_ok=answer is not None,
            carried_tools=carried_tools,
        )
