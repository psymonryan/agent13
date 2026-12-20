"""Unit tests for the goal window's state machine (agent13/goal_window.py).

Pure - no Agent, no queue, no records: since the review #3 extraction the
flag machine and the transitions are testable on their own. The Agent-side
wiring (forwarders, effects, logging) is covered by tests/test_goal.py,
which drives execute_grind and the queue end to end.
"""

import time

from agent13 import goal as goal_rules
from agent13.goal_window import GoalWindow
from agent13.prompts import AUTO_CONTEXT_CONTINUE_HINT

ANSWER_STOP = '{"can_progress": false, "waiting_on_user": "the answer"}'
ANSWER_GO = '{"can_progress": true, "next": "run the tests"}'


def armed(seconds=3600.0, text="ship the thing") -> GoalWindow:
    w = GoalWindow()
    w.arm(seconds, text)
    return w


class TestArmAndState:
    def test_fresh_window_is_disarmed(self):
        w = GoalWindow()
        assert not w.active
        assert w.remaining == 0.0
        assert w.window_length == 0.0
        assert w.text == ""

    def test_arm_sets_the_window(self):
        w = armed()
        assert w.active
        assert w.remaining > 3590
        assert w.window_length > 3590

    def test_text_is_sticky_across_rearm(self):
        w = armed(text="first")
        w.arm(60.0)  # no text: keeps "first"
        assert w.text == "first"
        w.arm(60.0, "second")
        assert w.text == "second"

    def test_empty_text_does_not_disarm(self):
        w = GoalWindow()
        w.arm(60.0)
        assert w.active  # deadline-only, by design


class TestStopAndClear:
    def test_stop_keeps_text_and_clears_flags(self):
        w = armed()
        w.begin_question()
        w.on_question_turn_end()  # now answer_pending
        w.stop()
        assert not w.active
        assert w.text == "ship the thing"
        assert not w.question_pending
        assert not w.answer_pending

    def test_clear_forgets_the_text(self):
        w = armed()
        w.clear()
        assert w.text == ""
        assert not w.active


class TestExpire:
    def test_not_expired_returns_none(self):
        assert armed().expire() is None

    def test_expired_returns_event_and_is_one_shot(self):
        w = armed(text="g")
        w.begin_question()
        w.deadline = time.time() - 1
        w.set_at = w.deadline - 3600
        event = w.expire()
        assert event is not None
        assert event.had_goal_text
        assert event.question_was_pending
        assert event.window_s > 3599
        assert not w.active
        assert w.text == "g"  # the text survives expiry
        assert not w.question_pending
        assert not w.answer_pending
        assert w.expire() is None  # the deadline is its own latch


class TestQuestionMachine:
    def test_note_tokens_ignored_until_a_question_starts(self):
        w = armed()
        w.note_tokens(100, 50)
        assert w.question_tokens == {"prompt": 0, "completion": 0}

    def test_begin_question_resets_tokens_and_sets_flag(self):
        w = armed()
        w.begin_question()
        w.note_tokens(10, 5)
        w.begin_question()
        assert w.question_tokens == {"prompt": 0, "completion": 0}
        assert w.question_pending

    def test_note_tokens_max_prompt_sum_completion(self):
        w = armed()
        w.begin_question()
        w.note_tokens(500, 100)
        w.note_tokens(300, 50)  # prompt keeps the max; completion sums
        assert w.question_tokens == {"prompt": 500, "completion": 150}

    def test_tokens_are_a_copy(self):
        w = armed()
        w.begin_question()
        snap = w.question_tokens
        w.note_tokens(10, 10)
        assert snap == {"prompt": 0, "completion": 0}

    def test_turn_end_moves_question_to_answer(self):
        w = armed()
        w.begin_question()
        w.on_question_turn_end()
        assert not w.question_pending
        assert w.answer_pending

    def test_turn_end_without_question_is_noop(self):
        w = armed()
        w.on_question_turn_end()
        assert not w.answer_pending


class TestResolve:
    def test_stop_decision_and_flag_transition(self):
        w = armed()
        w.answer_pending = True
        d = w.resolve(ANSWER_STOP, False, has_record=True, active=True)
        assert d.action == "stop"
        assert d.waiting == ["the answer"]
        assert d.parse_ok
        assert not w.answer_pending  # resolve owns this transition

    def test_cancelled_when_inactive(self):
        w = armed()
        d = w.resolve(ANSWER_GO, False, has_record=True, active=False)
        assert d.action == "cancelled"

    def test_stop_beats_cancelled(self):
        # the stop branch is checked before the active check, as it always was
        w = armed()
        d = w.resolve(ANSWER_STOP, False, has_record=True, active=False)
        assert d.action == "stop"

    def test_continue_with_step(self):
        w = armed(text="ship the thing")
        d = w.resolve(ANSWER_GO, False, has_record=True, active=True)
        assert d.action == "continue"
        assert d.source == "step"
        assert d.step == "run the tests"
        assert d.item == goal_rules.goal_item(
            "ship the thing", "run the tests", True
        )
        assert w.last_item == d.item

    def test_continue_record_fallback(self):
        w = armed()
        d = w.resolve('{"can_progress": true}', False, True, True)
        assert d.source == "record"

    def test_continue_hint_fallback(self):
        # The fallback fires only with NO text, NO step and NO record.
        w = GoalWindow()
        w.arm(60.0)  # no text: stays ""
        d = w.resolve('{"can_progress": true}', False, False, True)
        assert d.source == "continue_hint"
        assert d.item == AUTO_CONTEXT_CONTINUE_HINT

    def test_goal_text_survives_an_empty_body(self):
        # goal_item returns "Goal: <text>" even when the body is empty -
        # the hint fallback must NOT overwrite it.
        w = armed(text="ship the thing")
        d = w.resolve('{"can_progress": true}', False, False, True)
        assert d.source == "continue_hint"
        assert d.item == "Goal: ship the thing"

    def test_carried_tools_forces_continue(self):
        w = armed()
        d = w.resolve(ANSWER_STOP, True, has_record=True, active=True)
        assert d.action == "continue"
        assert d.step == ""
        assert d.carried_tools

    def test_unparseable_answer_continues(self):
        w = armed()
        d = w.resolve("all good", False, has_record=False, active=True)
        assert d.action == "continue"
        assert not d.parse_ok
