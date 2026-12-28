"""The ask-user tool: validation rules, the followed vocabulary, the bridge contract.

The tool's enforcement is soft (schema-optional, code-enforced - decision B,
2026-12-15): these tests pin every rejection message to an actionable form
and the bridge's three outcomes (answer / cancel / presented) to their JSON.
"""

import json

import pytest

from tools import ask_user


@pytest.fixture(autouse=True)
def _clean_bridge():
    """The bridge is a module global - every test owns and clears it."""
    ask_user.reset_bridge()
    yield
    ask_user.reset_bridge()


OPTIONS = ["alpha", "beta", "gamma"]


def _rec(indices, reason="because"):
    return {"options": indices, "reason": reason}


class TestValidate:
    def test_single_happy(self):
        err, req = ask_user.validate("Q?", OPTIONS, False, _rec([1]))
        assert err is None
        assert req == {
            "question": "Q?",
            "options": OPTIONS,
            "multi": False,
            "recommend_indices": [1],
            "recommend_reason": "because",
        }

    def test_multi_takes_a_subset(self):
        err, req = ask_user.validate("Q?", OPTIONS, True, _rec([0, 2]))
        assert err is None
        assert req["recommend_indices"] == [0, 2]

    def test_question_must_be_non_empty(self):
        err, req = ask_user.validate("  ", OPTIONS, False, _rec([0]))
        assert req is None
        assert "question" in err["error"]

    @pytest.mark.parametrize("options", [[], ["only"], "alpha", ["a", ""]])
    def test_options_shape(self, options):
        err, req = ask_user.validate("Q?", options, False, _rec([0]))
        assert req is None
        assert "option" in err["error"]

    def test_recommend_is_required(self):
        err, req = ask_user.validate("Q?", OPTIONS, False, None)
        assert req is None
        assert "REQUIRED" in err["error"]

    @pytest.mark.parametrize(
        "rec",
        [
            {},
            {"options": []},
            {"options": [0, 9], "reason": "x"},   # out of range
            {"options": [-1], "reason": "x"},     # negative
            {"options": ["0"], "reason": "x"},    # not an int
            {"options": [True], "reason": "x"},   # bool is not an index
            {"options": [1, 1], "reason": "x"},   # duplicate
            {"options": [0]},                     # reason missing
            {"options": [0], "reason": "  "},     # reason blank
        ],
    )
    def test_bad_recommendations(self, rec):
        err, req = ask_user.validate("Q?", OPTIONS, False, rec)
        assert req is None
        assert err["error"]

    def test_single_recommend_is_exactly_one(self):
        err, req = ask_user.validate("Q?", OPTIONS, False, _rec([0, 1]))
        assert req is None
        assert "ONE" in err["error"]

    def test_single_recommend_all_options_is_still_one(self):
        # three options, all recommended in single mode = not one index
        err, _ = ask_user.validate("Q?", OPTIONS, False, _rec([0, 1, 2]))
        assert err is not None


class TestSchemaValidatorAgreement:
    """The 2026-12-18 bug: the published schema said "string" while the
    validator demanded a dict, so every call failed with "recommend is
    REQUIRED". The schema and the validator must agree - pinned from both
    ends, including through the real execute_tool wire path."""

    @staticmethod
    def _published_recommend_schema():
        import tools

        tools._ensure_discovered()
        for t in tools.get_filtered_tools():
            if t["function"]["name"] == "ask_user":
                return t["function"]["parameters"]["properties"]["recommend"]
        raise AssertionError("ask_user not published")

    def test_published_type_is_object(self):
        assert self._published_recommend_schema()["type"] == "object", (
            "a PEP 604 `dict | None` annotation must publish as object, not "
            "the string default - the schema/validator disagreement IS the bug"
        )

    def test_validate_accepts_the_json_string_form(self):
        """A harness that serializes to the schema delivers a string."""
        import json as _json

        err, req = ask_user.validate(
            "Q?", OPTIONS, False,
            _json.dumps({"options": [1], "reason": "because"}),
        )
        assert err is None
        assert req["recommend_indices"] == [1]

    def test_error_says_what_it_received(self):
        for value, expected in ((None, "NoneType"), ("not json", "str"), (5, "int")):
            err, req = ask_user.validate("Q?", OPTIONS, False, value)
            assert req is None
            # "not json" stays a str after the failed parse attempt.
            assert f"received {expected}" in err["error"], value

    async def test_wire_path_with_a_string_recommend(self):
        """The exact reported failure: arguments arrive per the published
        schema (recommend as a JSON string) through execute_tool."""
        async def bridge(request):
            return {"selected": "beta", "text": ""}

        ask_user.set_bridge(bridge)
        from tools import execute_tool

        out = json.loads(await execute_tool("ask_user", {
            "question": "Q?",
            "options": OPTIONS,
            "multi": False,
            "recommend": json.dumps({"options": [1], "reason": "because"}),
        }))
        assert out == {"selected": "beta", "text": "", "followed": "equal"}


class TestQuestionFormatting:
    """The chat's `Agent:` question line (format B, 2026-12-18)."""

    def test_numbered_options_and_recommendation(self):
        req = {
            "question": "Which?",
            "options": ["alpha", "beta"],
            "multi": False,
            "recommend_indices": [1],
            "recommend_reason": "because",
        }
        lines = ask_user.format_chat_question(req).split("\n")
        assert lines[0] == "Which?"
        assert lines[1] == "       1) alpha"
        assert lines[2] == "       2) beta"
        assert lines[3] == "       ★ recommended: beta - because"

    def test_multi_recommendation_lists_all(self):
        req = {
            "question": "Pick?",
            "options": ["a", "b", "c"],
            "multi": True,
            "recommend_indices": [0, 2],
            "recommend_reason": "the edges",
        }
        assert "★ recommended: a, c - the edges" in ask_user.format_chat_question(req)


class TestChatFormatting:
    """The display-only `You:` chat line (2026-12-18 round 2)."""

    def test_single(self):
        assert ask_user.format_chat_answer({"selected": "beta", "text": ""}) == "beta"

    def test_multi_joins(self):
        got = ask_user.format_chat_answer(
            {"selected": ["alpha", "gamma"], "text": ""}
        )
        assert got == "alpha; gamma"

    def test_text_appended(self):
        got = ask_user.format_chat_answer(
            {"selected": "beta", "text": "sounds good"}
        )
        assert got == 'beta  ·  "sounds good"'

    def test_text_only(self):
        assert ask_user.format_chat_answer({"selected": None, "text": "hi"}) == '"hi"'

    def test_nothing_to_say(self):
        assert ask_user.format_chat_answer({"selected": None, "text": ""}) == ""


class TestPresentation:
    """The REPL's numbered list - pure so it is testable without run_repl."""

    def test_contains_question_options_and_recommendation(self):
        req = {
            "question": "Which one?",
            "options": ["alpha", "beta"],
            "multi": False,
            "recommend_indices": [1],
            "recommend_reason": "because",
        }
        out = ask_user.render_presentation(req)
        assert "Which one?" in out
        assert "1) alpha" in out and "2) beta" in out
        assert "★ recommended: beta - because" in out
        assert "asks in chat" in out


class TestFollowed:
    def test_single_equal(self):
        req = {"options": OPTIONS, "recommend_indices": [1], "multi": False}
        assert ask_user.followed(req, "beta") == "equal"

    def test_single_none(self):
        req = {"options": OPTIONS, "recommend_indices": [1], "multi": False}
        assert ask_user.followed(req, "alpha") == "none"

    def test_multi_equal(self):
        req = {"options": OPTIONS, "recommend_indices": [0, 2], "multi": True}
        assert ask_user.followed(req, ["alpha", "gamma"]) == "equal"

    def test_multi_partial(self):
        req = {"options": OPTIONS, "recommend_indices": [0, 1], "multi": True}
        assert ask_user.followed(req, ["beta", "gamma"]) == "partial"

    def test_multi_none(self):
        req = {"options": OPTIONS, "recommend_indices": [0], "multi": True}
        assert ask_user.followed(req, ["gamma"]) == "none"

    def test_multi_empty_selection_is_none(self):
        req = {"options": OPTIONS, "recommend_indices": [0], "multi": True}
        assert ask_user.followed(req, []) == "none"


class TestTool:
    async def test_no_bridge_says_so_actionably(self):
        out = await ask_user.ask_user("Q?", OPTIONS, False, _rec([0]))
        assert out["error"] == "no interactive user available"
        assert out["fix"]

    async def test_answer_is_formatted_with_followed(self):
        async def bridge(request):
            assert request["recommend_indices"] == [1]  # the NORMALIZED request
            return {"selected": "beta", "text": ""}

        ask_user.set_bridge(bridge)
        out = await ask_user.ask_user("Q?", OPTIONS, False, _rec([1]))
        assert out == {"selected": "beta", "text": "", "followed": "equal"}

    async def test_cancel(self):
        async def bridge(request):
            return None

        ask_user.set_bridge(bridge)
        out = await ask_user.ask_user("Q?", OPTIONS, False, _rec([0]))
        assert out["cancelled"] is True
        # The marker the turn loop reads to END the turn on a cancel.
        assert out["end_turn"] is True

    async def test_presented(self):
        async def bridge(request):
            return ask_user.PRESENTED

        ask_user.set_bridge(bridge)
        out = await ask_user.ask_user("Q?", OPTIONS, False, _rec([0]))
        assert out["presented"] is True
        assert "next message" in out["note"]

    async def test_validation_short_circuits_the_bridge(self):
        called = []

        async def bridge(request):
            called.append(request)
            return {"selected": None, "text": ""}

        ask_user.set_bridge(bridge)
        out = await ask_user.ask_user("Q?", OPTIONS, False, None)
        assert "REQUIRED" in out["error"]
        assert called == []
