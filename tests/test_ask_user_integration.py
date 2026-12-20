"""The ask-user tool END TO END in the real TUI: tool call -> panel -> answer.

The bridge is the only new plumbing (decision log, 2026-12-15): the tool
awaits a callable the AgentTUI registers, and that callable IS an
open_selection call. These tests drive the real app (same stub-agent harness
as test_select_panel_integration, imported from there - one harness, no
copy) and pin what the user asked for:

  * the cursor pre-lands on the recommended option (single) and the
    recommended indices start ticked (multi);
  * the ★ recommendation line renders and survives a long list (chrome,
    never windowed away);
  * the tool's JSON carries followed=equal/partial/none and cancelled,
    so the model learns whether its recommendation was taken.
"""

import asyncio
import pytest

from tests.test_select_panel_integration import (
    _make_app,
    _settle,
    _wait_for,
)
from tests.test_select_panel_integration import isolated_config  # noqa: F401
from tools import ask_user

OPTIONS = ["alpha", "beta", "gamma"]


@pytest.fixture(autouse=True)
def _clean_bridge():
    """The bridge is a module global registered per app - clear it after."""
    yield
    ask_user.reset_bridge()


async def _call_tool(pilot, app, rec, multi=False, options=OPTIONS):
    """Start the tool as a task; wait until its panel holds the focus."""
    task = asyncio.create_task(
        ask_user.ask_user("Which one?", list(options), multi, rec)
    )
    await _wait_for(pilot, lambda: app.focused is app._select_panel)
    return task


def _rec(indices, reason="because"):
    return {"options": indices, "reason": reason}


@pytest.mark.asyncio
async def test_single_lands_the_cursor_on_the_recommendation(isolated_config):
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([1]))
        panel = app._select_panel
        assert panel.cursor == 1, "the cursor pre-lands on the recommended row"
        assert "★ recommended: beta - because" in panel.render()

        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out == {"selected": "beta", "text": "", "followed": "equal"}


@pytest.mark.asyncio
async def test_multi_starts_ticked_and_partial_is_reported(isolated_config):
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([0, 1]), multi=True)
        panel = app._select_panel
        assert [o.selected for o in panel.options] == [True, True, False], (
            "the recommended indices start ticked"
        )
        assert panel.cursor == 0, "the cursor pre-lands on the first pick"

        # Untick alpha (cursor is on it), confirm: one of two taken = partial.
        await pilot.press("space")
        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out == {"selected": ["beta"], "text": "", "followed": "partial"}


@pytest.mark.asyncio
async def test_cancel_row_reports_cancelled(isolated_config):
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([0]))
        # 3 options + Other + Cancel = 5 rows; cursor starts on 0.
        for _ in range(4):
            await pilot.press("down")
        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["cancelled"] is True


@pytest.mark.asyncio
async def test_bell_spinner_and_you_line(isolated_config):
    """Round 2: the bell rings, the spinner waits with the panel, and the
    answer lands in the chat as a display-only You: line."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        rings = []
        app._bell.on_paused = lambda: rings.append(1)

        task = await _call_tool(pilot, app, _rec([1]))
        assert rings == [1], "the bell announces the wait when the panel opens"
        assert app._spinner_timer is None, "the spinner waits with the panel"

        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["followed"] == "equal"
        assert app._spinner_timer is not None, "the spinner is restored after"

        user_lines = [str(w.render()) for w in app.query(".user-message")]
        assert any("beta" in ln for ln in user_lines), (
            f"the answer must appear as a You: line, got {user_lines}"
        )


@pytest.mark.asyncio
async def test_jk_type_into_other(isolated_config):
    """The reported bug: j/k navigated while typing in the Other field."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([0]))
        panel = app._select_panel
        for _ in range(3):  # alpha(0) -> beta -> gamma -> Other(3)
            await pilot.press("down")
        assert panel.on_other
        await pilot.press("j")
        await pilot.press("k")
        assert panel.text == "jk", "j and k are text while typing"
        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["text"] == "jk"


@pytest.mark.asyncio
async def test_the_cue_says_there_is_more_below(isolated_config):
    """A windowed list paints the bottom cue - no arrow-key archaeology."""
    long_options = ["opt%d" % i for i in range(19)]
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([0]), options=long_options)
        rendered = app._select_panel.render()
        assert "more below" in rendered, rendered
        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["followed"] == "equal"


@pytest.mark.asyncio
async def test_the_question_is_in_the_chat(isolated_config):
    """The collapsed tool widget is a trace; the transcript is the Agent:
    line - question, numbered options, recommendation - plus the You: line
    after the answer."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([1]))
        joined = "\n".join(str(w.render()) for w in app.query(".assistant-message"))
        assert "Agent:" in joined
        assert "1) alpha" in joined and "2) beta" in joined
        assert "★ recommended: beta - because" in joined

        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["followed"] == "equal"
        user_lines = [str(w.render()) for w in app.query(".user-message")]
        assert any("beta" in ln for ln in user_lines)


@pytest.mark.asyncio
async def test_cancel_keeps_the_question_and_sends_no_answer(isolated_config):
    """Cancel: the question WAS asked, so its transcript line stays; there is
    no answer, so there is no You: line."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([0]))
        panel = app._select_panel
        for _ in range(panel.row_count - 1 - panel.cursor):
            await pilot.press("down")
        assert panel.on_cancel
        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["cancelled"] is True
        joined = "\n".join(str(w.render()) for w in app.query(".assistant-message"))
        assert "★ recommended" in joined
        assert len(app.query(".user-message")) == 0


@pytest.mark.asyncio
async def test_other_in_single_sends_only_the_text(isolated_config):
    """The user's report: the pre-ticked recommendation rode along with the
    Other text. Typing in Other clears the radio; Enter sends the text alone."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([1]))
        panel = app._select_panel
        assert panel.options[1].selected, "the recommendation starts ticked"
        for _ in range(2):  # beta(1) -> gamma -> Other(3)
            await pilot.press("down")
        assert panel.on_other
        await pilot.press(*"no")
        assert not any(o.selected for o in panel.options), (
            "typing in Other clears the radio"
        )
        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out == {"selected": None, "text": "no", "followed": "none"}
        user_lines = [str(w.render()) for w in app.query(".user-message")]
        assert any('"no"' in ln for ln in user_lines), user_lines


@pytest.mark.asyncio
async def test_the_recommendation_survives_a_long_list(isolated_config):
    """The chrome line is the point of option A: a 19-row list windows, the
    recommendation never does."""
    long_options = ["opt%d" % i for i in range(19)]
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _call_tool(pilot, app, _rec([18]), options=long_options)
        panel = app._select_panel
        assert panel.cursor == 18
        rendered = panel.render()
        assert "★ recommended: opt18 - because" in rendered
        assert "opt18" in rendered, "the cursor's row is on screen"

        await pilot.press("enter")
        await _settle(pilot)
        out = await task
        assert out["followed"] == "equal"
