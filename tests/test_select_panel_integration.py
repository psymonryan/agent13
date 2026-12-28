#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Reusable selection panel - integration tests, in the REAL TUI.

The user's requirement for this feature was to SEE it before building, so
these tests drive the real ``AgentTUI`` (same stub-agent harness as the other
``test_tui_*`` files): the real layout, the real key routing, the real slot.

What they pin, in the user's terms:

  * the panel takes the INFO PANE's slot - the pane yields while it is open
    and comes back afterwards, so the chat loses one pane's height, not two;
  * keys go to the panel, not to the message input (which is disabled, so
    typing there cannot look broken);
  * the answer comes back through ``open_selection``'s return value - the
    same entry point the planned agent-facing "ask the user" tool will use;
  * ESC is INERT while it is open - cancelling is a row, not a key, because
    the app's ESC also interrupts the running turn (the user hit that live,
    2026-11-29);
  * the Cancel row closes it and leaves nothing behind.
"""

import asyncio
import io
import re
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console
from rich.text import Text
from textual import events

from agent13.durable_records import DurableRecords
from agent13.queue import AgentQueue
from ui.select_panel import Choice

# Rich markup, stripped locally: this file measures what is PAINTED, so it must
# not borrow the widget's own estimate (that would make the check a tautology).
_MARKUP = re.compile(r"\[[^\]]*\]")


def _painted_height(panel, lines) -> int:
    """How many lines the RENDERER paints for these rendered lines.

    Measured with Rich directly, at the panel's own content width, so the
    check is on the painting rather than on the widget's own arithmetic.
    """
    console = Console(width=panel.content_size.width, file=io.StringIO())
    return sum(
        len(console.render_lines(Text.from_markup(line), console.options, pad=False))
        for line in lines
    )


def _make_app():
    """An AgentTUI with a stub agent (the test_tui_* pattern)."""
    from ui.tui import AgentTUI

    with patch("ui.tui.get_config", return_value=MagicMock()):
        app = AgentTUI(
            client=MagicMock(),
            model="test-model",
            model_names=["test-model"],
            provider="test",
        )

    agent = MagicMock()
    agent.durable_records = DurableRecords()
    agent.model = "test-model"
    agent.provider_name = "test"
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
    agent.reasoning_collapsed = True
    agent.toolview_collapsed = True
    agent.messages = []

    async def _run_forever():
        await asyncio.Event().wait()

    agent.run = _run_forever
    app.agent = agent
    return app


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Keep test history/saves out of the real ~/.agent13."""
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(tmp_path))


CHOICES = [Choice("alpha", "on global"), Choice("beta", "off pinned")]


async def _wait_for(pilot, predicate, timeout=5.0):
    """Poll until the app is in the state the next keystroke needs.

    Gate on something the APP did (the panel exists and holds focus), never
    on a fixed number of pauses - the mount is a scheduled task and the
    timing differs between a laptop and a loaded CI box.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        await pilot.pause()
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the app never reached the expected state")


async def _open(app, pilot, **kwargs):
    """Start a panel and let it mount; returns the task holding the answer."""
    task = asyncio.create_task(app.open_selection("Which one?", CHOICES, **kwargs))
    await _wait_for(pilot, lambda: app.focused is app._select_panel)
    return task


async def _settle(pilot):
    await pilot.pause()
    await pilot.pause()


def _texts(chat):
    out = []
    for child in chat.children:
        render = getattr(child, "render", None)
        out.append(str(render()) if callable(render) else str(child))
    return out


@pytest.mark.asyncio
async def test_panel_takes_the_info_pane_slot(isolated_config):
    """One occupant: the pane yields, and comes back when the panel closes."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        input_field = app.query_one("#input-field")

        app._update_info_content("[yellow]info pane content[/]")
        await pilot.pause()
        assert app._info_pane.styles.display != "none"

        task = await _open(app, pilot)
        assert app._info_pane.styles.display == "none", (
            "the panel must take the slot, not stack on top of the pane"
        )
        assert input_field.disabled is True, (
            "the input must look inert while the panel owns the keys"
        )
        assert app._select_panel is not None
        assert app.focused is app._select_panel, "the panel must hold focus"

        await pilot.press("enter")
        await _settle(pilot)
        await task

        assert app._info_pane.styles.display != "none", (
            "the pane must come back - it had content before"
        )
        assert input_field.disabled is False
        assert app._select_panel is None


@pytest.mark.asyncio
async def test_keys_reach_the_panel_not_the_input(isolated_config):
    """Arrows and space are the panel's while it is open."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        input_field = app.query_one("#input-field")
        task = await _open(app, pilot, mode="multi")

        await pilot.press("down", "space")
        await pilot.pause()
        await pilot.press("enter")
        await _settle(pilot)

        assert await task == {"selected": ["beta"], "text": ""}
        assert input_field.text == "", "the keystrokes leaked into the message input"


@pytest.mark.asyncio
async def test_typing_on_other_returns_both(isolated_config):
    """The user's report: tick rows, then type - the answer must carry both."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _open(app, pilot, mode="multi")

        await pilot.press("space")  # tick alpha
        await pilot.press("down", "down")  # past beta, onto Other
        await pilot.press(*"azure")
        await pilot.press("enter")
        await _settle(pilot)

        assert await task == {"selected": ["alpha"], "text": "azure"}


@pytest.mark.asyncio
async def test_paste_event_types_into_other(isolated_config):
    """cmd-V in a real terminal arrives as ONE Textual Paste event (the
    bracketed-paste markers are parsed before any widget sees the text), and
    the app forwards it to the focused panel. This is the dispatch path the
    unit tests - which call on_paste directly - cannot prove."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _open(app, pilot, mode="multi")

        await pilot.press("down", "down")  # past beta, onto Other
        app.post_message(events.Paste(text="azure\nridge"))
        await _settle(pilot)
        assert app._select_panel.text == "azure ridge"  # newlines -> spaces

        await pilot.press("enter")
        await _settle(pilot)
        assert await task == {"selected": [], "text": "azure ridge"}


@pytest.mark.asyncio
async def test_typing_while_on_a_row_does_nothing(isolated_config):
    """No text appears from a field the user never went to."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _open(app, pilot, mode="multi")

        await pilot.press(*"azure")  # cursor is still on row 1
        await pilot.press("space")
        await pilot.press("enter")
        await _settle(pilot)

        assert await task == {"selected": ["alpha"], "text": ""}


@pytest.mark.asyncio
async def test_escape_is_inert_while_the_panel_is_open(isolated_config):
    """ESC must not close the panel AND kill the turn - the leak he hit live.

    The first design let ESC close the panel and then run the app's normal
    interrupt logic, so cancelling a question also interrupted the agent
    underneath it (user, 2026-11-29). ESC is swallowed now: the panel stays
    up and the interrupt path is never entered.

    The spy is deliberate, and it is the observable that BITES. The obvious
    one - ``_interrupt_requested`` - does not: the real interrupt path runs to
    completion inside the same key press and resets that flag to False (it
    guards against double-cancellation; it is not a record of what happened).
    A test asserting on it passes even with the guard removed, which was
    verified by A/B on this very test before it was written this way.
    """
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _open(app, pilot)

        interrupted = []

        async def _spy():
            interrupted.append("the interrupt path was entered")

        app.processing = True  # a turn in flight: ESC would interrupt it
        with patch.object(app, "_interrupt_agent_loop", _spy):
            await pilot.press("escape")
            await _settle(pilot)

        assert app._select_panel is not None, "ESC closed the panel"
        assert interrupted == [], (
            "ESC leaked past the panel and interrupted the running agent"
        )
        assert not task.done()

        app.processing = False
        await pilot.press("up", "enter")  # the Cancel row
        await _settle(pilot)
        assert await task is None


@pytest.mark.asyncio
async def test_cancel_row_closes_the_panel_and_leaves_nothing(isolated_config):
    """Cancelling is a ROW: the arrows reach it and Enter answers it."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        input_field = app.query_one("#input-field")
        task = await _open(app, pilot)

        await pilot.press("up")  # from the first choice, up wraps to Cancel
        assert app._select_panel.on_cancel, "the arrows must reach Cancel"
        await pilot.press("enter")
        await _settle(pilot)

        assert await task is None, "a cancelled panel answers None"
        assert app._select_panel is None
        assert input_field.disabled is False
        assert not app.query("SelectionPanel"), (
            "the widget must be removed, not merely hidden - the chat has a "
            "widget cap to respect"
        )


@pytest.mark.asyncio
async def test_only_one_panel_at_a_time(isolated_config):
    """A second caller gets None instead of two panels in one slot."""
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        task = await _open(app, pilot)

        assert await app.open_selection("Again?", CHOICES) is None

        await pilot.press("enter")
        await _settle(pilot)
        await task


@pytest.mark.asyncio
async def test_answer_reaches_the_chat_when_the_caller_writes_it(
    isolated_config,
):
    """End to end: a caller asks, the user answers, the caller writes it out.

    This is the shape /mcp will use - the panel's answer is a RETURN VALUE,
    and what the caller does with it is the caller's business.
    """
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        chat = app.query_one("#chat")

        task = await _open(app, pilot, mode="multi")
        await pilot.press("down", "space")  # tick beta
        await pilot.press("enter")
        await _settle(pilot)

        answer = await task
        await app._write_system(f"panel answer: {answer!r}")
        await _settle(pilot)

        texts = _texts(chat)
        assert any("panel answer" in t for t in texts), (
            f"the answer never reached the chat: {texts[-3:]}"
        )
        assert any("beta" in t for t in texts)


@pytest.mark.asyncio
async def test_ctrl_p_belongs_to_textual_not_the_app(isolated_config):
    """The panel claims NO key: ctrl+p is Textual's again (user's call).

    The prototype reached the panel with a temporary ctrl+p dev trigger, and
    that needed Textual's command palette switched OFF first - the palette
    claims ctrl+p with ``priority=True`` (``textual/app.py:874-890``), so it
    beat the app's binding on the same key. The user then asked for the
    opposite: ctrl+p back to its original Textual meaning, the panel reached
    from /mcp. This pins BOTH halves, because either alone leaves the key in a
    state nobody chose - an app binding with no palette, or a palette with a
    dead key.
    """
    app = _make_app()
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()

        assert app.ENABLE_COMMAND_PALETTE is True, (
            "Textual's palette is still disabled, but the dev trigger that "
            "needed ctrl+p is gone"
        )
        from ui.tui import AgentTUI

        declared = [b.key for b in AgentTUI.BINDINGS]
        assert "ctrl+p" not in declared, (
            f"the app still declares a binding for ctrl+p: {declared}"
        )

        input_field = app.query_one("#input-field")
        input_field.focus()  # the state the user was in when he pressed it
        await pilot.pause()

        await pilot.press("ctrl+p")
        await _settle(pilot)

        assert app._select_panel is None, "ctrl+p must not open the panel"
        assert len(app.screen_stack) >= 2, (
            "ctrl+p should open Textual's palette again (it pushes a screen)"
        )

        await pilot.press("escape")  # close the palette
        await _settle(pilot)


@pytest.mark.asyncio
async def test_a_long_list_keeps_the_cursor_on_screen(isolated_config):
    """A list longer than the cap must window, not lose its tail.

    The /tools panel is 18 tools + Cancel in a 12-line box. A Static taller
    than its box is CLIPPED, not scrolled, so the widget windows the rows
    itself. Found live on 2026-11-30: the cursor walked off the bottom and the
    next space toggled a row that was not on screen (and the hint line was cut
    off with it).
    """
    app = _make_app()
    many = [Choice(f"tool_{i:02d}") for i in range(18)]
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()

        task = asyncio.create_task(
            app.open_selection("Which tools?", many, mode="multi", allow_text=False)
        )
        await _wait_for(pilot, lambda: app.focused is app._select_panel)
        await _settle(pilot)

        panel = app._select_panel
        assert panel.size.height <= 14, "the panel is capped by max-height"
        assert len(many) > panel.size.height, "this list must overflow the cap"

        # Every row, the choices AND Cancel, must be the HIGHLIGHTED one at
        # some point in the walk - and while it is, it must be rendered.
        for _ in range(panel.row_count):
            drawn = panel.render().splitlines()
            marked = [r for r in drawn if "▸" in r]
            assert len(marked) == 1, f"exactly one highlighted row: {drawn}"
            assert f"tool_{panel.cursor:02d}" in marked[0] or (
                panel.on_cancel and "Cancel" in marked[0]
            ), f"the highlighted row must be drawn: {marked[0]!r}"
            assert len(drawn) <= panel.size.height, (
                "the content must FIT the box - anything more is clipped"
            )
            assert "enter confirm" in panel.render(), (
                "the hint must survive the window - it is how the user knows"
            )
            assert "of 19)" in panel.render(), (
                "a windowed list must say that it is windowed"
            )
            await pilot.press("down")
            await _settle(pilot)

        # The window follows BACK up too.
        for _ in range(panel.row_count):
            rows = panel.render().splitlines()
            marked = [r for r in rows if "▸" in r]
            assert len(marked) == 1, f"exactly one highlighted row: {rows}"
            await pilot.press("up")
            await _settle(pilot)

        await pilot.press("enter")
        await _settle(pilot)
        answer = await task
        assert answer is not None


@pytest.mark.asyncio
async def test_a_footer_note_that_wraps_does_not_clip_a_row(isolated_config):
    """The window budget must MEASURE the hint, not assume it fits one line.

    A note long enough to wrap puts a second line under the rows, and a budget
    of the plain constant would then overflow the box by one - clipping the
    LAST line, and with the cursor on it the Cancel row, which is exactly the
    failure the window exists to prevent (found live 2026-11-30).

    The check is on the PAINTED size: the rendered lines, counted as they wrap
    in the content box, must fit the widget.
    """
    app = _make_app()
    many = [Choice(f"tool_{i:02d}") for i in range(18)]
    note = "pending change applies next message"

    async with app.run_test(size=(60, 26)) as pilot:
        await pilot.pause()
        task = asyncio.create_task(
            app.open_selection(
                "Which tools?", many, mode="multi", allow_text=False, note=note
            )
        )
        await _wait_for(pilot, lambda: app.focused is app._select_panel)
        await _settle(pilot)

        panel = app._select_panel
        assert note in panel.hint, "the caller's note must reach the footer"
        width = panel.content_size.width
        assert width, "the panel must be laid out for this measurement to mean anything"
        assert panel.chrome_lines() > panel.CHROME_LINES, (
            "at this width the hint wraps, so the budget must have grown"
        )

        # Walk to the end: the way out must be the drawn, highlighted row.
        for _ in range(panel.row_count):
            if panel.on_cancel:
                break
            await pilot.press("down")
            await _settle(pilot)
        assert panel.on_cancel

        drawn = panel.render().splitlines()
        assert any("Cancel" in line for line in drawn), "the way out is off screen"
        painted = sum(max(1, -(-len(_MARKUP.sub("", line)) // width)) for line in drawn)
        assert painted <= panel.size.height, (
            f"{painted} painted lines in a {panel.size.height}-line box: the tail "
            "is clipped - the hint wraps and the budget did not pay for it"
        )
        task.cancel()


@pytest.mark.asyncio
async def test_a_narrow_screen_counts_lines_not_rows(isolated_config):
    """On a phone EVERY row wraps - and the window must budget in LINES.

    Reported from a phone (2026-12-01): the tool rows wrapped onto two lines
    each, the window still budgeted one line per row, so the painted content
    was twice the box height - the cursor walked below the visible area and the
    list only appeared to scroll when it finally shifted.

    The check is on what the renderer PAINTS, not on the widget's arithmetic:
    for every cursor position the rendered content must fit the box, and the
    cursor's own row must be among the drawn ones.
    """
    app = _make_app()
    # Real /tools row shapes at phone width, long MCP URIs included.
    many = [
        Choice("check_map", "on (default)"),
        Choice("command", "on (default)"),
        Choice("edit_file", "on (default)"),
        Choice("mcp://fetch_server/fetch", "on (default)"),
        Choice("mcp://web_research/api_docs", "on (default)"),
        Choice("mcp://web_research/check_service_status", "on (default)"),
        Choice("mcp://web_research/compare_tech", "off (pinned)"),
        Choice("mcp://windows/read_file", "on (default) - not available"),
        Choice("square_number", "on (default)"),
        Choice("write_file", "on (default)"),
    ]

    async with app.run_test(size=(46, 26)) as pilot:
        await pilot.pause()
        task = asyncio.create_task(
            app.open_selection(
                "Tools for this project", many, mode="multi", allow_text=False
            )
        )
        await _wait_for(pilot, lambda: app.focused is app._select_panel)
        await _settle(pilot)

        panel = app._select_panel
        assert panel.content_size.width < 46, "the panel is narrower than the screen"
        heights = panel.row_heights(panel.content_size.width, panel.row_count)
        assert sum(heights) > panel.row_count, (
            "this screen is narrow enough that rows must wrap"
        )

        saw_cancel = False
        for _ in range(panel.row_count):  # one full cycle, Cancel included
            drawn = panel.render().splitlines()
            marked = [line for line in drawn if "▸" in line]
            assert len(marked) == 1, f"exactly one highlighted row: {drawn}"
            assert _painted_height(panel, drawn) <= panel.size.height, (
                f"cursor {panel.cursor}: the render paints "
                f"{_painted_height(panel, drawn)} lines into a "
                f"{panel.size.height}-line box - the tail is clipped"
            )
            if panel.on_cancel:
                assert any("Cancel" in line for line in drawn), (
                    "the way out must be DRAWN while it is highlighted"
                )
                saw_cancel = True
            await pilot.press("down")
            await _settle(pilot)

        assert saw_cancel, "Cancel must be reachable on a narrow screen"
        task.cancel()
