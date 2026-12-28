#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Reusable selection panel - wiring tests (ui/select_panel.py).

The widget is product-blind: the /mcp panel and the planned agent-facing
"ask the user" tool are both instances of it. These tests pin the behaviours
that came out of user feedback on the prototype (2026-11-29):

  * the "Other" line is a ROW, so the arrows can reach it;
  * typing only lands there while it is highlighted;
  * the answer carries BOTH the ticked rows and the typed text;
  * CANCELLING is a row too - ESC is not the panel's key, because the app's
    ESC also interrupts the running turn (the user hit that live).
"""

import io

import pytest

from ui.select_panel import Choice, SelectionPanel, as_choice


class _Key:
    """The bits of a Textual key event this widget reads."""

    def __init__(self, key, character=None):
        self.key = key
        self.character = character
        self.stopped = False

    def stop(self):
        self.stopped = True


class _Paste:
    """The bits of a Textual paste event this widget reads."""

    def __init__(self, text):
        self.text = text
        self.stopped = False

    def stop(self):
        self.stopped = True


def _panel(mode="multi", options=None, **kwargs):
    options = options if options is not None else [Choice("alpha"), Choice("beta")]
    return SelectionPanel("Pick one", options, mode=mode, **kwargs)


class TestNavigation:
    def test_down_past_the_last_choice_reaches_other(self):
        """The reported surprise: the arrows could not leave the list."""
        panel = _panel()
        assert panel.cursor == 0
        panel.move(1)
        panel.move(1)
        assert panel.on_other, "down must reach the Other row"
        assert panel.cursor == panel.other_index

    def test_up_from_other_returns_to_the_choices(self):
        panel = _panel()
        panel.cursor = panel.other_index
        panel.move(-1)
        assert not panel.on_other
        assert panel.cursor == len(panel.options) - 1

    def test_navigation_wraps(self):
        panel = _panel()
        panel.move(-1)
        assert panel.on_cancel, "up from the first row wraps to the last row"
        panel.move(1)
        assert panel.cursor == 0

    def test_no_other_row_when_text_is_not_allowed(self):
        panel = _panel(allow_text=False)
        assert not panel.on_other
        panel.cursor = len(panel.options) - 1
        panel.move(1)
        assert panel.on_cancel, "with no Other row the next stop is Cancel"


class TestCancel:
    """Cancelling is a ROW, not a key (user feedback, 2026-11-29)."""

    def test_cancel_row_is_the_last_row(self):
        panel = _panel()
        panel.cursor = panel.other_index
        panel.move(1)
        assert panel.on_cancel
        assert panel.cursor == panel.cancel_index == panel.row_count - 1

    def test_cancel_row_is_never_optional(self):
        """A pure picker still needs a way out that is not a key."""
        panel = _panel(allow_text=False)
        assert panel.row_count == len(panel.options) + 1
        assert panel.cancel_index == len(panel.options)

    def test_enter_on_cancel_cancels(self, monkeypatch):
        panel = _panel()
        calls = []
        monkeypatch.setattr(panel, "cancel", lambda: calls.append("cancel"))
        monkeypatch.setattr(panel, "confirm", lambda: calls.append("confirm"))
        panel.cursor = panel.cancel_index
        panel.on_key(_Key("enter"))
        assert calls == ["cancel"]

    def test_enter_on_a_choice_still_confirms(self, monkeypatch):
        panel = _panel()
        calls = []
        monkeypatch.setattr(panel, "cancel", lambda: calls.append("cancel"))
        monkeypatch.setattr(panel, "confirm", lambda: calls.append("confirm"))
        panel.on_key(_Key("enter"))
        assert calls == ["confirm"]

    def test_space_on_cancel_toggles_nothing(self):
        panel = _panel()
        panel.cursor = panel.cancel_index
        panel.toggle()
        assert not any(o.selected for o in panel.options)

    def test_typing_on_cancel_goes_nowhere(self):
        panel = _panel()
        panel.cursor = panel.cancel_index
        panel.type_char("x")
        panel.on_key(_Key("x", "x"))
        assert panel.text == "", "only the Other row collects text"

    def test_escape_is_left_to_the_app(self):
        """The widget never claims a dangerous key - the app makes it inert."""
        panel = _panel()
        event = _Key("escape")
        panel.on_key(event)
        assert not event.stopped
        assert panel.cursor == 0 and panel.text == ""


class TestSelection:
    def test_space_toggles_rows_in_multi_mode(self):
        panel = _panel(mode="multi")
        panel.toggle()
        panel.move(1)
        panel.toggle()
        assert [o.selected for o in panel.options] == [True, True]
        panel.toggle()
        assert [o.selected for o in panel.options] == [True, False]

    def test_space_replaces_the_choice_in_single_mode(self):
        panel = _panel(mode="single")
        panel.toggle()
        panel.move(1)
        panel.toggle()
        assert [o.selected for o in panel.options] == [False, True]

    def test_toggle_does_nothing_on_the_other_row(self):
        panel = _panel()
        panel.cursor = panel.other_index
        panel.toggle()
        assert not any(o.selected for o in panel.options)


class TestTyping:
    def test_typing_on_a_row_is_ignored(self):
        """'Just start typing' filling a field the user never looked at was
        the surprise, not a feature."""
        panel = _panel()
        for ch in "abc":
            panel.type_char(ch)
        assert panel.text == ""

    def test_typing_lands_on_the_other_row(self):
        panel = _panel()
        panel.cursor = panel.other_index
        for ch in "azure":
            panel.type_char(ch)
        assert panel.text == "azure"

    def test_backspace_only_edits_on_the_other_row(self):
        panel = _panel()
        panel.cursor = panel.other_index
        for ch in "ab":
            panel.type_char(ch)
        panel.move(-1)
        panel.backspace()
        assert panel.text == "ab", "backspace on a row must not eat the text"
        panel.move(1)
        panel.backspace()
        assert panel.text == "a"


class TestTextCursor:
    """The Other buffer has a real insertion point (2026-12-23): left/right/
    home/end move it, typing inserts AT it, ctrl+u / ctrl+w / delete kill
    around it, and the caret renders there instead of pinned to the end."""

    def _other(self, mode="multi"):
        panel = _panel(mode=mode)
        panel.cursor = panel.other_index
        return panel

    def test_typing_inserts_at_the_cursor(self):
        panel = self._other()
        for ch in "ac":
            panel.type_char(ch)
        panel.on_key(_Key("left"))
        panel.type_char("b")
        assert panel.text == "abc"
        assert panel.text_cursor == 2

    def test_left_right_move_and_clamp(self):
        panel = self._other()
        for ch in "abc":
            panel.type_char(ch)
        panel.on_key(_Key("left"))
        panel.on_key(_Key("left"))
        assert panel.text_cursor == 1
        panel.on_key(_Key("left"))
        panel.on_key(_Key("left"))
        assert panel.text_cursor == 0, "clamped at 0"
        panel.on_key(_Key("right"))
        assert panel.text_cursor == 1
        panel.on_key(_Key("end"))
        assert panel.text_cursor == 3
        panel.on_key(_Key("right"))
        assert panel.text_cursor == 3, "clamped at len"

    def test_home_and_ctrl_a_e_go_to_the_ends(self):
        panel = self._other()
        for ch in "abc":
            panel.type_char(ch)
        panel.on_key(_Key("home"))
        assert panel.text_cursor == 0
        panel.on_key(_Key("ctrl+e"))
        assert panel.text_cursor == 3
        panel.on_key(_Key("ctrl+a"))
        assert panel.text_cursor == 0

    def test_ctrl_u_kills_before_the_cursor(self):
        panel = self._other()
        for ch in "abc":
            panel.type_char(ch)
        panel.on_key(_Key("left"))
        panel.on_key(_Key("ctrl+u"))
        assert panel.text == "c"
        assert panel.text_cursor == 0

    def test_ctrl_u_with_nothing_before_does_nothing(self):
        panel = self._other()
        for ch in "ab":
            panel.type_char(ch)
        panel.on_key(_Key("home"))
        panel.on_key(_Key("ctrl+u"))
        assert panel.text == "ab"

    def test_ctrl_w_kills_the_word_before_the_cursor(self):
        panel = self._other()
        for ch in "hello world":
            panel.type_char(ch)
        panel.on_key(_Key("ctrl+w"))
        assert panel.text == "hello "
        assert panel.text_cursor == 6
        panel.on_key(_Key("ctrl+w"))
        assert panel.text == ""

    def test_ctrl_w_spans_trailing_spaces(self):
        panel = self._other()
        for ch in "foo bar baz  ":
            panel.type_char(ch)
        # cursor at 13: eat the two spaces AND "baz"
        panel.on_key(_Key("ctrl+w"))
        assert panel.text == "foo bar "
        assert panel.text_cursor == 8

    def test_backspace_deletes_before_the_cursor(self):
        panel = self._other()
        for ch in "abc":
            panel.type_char(ch)
        panel.on_key(_Key("left"))
        panel.on_key(_Key("backspace"))
        assert panel.text == "ac"
        assert panel.text_cursor == 1

    def test_backspace_at_zero_deletes_nothing(self):
        panel = self._other()
        for ch in "a":
            panel.type_char(ch)
        panel.on_key(_Key("home"))
        panel.on_key(_Key("backspace"))
        assert panel.text == "a"

    def test_delete_key_removes_at_the_cursor(self):
        panel = self._other()
        for ch in "abc":
            panel.type_char(ch)
        panel.on_key(_Key("home"))
        panel.on_key(_Key("delete"))
        assert panel.text == "bc"
        assert panel.text_cursor == 0

    def test_paste_joins_newlines_with_a_space(self):
        panel = self._other()
        panel.on_paste(_Paste("hello\nworld"))
        assert panel.text == "hello world"
        panel.on_paste(_Paste("a\r\nb"))
        assert panel.text == "hello worlda b"

    def test_paste_lands_at_the_cursor(self):
        panel = self._other()
        for ch in "ac":
            panel.type_char(ch)
        panel.on_key(_Key("left"))
        panel.on_paste(_Paste("b"))
        assert panel.text == "abc"

    def test_caret_renders_at_the_insertion_point(self):
        panel = self._other()
        for ch in "abc":
            panel.type_char(ch)
        panel.on_key(_Key("left"))
        assert "ab[/cyan]▌[cyan]c" in panel._render_other()

    def test_editing_keys_are_inert_off_the_other_row(self):
        panel = _panel()
        panel.cursor = 0  # a choice row
        for ch in "ab":
            panel.type_char(ch)
        assert panel.text == ""
        ev = _Key("ctrl+u")
        panel.on_key(ev)
        assert not ev.stopped or panel.text == ""


class TestAnswer:
    def test_answer_carries_the_rows_AND_the_text(self):
        """The reported bug: typing after ticking returned the text alone."""
        panel = _panel(mode="multi")
        panel.toggle()  # alpha
        panel.cursor = panel.other_index
        for ch in "azure":
            panel.type_char(ch)
        assert panel.answer() == {"selected": ["alpha"], "text": "azure"}

    def test_answer_with_nothing_typed_is_just_the_rows(self):
        panel = _panel(mode="multi")
        panel.toggle()
        assert panel.answer() == {"selected": ["alpha"], "text": ""}

    def test_single_answer_is_one_label_or_none(self):
        panel = _panel(mode="single")
        assert panel.answer() == {"selected": None, "text": ""}
        panel.toggle()
        assert panel.answer() == {"selected": "alpha", "text": ""}

    def test_text_is_stripped(self):
        panel = _panel()
        panel.cursor = panel.other_index
        for ch in "  spaced  ":
            panel.type_char(ch)
        assert panel.answer()["text"] == "spaced"


class TestRendering:
    def test_checkbox_is_escaped_for_rich(self):
        """A bare '[x]' is read as a style tag and silently dropped."""
        panel = _panel(mode="multi")
        panel.toggle()
        rendered = panel.render()
        assert r"\[x]" in rendered
        assert "[ ]" in rendered

    def test_other_row_is_shown_even_when_unfocused(self):
        """Discoverability: the row is visible, and says what it is for."""
        panel = _panel()
        rendered = panel.render()
        assert "Other:" in rendered
        assert "(type here)" in rendered

    def test_cancel_row_is_shown_and_carries_no_checkbox(self):
        """It is an action, not something to tick."""
        panel = _panel(mode="multi")
        rows = [line for line in panel.render().split("\n") if "Cancel" in line]
        assert rows, "the Cancel row must be on screen"
        assert "[ ]" not in rows[0] and r"\[x]" not in rows[0]

    def test_hint_names_the_other_row(self):
        assert "Other" in _panel().hint

    def test_hint_offers_cancel_but_not_esc(self):
        hint = _panel().hint
        assert "Cancel" in hint
        assert "esc" not in hint.lower(), (
            "ESC is inert while the panel is open - the hint must not offer it"
        )

    def test_meta_is_rendered_dim(self):
        panel = _panel(options=[Choice("windows-mcp", "on global")])
        assert "on global" in panel.render()


class TestOptions:
    def test_a_plain_string_becomes_a_choice(self):
        assert as_choice("hello").label == "hello"

    def test_choice_objects_are_copied(self):
        """A Choice is normalised by COPY, so toggling cannot reach the
        caller's objects (the answer is the return value)."""
        choice = Choice("x", "meta", True)
        copy = as_choice(choice)
        assert copy is not choice
        assert (copy.label, copy.meta, copy.selected) == ("x", "meta", True)

    def test_options_are_copied_not_aliased(self):
        """The caller's list must not be mutated by toggling."""
        original = [Choice("a")]
        panel = SelectionPanel("q", original, mode="multi")
        panel.toggle()
        assert original[0].selected is False

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(AssertionError):
            SelectionPanel("q", [Choice("a")], mode="checkbox")


class TestWindowing:
    """The panel renders only the rows that fit, always around the cursor.

    ``max-height`` clamps the WIDGET, and a Static taller than its box is
    CLIPPED rather than scrolled - Textual clamps ``virtual_size`` to the
    widget, so ``scroll_to`` has nothing to move. Found live on 2026-11-30:
    the /tools panel (19 rows) showed 10, the cursor walked off the bottom, and
    the next space toggled a row nobody could see. ``viewport`` is a parameter
    so these are deterministic without a mounted widget.
    """

    def _panel(self, n=19, **kwargs):
        return SelectionPanel(
            "q", [Choice(f"tool_{i:02d}") for i in range(n)], mode="multi", **kwargs
        )

    def test_a_short_list_is_rendered_whole(self):
        panel = self._panel(3)
        assert panel.window(3, viewport=14) == (0, 3)

    def test_an_unmounted_panel_renders_everything(self):
        """Before the first layout there is no height to budget against."""
        panel = self._panel(19)
        assert panel.window(19) == (0, 19)

    def test_the_window_is_the_viewport_minus_the_chrome(self):
        panel = self._panel(19)
        start, end = panel.window(19, viewport=14)
        assert end - start == 14 - SelectionPanel.CHROME_LINES

    def test_the_cursor_is_always_inside_the_window(self):
        """The one property that matters: never highlight an invisible row."""
        panel = self._panel(19)
        rows = panel.row_count
        for cursor in range(rows):
            panel.cursor = cursor
            start, end = panel.window(rows, viewport=14)
            assert start <= cursor < end, f"cursor {cursor} outside {start}..{end}"

    def test_the_cancel_row_is_reachable_at_the_end(self):
        panel = self._panel(19)
        rows = panel.row_count
        panel.cursor = rows - 1  # Cancel
        start, end = panel.window(rows, viewport=14)
        assert end == rows, "the last row must be drawn when it is highlighted"
        assert start > 0, "and the window must have moved to show it"

    def test_stepping_one_row_scrolls_by_one(self):
        """Not re-centred under the cursor - the list would jump about."""
        panel = self._panel(19)
        rows = panel.row_count
        visible = 14 - SelectionPanel.CHROME_LINES
        panel.cursor = visible  # first row past the initial window
        first = panel.window(rows, viewport=14)
        panel.cursor = visible + 1
        second = panel.window(rows, viewport=14)
        assert second[0] == first[0] + 1

    def test_a_tiny_viewport_still_shows_the_cursor(self):
        """A squeezed terminal must not produce an empty panel."""
        panel = self._panel(19)
        panel.cursor = 7
        start, end = panel.window(19, viewport=3)
        assert start <= 7 < end
        assert end > start

    def test_a_window_never_exceeds_the_viewport(self):
        """Whatever the viewport, the render must FIT it - more is clipped."""
        panel = self._panel(19)
        for viewport in range(1, 20):
            for cursor in range(panel.row_count):
                panel.cursor = cursor
                start, end = panel.window(panel.row_count, viewport=viewport)
                assert end - start <= max(1, viewport - SelectionPanel.CHROME_LINES)


class TestFooterNote:
    """A caller's extra line of context, and the budget it costs.

    The note is APPENDED to the key hints rather than replacing them: the
    caller knows something the widget cannot (a change has not been applied
    yet) but the keys are still the keys. It is also why the window budget
    MEASURES the hint instead of assuming one line - a hint that wraps puts a
    second line under the rows, and an unmeasured budget clips the LAST row,
    the Cancel row, which is the failure the window exists to prevent.
    """

    NOTE = "pending change applies next message"

    def test_a_note_is_appended_to_the_hint(self):
        panel = _panel(note=self.NOTE)
        assert panel.hint.endswith(self.NOTE)
        assert "enter confirm" in panel.hint, "the keys must survive the note"

    def test_without_a_note_the_hint_is_unchanged(self):
        assert _panel().hint == _panel(note=None).hint

    def test_a_wrapping_hint_costs_a_row_of_budget(self):
        panel = _panel(note=self.NOTE)
        assert panel.chrome_lines(width=200) == SelectionPanel.CHROME_LINES
        assert panel.chrome_lines(width=40) > SelectionPanel.CHROME_LINES, (
            "a hint that wraps must be paid for - it renders on a second line"
        )

    def test_markup_is_not_counted_as_width(self):
        """The hint renders as TEXT: ``[dim]`` must not inflate the estimate."""
        plain = _panel(hint="x" * 40)
        marked = _panel(hint=f"[dim]{'x' * 40}[/dim]")
        assert plain.chrome_lines(width=40) == marked.chrome_lines(width=40)

    def test_an_unmounted_panel_keeps_the_plain_budget(self):
        """Width 0 = not laid out yet, which is what the viewport tests use."""
        panel = _panel(note=self.NOTE)
        assert panel.chrome_lines() == SelectionPanel.CHROME_LINES
        assert panel.window(19, viewport=14) == (
            0,
            14 - SelectionPanel.CHROME_LINES,
        )


class TestNarrowScreen:
    """The budget is in PAINTED LINES, not rows.

    On a phone-width screen a tool row - ``mcp://web_research/check_service_status
    on (default)`` - is wider than the box, so it wraps onto two or three lines.
    Budgeting one line per row then paints twice the box height, the cursor
    walks below the visible area, and the list looks like it has stopped
    scrolling (reported on a phone, 2026-12-01).
    """

    # Real row shapes, including the long MCP URIs, from the live /tools panel.
    LONG = "mcp://web_research/check_service_status"

    def _panel(self, n=8):
        return SelectionPanel(
            "Tools for this project",
            [
                Choice(self.LONG if i == 3 else f"tool_{i}", "on (default)")
                for i in range(n)
            ],
            mode="multi",
            allow_text=False,
        )

    def test_a_wrapping_row_costs_more_than_one_line(self):
        panel = self._panel()
        wide = panel.row_heights(200, panel.row_count)
        narrow = panel.row_heights(40, panel.row_count)
        assert wide[3] == 1, "a row that fits costs one line"
        assert narrow[3] > 1, f"a row wider than the box wraps: {narrow}"
        assert narrow[3] > narrow[0], "the longer the row, the more lines"

    def test_the_budget_is_lines_not_rows(self):
        """Same viewport, narrow width: fewer ROWS, same PAINTED height."""
        panel = self._panel()
        wide = panel.row_heights(200, panel.row_count)
        narrow = panel.row_heights(40, panel.row_count)
        assert sum(wide) == panel.row_count
        assert sum(narrow) > panel.row_count

    def test_the_painted_window_fits_the_box(self):
        panel = self._panel()
        width, height = 40, 14
        panel.cursor = 3
        start, end = panel.window(panel.row_count, viewport=height, width=width)
        heights = panel.row_heights(width, panel.row_count)
        painted = sum(heights[start:end])
        assert painted <= height - panel.chrome_lines(width, panel.row_count), (
            f"the window paints {painted} lines into a {height}-line box"
        )

    def test_the_cursor_never_leaves_the_visible_area(self):
        """The property the user reported broken: walk EVERY row."""
        panel = self._panel(12)
        width, height = 40, 14
        heights = panel.row_heights(width, panel.row_count)
        budget = height - panel.chrome_lines(width, panel.row_count)
        for cursor in range(panel.row_count):
            panel.cursor = cursor
            start, end = panel.window(panel.row_count, viewport=height, width=width)
            assert start <= cursor < end, (
                f"cursor {cursor} outside the window {start}..{end}"
            )
            assert sum(heights[start:end]) <= max(budget, heights[cursor]), (
                f"cursor {cursor}: window {start}..{end} paints "
                f"{sum(heights[start:end])} lines into {budget}"
            )

    def test_the_window_still_steps_one_row_at_a_time(self):
        """Scrolling must stay smooth when rows wrap, not jump."""
        panel = self._panel(12)
        first = panel.window(panel.row_count, viewport=14, width=40)
        panel.cursor = first[1] - 1  # the last row it shows
        first = panel.window(panel.row_count, viewport=14, width=40)
        panel.cursor = first[1]  # one past it
        second = panel.window(panel.row_count, viewport=14, width=40)
        assert second[0] == first[0] + 1

    def test_an_unbreakable_token_is_measured_the_way_rich_wraps_it(self):
        """The model must be Rich's, not ``textwrap``'s.

        Given a word too long to fit, Rich starts it on a FRESH line and then
        folds it, while ``textwrap`` fills the current line first - so a
        textwrap estimate undercounts by a line, which is the whole bug.
        """
        from rich.console import Console
        from rich.text import Text

        from ui.select_panel import _lines_for

        row = "  [ ] " + "x" * 70 + " on (default)"
        for width in (20, 32, 46, 80):
            console = Console(width=width, file=io.StringIO())
            expected = len(
                console.render_lines(Text.from_markup(row), console.options, pad=False)
            )
            assert _lines_for(row, width) == expected, f"at width {width}"

    def test_the_prompt_is_measured_with_its_range(self):
        """The head grows when the list windows - the budget must know.

        "Tools for this project" fits 30 columns; with its "(40-40 of 40)"
        range appended it does not, so the head costs a second line exactly
        when a range is shown.
        """
        panel = self._panel(40)
        assert panel.chrome_lines(30, 40) == panel.chrome_lines(30, 0) + 1


class TestRecommendation:
    """The ask-user tool's three new panel parameters (2026-12-15).

    ``initial`` parks the cursor on the recommended option, ``ticked``
    pre-selects (multi), ``recommend_text`` is the CHROME line that must
    survive windowing - the one row that can never scroll away.
    """

    def test_initial_lands_the_cursor(self):
        panel = _panel(
            mode="single",
            options=[Choice("a"), Choice("b"), Choice("c")],
            initial=2,
        )
        assert panel.cursor == 2

    def test_initial_defaults_to_zero(self):
        assert _panel(initial=None).cursor == 0

    def test_initial_is_clamped_into_the_domain(self):
        # 3 options + Other + Cancel = 5 rows; anything beyond lands on Cancel.
        panel = _panel(options=[Choice("a"), Choice("b"), Choice("c")], initial=99)
        assert panel.cursor == panel.row_count - 1
        assert _panel(initial=-5).cursor == 0

    def test_ticked_preselects_and_ignores_out_of_range(self):
        opts = [Choice("o%d" % i) for i in range(4)]
        panel = _panel(mode="multi", options=opts, ticked=[0, 3, 9])
        assert [o.selected for o in panel.options] == [True, False, False, True]

    def test_ticked_does_not_mutate_the_callers_choices(self):
        """as_choice COPIES - ticking the panel must not reach back."""
        original = [Choice("a"), Choice("b")]
        _panel(mode="multi", options=original, ticked=[0])
        assert not any(o.selected for o in original)

    def test_recommend_text_is_escaped(self):
        """It comes from a model: '[bold]' in it must not paint the panel."""
        panel = _panel(recommend_text="rec: a [bold]x[/bold]")
        assert r"\[bold]" in panel.recommend_text

    def test_render_puts_the_recommendation_above_the_hint(self):
        panel = _panel(recommend_text="recommended: alpha")
        lines = panel.render().split("\n")
        rec = next(i for i, ln in enumerate(lines) if "recommended: alpha" in ln)
        hint = next(i for i, ln in enumerate(lines) if "enter confirm" in ln)
        assert rec < hint

    def test_render_without_a_recommendation_is_unchanged(self):
        assert "recommended" not in _panel().render()

    def test_chrome_lines_counts_the_recommendation(self):
        assert _panel(recommend_text="x" * 200).chrome_lines() == (
            _panel().chrome_lines() + 1
        )

    def test_window_budget_accounts_for_it(self):
        """The recommendation is chrome, not a row: the window shrinks by its
        lines, and it is NEVER part of the windowed slice."""
        panel = _panel(
            options=[Choice("opt%d" % i) for i in range(19)],
            recommend_text="recommended: opt3",
            initial=3,
        )
        rows = panel._rows()
        start, end = panel.window(len(rows), viewport=8, width=40)
        assert start <= 3 < end, "the cursor's row is never dropped for budget"
        assert "recommended: opt3" in panel.render(), "chrome survives windowing"


class TestTypingInOther:
    """The 2026-12-18 bug: j/k navigated while typing in Other."""

    def test_jk_are_text_while_on_other(self):
        panel = _panel(initial=2)  # 2 options + Other(2) + Cancel(3)
        assert panel.on_other
        for ch in ("j", "k", "a"):
            panel.on_key(_Key(ch, ch))
        assert panel.text == "jka"
        assert panel.cursor == 2, "typing must not move the cursor"

    def test_jk_still_navigate_off_other(self):
        panel = _panel(initial=0)
        panel.on_key(_Key("j", "j"))
        assert panel.cursor == 1
        panel.on_key(_Key("k", "k"))
        assert panel.cursor == 0

    def test_single_typing_in_other_clears_the_selection(self):
        """The 2026-12-18 report: in single mode the pre-ticked recommendation
        rode along with the Other text - typing in Other now clears the radio
        so the panel SHOWS what will be sent."""
        panel = _panel(
            mode="single", options=[Choice("a"), Choice("b")],
            ticked=[1], initial=1,
        )
        panel.cursor = panel.other_index
        panel.type_char("n")
        assert panel.text == "n"
        assert not any(o.selected for o in panel.options)
        assert panel.answer() == {"selected": None, "text": "n"}

    def test_single_space_reatticks_after_clearing(self):
        panel = _panel(
            mode="single", options=[Choice("a"), Choice("b")], ticked=[1],
        )
        panel.cursor = panel.other_index
        panel.type_char("n")
        panel.cursor = 0
        panel.toggle()
        assert panel.options[0].selected
        assert panel.answer() == {"selected": "a", "text": "n"}

    def test_multi_typing_in_other_keeps_ticks(self):
        """The 2026-11-29 pin, unaffected: ticks + text coexist in multi."""
        panel = _panel(mode="multi", ticked=[0])
        panel.cursor = panel.other_index
        panel.type_char("x")
        assert panel.options[0].selected
        assert panel.answer() == {"selected": ["alpha"], "text": "x"}


class TestPastingInOther:
    """The 2026-12-21 bug: cmd-V into Other did nothing, and so did the
    voice utility (it fills the paste buffer and simulates cmd-V). A terminal
    paste arrives as ONE Textual Paste event - bracketed-paste markers are
    parsed before the widget sees anything - and the panel only listened for
    keystrokes, so the event was dropped."""

    def test_paste_types_into_other(self):
        panel = _panel(initial=2)
        assert panel.on_other
        panel.on_paste(_Paste("hello"))
        assert panel.text == "hello"

    def test_paste_joins_newlines_with_spaces(self):
        """A row renders as one line: newlines (and CRs) become SPACES -
        dropping them ran the words together (2026-12-23)."""
        panel = _panel(initial=2)
        panel.on_paste(_Paste("first\nsecond\r\nthird"))
        assert panel.text == "first second third"

    def test_paste_outside_other_is_dropped(self):
        panel = _panel(initial=0)  # on the first choice, not Other
        assert not panel.on_other
        panel.on_paste(_Paste("nope"))
        assert panel.text == ""

    def test_paste_is_stopped_so_it_never_leaks(self):
        panel = _panel(initial=2)
        event = _Paste("x")
        panel.on_paste(event)
        assert event.stopped


class TestMoreBelowCue:
    """`▾ N more below (↓)` - the reservation shrinks the window; the painted
    cue itself is integration-proven (render windows only when laid out)."""

    def test_cue_reservation_shrinks_the_window(self):
        panel = _panel(
            options=[Choice("opt%d" % i) for i in range(19)],
            allow_text=False,
        )
        total = len(panel._rows())
        s1, e1 = panel.window(total, viewport=8, width=40)
        s2, e2 = panel.window(total, viewport=8, width=40, cue=True)
        assert e1 < total, "the list windows at viewport=8"
        assert e2 <= e1, "the cue pass must not show more rows"
        assert (s2, e2) < (s1, e1) or e2 < e1, (
            "the cue pass must give up at least one row"
        )

    def test_no_reservation_when_everything_fits(self):
        panel = _panel()  # 2 options + Other + Cancel = 4 rows
        assert panel.window(4, viewport=40, width=40, cue=True) == (0, 4)
