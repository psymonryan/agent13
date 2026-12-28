"""Reusable selection panel: arrow between choices, or type your own.

One widget, two callers (see the work order
``docs_archive/work_order_2026-11-25_project_tool_mcp_pins.md``):

* the ``/mcp`` and ``/tools`` panels - MULTI select, each row carrying its
  state and where that state comes from;
* the planned agent-facing "ask the user to choose" tool - SINGLE select,
  where the free-text row is the "none of these" escape.

It is deliberately product-blind: it knows nothing about MCP, pins or tools.
The caller passes a prompt and some choices and awaits an answer.

    answer = await tui.open_selection("Which servers?", choices, mode="multi")
    # -> {"selected": [...], "text": "..."}   or None when cancelled

Design notes that are easy to get wrong:

* The special rows come AFTER the choices, in ONE navigation domain: "Other"
  (when text is allowed), then "Cancel". ``down`` past the final choice
  reaches them and the cursor wraps, which is what makes the arrows feel like
  they can leave the list.
* Typing only lands in "Other" while it is the highlighted row. "Just start
  typing" filling a field the user never looked at is a surprise, not a
  feature (user feedback, 2026-11-29).
* ``enter`` answers with BOTH: the ticked rows and the typed text. A user who
  ticks two servers and types a third means three, not one (same feedback).
* CANCELLING IS A ROW, not a key. ESC was the first design and it was wrong
  in practice: the app's ESC ALSO interrupts the running turn, so cancelling
  the panel killed the agent underneath it (the user hit exactly that,
  2026-11-29). A row cannot leak a keystroke to the agent, and the arrows
  already reach it. This widget therefore never binds ESC, ^C or ^D - the
  keys the user called dangerous - and the app makes ESC inert while a panel
  is open.
* The panel WINDOWS its own rows (see ``window``): ``max-height`` clamps the
  widget and a Static taller than its box is clipped rather than scrolled, so
  the widget renders only the rows that fit, always around the cursor, and the
  prompt carries the range. Without it a list longer than the cap silently
  loses its tail - including the Cancel row (found live on 2026-11-30). The
  budget is in PAINTED LINES and every line is MEASURED (see ``chrome_lines``
  and ``row_heights``): a hint, a prompt or a ROW wide enough to wrap would
  otherwise clip a row for the same reason. That is not a corner case - on a
  phone-width screen every tool row wraps, so a row-count budget put the
  cursor below the visible area and the list appeared to stop scrolling
  (reported 2026-12-01).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from rich.console import Console
from rich.text import Text
from textual.message import Message
from textual.widgets import Static

# Rich markup, for stripping markup off a line before measuring it.
_MARKUP_RE = re.compile(r"\[[^\]]*\]")


def _plain_text(text: str) -> str:
    """The text as it renders - markup removed."""
    return _MARKUP_RE.sub("", text)


def _lines_for(text: str, width: int, console: Console | None = None) -> int:
    """How many lines this text PAINTS at this width.

    Measured with RICH, the thing that does the painting, rather than with a
    ``textwrap`` approximation: the two disagree on a word too long to fit.
    Rich starts such a word on a fresh line and THEN folds it, ``textwrap``
    fills the current line first - so ``textwrap`` UNDERCOUNTS by a line, and
    an undercount is exactly the bug this guards (the window budgets one line
    for a row that paints two, and the tail is clipped).

    Pass a ``console`` to measure many lines at one width; otherwise one is
    made here. An empty string still occupies its line.
    """
    if not _plain_text(text):
        return 1
    if console is None:
        console = _measure_console(width)
    try:
        rendered = Text.from_markup(text)
    except Exception:
        # Unbalanced markup would fail the real render too; measuring must not
        # be the thing that raises.
        rendered = Text(_plain_text(text))
    return max(1, len(console.render_lines(rendered, console.options, pad=False)))


def _measure_console(width: int) -> Console:
    """A throwaway Console used only to measure how many lines a string paints.

    Output is discarded and styling is off: only the wrapping matters.
    """
    return Console(
        width=width,
        file=io.StringIO(),
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        highlight=False,
    )


@dataclass
class Choice:
    """One row. ``meta`` is the dim right-hand column (state, source, ...)."""

    label: str
    meta: str = ""
    selected: bool = False


def as_choice(value) -> Choice:
    """Normalise an option, COPYING a Choice.

    Accepting a plain string lets callers with nothing to say stay terse. The
    copy matters: toggling must never reach back into the caller's list - the
    answer is the return value, not the objects that were passed in.
    """
    if isinstance(value, Choice):
        return Choice(value.label, value.meta, value.selected)
    return Choice(label=str(value))


class SelectionPanel(Static):
    """A list of choices plus free-text and Cancel rows, in ONE navigation domain.

    Posts :class:`SelectionPanel.Done` when the user answers or cancels; the
    result is ``{"selected": ..., "text": ...}`` or ``None``.
    """

    can_focus = True

    # The lines around the rows: the prompt, a blank line, a blank line and
    # the hint. The window budget is the widget's height minus these.
    CHROME_LINES = 4

    DEFAULT_CSS = """
    SelectionPanel {
        height: auto;
        max-height: 16;
        overflow-y: auto;
        border: solid cyan;
        background: #0d0d0d;
        padding: 0 1;
    }
    """

    class Done(Message):
        """The panel finished: ``result`` is the answer, or None if cancelled."""

        def __init__(self, result: dict | None) -> None:
            self.result = result
            super().__init__()

    def __init__(
        self,
        prompt: str,
        options,
        mode: str = "single",
        hint: str | None = None,
        allow_text: bool = True,
        note: str | None = None,
        initial: int | None = None,
        ticked: list[int] | None = None,
        recommend_text: str | None = None,
    ) -> None:
        super().__init__()
        assert mode in ("single", "multi"), f"unknown mode: {mode}"
        self.prompt = prompt
        self.mode = mode
        self.options = [as_choice(o) for o in options]
        self.allow_text = allow_text
        self.cursor = 0
        self.text = ""
        # Insertion point WITHIN self.text (the row cursor above is a
        # different thing). left/right/home/end move it, typing inserts at
        # it, ctrl+u/ctrl+w delete around it (2026-12-23: ctrl+u did nothing
        # and the caret was pinned to the end of the text).
        self.text_cursor = 0
        self._window_start = 0
        # The recommendation: PLAIN text, escaped on the way in - it comes
        # from a model, and a "[bold]" in a label must not paint the panel.
        # Rendered as a CHROME line (never windowed away) above the hint.
        self.recommend_text = (
            recommend_text.replace("[", "\\[") if recommend_text else None
        )
        if initial is not None:
            # The cursor's pre-landed row (the ask-user tool parks it on the
            # recommended option); clamped into the navigation domain.
            self.cursor = max(0, min(int(initial), self.row_count - 1))
        for i in ticked or []:
            if 0 <= i < len(self.options):
                self.options[i].selected = True
        if hint is not None:
            self.hint = hint
        else:
            verb = "toggle" if mode == "multi" else "select"
            other = " · ↓ for Other" if allow_text else ""
            self.hint = f"space {verb}{other} · ↓ for Cancel · enter confirm"
        # A caller's extra line of context, APPENDED rather than replacing the
        # keys: the caller knows something the widget cannot (a pending change
        # is not applied yet) but the keys are still the keys.
        if note:
            self.hint = f"{self.hint} · {note}"

    # ── state ────────────────────────────────────────────────────────────
    @property
    def other_index(self) -> int:
        """The 'Other' row sits AFTER the last choice."""
        return len(self.options)

    @property
    def on_other(self) -> bool:
        return self.allow_text and self.cursor == self.other_index

    @property
    def cancel_index(self) -> int:
        """The 'Cancel' row is always LAST.

        A pure picker (``allow_text=False``) has no "Other" row but still
        needs a way out that is not a key, so this row is never optional.
        """
        return self.row_count - 1

    @property
    def on_cancel(self) -> bool:
        return self.row_count > 0 and self.cursor == self.cancel_index

    @property
    def row_count(self) -> int:
        return self.other_index + (1 if self.allow_text else 0) + 1

    def move(self, delta: int) -> None:
        if self.row_count:
            self.cursor = (self.cursor + delta) % self.row_count

    def chrome_lines(self, width: int | None = None, total: int = 0) -> int:
        """The PAINTED lines around the rows: prompt, two blanks, the hint.

        Measured, not assumed. A line wider than the content box wraps, and a
        budget that undercounts clips the LAST row - the Cancel row, which is
        the failure the window exists to prevent (found live 2026-11-30).

        The prompt is measured WITH its ``(start-end of total)`` range, since
        the head only shows one when the list is windowed. The exact range is
        not known until the window is, so the widest one this list can produce
        is allowed for: over-allowing costs a row of budget at worst, whereas
        under-allowing clips.

        A width of 0 - not laid out yet, or an unmounted unit test - keeps the
        plain constant.
        """
        if width is None:
            width = self.content_size.width or self.size.width
        if not width:
            return self.CHROME_LINES + (1 if self.recommend_text else 0)
        prompt = self.prompt
        if total:
            prompt = f"{prompt} ({total}-{total} of {total})"
        console = _measure_console(width)
        recommend = (
            _lines_for(self.recommend_text, width, console)
            if self.recommend_text
            else 0
        )
        return (
            2
            + _lines_for(prompt, width, console)
            + recommend
            + _lines_for(self.hint, width, console)
        )

    def row_heights(self, width: int, total: int) -> list[int]:
        """How many lines each of the first ``total`` rows paints.

        One, unless the row is wider than the content box - and on a narrow
        screen (a phone) EVERY row is, so the window budget has to be in
        lines rather than rows. See ``window``.
        """
        if not width:
            return [1] * total
        console = _measure_console(width)
        heights = [_lines_for(row, width, console) for row in self._rows()]
        if len(heights) < total:  # a caller's total may exceed the real rows
            heights += [1] * (total - len(heights))
        return heights[:total]

    def _cue_line_count(self, width: int, total: int) -> int:
        """How many lines the bottom cue paints at this width - measured with
        the WORST-CASE count (total), because the exact number is only known
        after windowing, and the reservation must not under-allow."""
        if not width:
            return 1
        return _lines_for(f"\u25be {total} more below (\u2193)", width)

    def window(
        self,
        total: int,
        viewport: int | None = None,
        width: int | None = None,
        cue: bool = False,
    ) -> tuple[int, int]:
        """The slice of rows to render, always containing the cursor.

        ``max-height`` clamps the WIDGET, and a Static whose content is taller
        than its box is CLIPPED, not scrolled: Textual clamps ``virtual_size``
        to the widget, so ``scroll_to`` has nothing to move. Measured on
        2026-11-30 with the /tools panel (19 rows in a 12-line box): 10 rows
        were drawn, the rest and the hint line were cut off, and the cursor
        walked off the bottom to toggle a row nobody could see. So the widget
        windows the rows itself, and the prompt carries the range.

        The budget is in PAINTED LINES, not rows. A row wider than the content
        box wraps onto a second line, and on a narrow screen (a phone) every
        row does - so a row-count budget paints twice the box height, the
        cursor walks below the visible area, and the list looks like it has
        stopped scrolling (reported 2026-12-01).

        Args:
            total: How many rows there are.
            viewport: The content-box height to work from (tests pass it in;
                None = the widget's own height, 0 before the first layout).
            width: The content-box width to measure wrapping at (same idea as
                ``viewport``; None = the widget's own width).
        """
        height = self.size.height if viewport is None else viewport
        if not height:
            return 0, total  # not laid out yet: render everything, window later
        width = self.content_size.width if width is None else width
        budget = max(1, height - self.chrome_lines(width, total))
        if cue:
            # The bottom cue needs its own line; reserving it HERE (and only
            # on the second pass, once we know the list windows) is what keeps
            # the cue from ever being clipped - the budget it computes against
            # already includes it.
            budget = max(1, budget - self._cue_line_count(width, total))
        heights = self.row_heights(width, total)
        if sum(heights) <= budget:
            self._window_start = 0
            return 0, total

        cursor = max(0, min(self.cursor, total - 1))
        # Remembered start, so stepping one row scrolls by one row instead of
        # re-centring the whole list under the cursor.
        start = max(0, min(self._window_start, cursor))
        end = start
        used = 0
        while end < total:
            # Rows up to AND INCLUDING the cursor are never dropped for
            # budget: a cursor nobody can see is the bug being fixed.
            if end > cursor and used + heights[end] > budget:
                break
            used += heights[end]
            end += 1
        # A remembered start that no longer leaves room for the cursor row
        # (rows grew when the screen narrowed): drop from the FRONT, so the
        # list scrolls instead of jumping.
        while start < cursor and used > budget:
            used -= heights[start]
            start += 1
        self._window_start = start
        return start, end

    def toggle(self) -> None:
        if self.on_other or self.on_cancel or not self.options:
            return
        row = self.options[self.cursor]
        if self.mode == "multi":
            row.selected = not row.selected
        else:
            for o in self.options:
                o.selected = False
            row.selected = True

    def type_char(self, ch: str) -> None:
        if self.on_other:
            i = self.text_cursor
            self.text = self.text[:i] + ch + self.text[i:]
            self.text_cursor = i + 1
            if self.mode == "single":
                # Single-select Other means "none of the above - my text":
                # the radio clears so the panel SHOWS what will be sent.
                # The pre-ticked recommendation is a nudge, not a commitment
                # (the user's report, 2026-12-18: they could not express
                # "Other" because space takes input, so the pre-tick rode
                # along with the typed text). Space on a choice re-ticks.
                # Multi keeps ticks + text - the 2026-11-29 pin.
                for o in self.options:
                    o.selected = False

    def backspace(self) -> None:
        if self.on_other and self.text_cursor > 0:
            i = self.text_cursor
            self.text = self.text[: i - 1] + self.text[i:]
            self.text_cursor = i - 1

    def _move_text_cursor(self, delta: int) -> None:
        """left/right: move the insertion point, clamped into the text."""
        self.text_cursor = max(0, min(len(self.text), self.text_cursor + delta))

    def _kill_before_cursor(self) -> None:
        """ctrl+u: delete the text BEFORE the cursor (the line-kill
        convention; with no text before it, nothing changes)."""
        self.text = self.text[self.text_cursor :]
        self.text_cursor = 0

    def _kill_word_before_cursor(self) -> None:
        """ctrl+w: delete the word (and trailing spaces) left of the cursor."""
        i = self.text_cursor
        while i > 0 and self.text[i - 1] == " ":
            i -= 1
        while i > 0 and self.text[i - 1] != " ":
            i -= 1
        self.text = self.text[:i] + self.text[self.text_cursor :]
        self.text_cursor = i

    def _delete_forward(self) -> None:
        """delete/forward-delete: the character AT the cursor."""
        i = self.text_cursor
        if i < len(self.text):
            self.text = self.text[:i] + self.text[i + 1 :]

    def answer(self) -> dict:
        """The answer: the ticked rows AND the typed text, never one of them."""
        if self.mode == "multi":
            selected = [o.label for o in self.options if o.selected]
        else:
            chosen = [o.label for o in self.options if o.selected]
            selected = chosen[0] if chosen else None
        return {"selected": selected, "text": self.text.strip()}

    # ── finishing ────────────────────────────────────────────────────────
    def confirm(self) -> None:
        self.post_message(self.Done(self.answer()))

    def cancel(self) -> None:
        """Close with no answer - what the Cancel row answers."""
        self.post_message(self.Done(None))

    # ── keys ─────────────────────────────────────────────────────────────
    def on_key(self, event) -> None:
        key = event.key
        if self.on_other and key in ("j", "k"):
            # While the cursor is in Other, j and k are TEXT: the vim
            # bindings below are for navigation, and a cursor in the text
            # field means typing (the user's report, 2026-12-18 - "jak"
            # navigated instead of typing).
            if event.character:
                self.type_char(event.character)
                event.stop()
                self.refresh()
            return
        if self.on_other and key in (
            "left", "right", "home", "end", "ctrl+a", "ctrl+e",
            "ctrl+u", "ctrl+w", "delete",
        ):
            # Text-cursor editing inside the Other buffer (2026-12-23: ctrl+u
            # fell through to the app and did nothing; left/right had no
            # insertion point to move). up/down still navigate rows.
            if key == "left":
                self._move_text_cursor(-1)
            elif key == "right":
                self._move_text_cursor(1)
            elif key in ("home", "ctrl+a"):
                self.text_cursor = 0
            elif key in ("end", "ctrl+e"):
                self.text_cursor = len(self.text)
            elif key == "ctrl+u":
                self._kill_before_cursor()
            elif key == "ctrl+w":
                self._kill_word_before_cursor()
            elif key == "delete":
                self._delete_forward()
            event.stop()
            self.refresh()
            return
        if key in ("up", "k"):
            self.move(-1)
        elif key in ("down", "j"):
            self.move(1)
        elif key == "space":
            self.type_char(" ") if self.on_other else self.toggle()
        elif key == "backspace":
            self.backspace()
        elif key == "enter":
            event.stop()
            self.cancel() if self.on_cancel else self.confirm()
            return
        elif event.character and event.character.isprintable():
            self.type_char(event.character)
        else:
            return  # escape and anything unhandled stay the app's business
        event.stop()
        self.refresh()

    def on_paste(self, event) -> None:
        """A terminal paste (cmd-V, voice dictation) arrives as ONE Paste
        event, never as keystrokes - the bracketed-paste markers are parsed
        by Textual before the widget sees anything, so on_key never fires.
        Feed the text through the same path as typing.

        Newlines and tabs become SPACES, not nothing: a row renders as one
        line, and deleting the separator ran the words together ("hello
        world" paste -> "helloworld", reported 2026-12-21 as corruption).
        Other control characters are still skipped, and type_char inserts at
        the text cursor, so a paste lands where the caret is.
        """
        if self.on_other:
            for ch in event.text.replace("\r\n", "\n"):
                if ch.isprintable():
                    self.type_char(ch)
                elif ch in "\r\n\t":
                    self.type_char(" ")
        event.stop()  # never leak to the app: the chat input is disabled
        self.refresh()

    # ── rendering ────────────────────────────────────────────────────────
    def render(self) -> str:
        rows = self._rows()
        start, end = self.window(len(rows))
        cue = ""
        if end < len(rows):
            # The list windows: reserve the cue's line and re-window so the
            # cue is painted, never clipped (two passes - the reservation
            # depends on whether windowing happens at all).
            start, end = self.window(len(rows), cue=True)
            if end < len(rows):
                cue = f"[dim]\u25be {len(rows) - end} more below (\u2193)[/dim]"
        head = f"[bold]{self.prompt}[/bold]"
        if start or end < len(rows):
            # Say that there is more: the window is silent otherwise, and a
            # list that looks complete but is not is how the cursor got lost.
            head += f" [dim]({start + 1}-{end} of {len(rows)})[/dim]"
        lines = [head, ""]
        lines += rows[start:end]
        if cue:
            lines.append(cue)
        lines += [""]
        if self.recommend_text:
            # Always painted, never windowed: the recommendation is the one
            # row that must survive a long list (a marker on a row can sit
            # outside the visible slice).
            lines.append(f"[cyan]{self.recommend_text}[/cyan]")
        lines.append(f"[dim]{self.hint}[/dim]")
        return "\n".join(lines)

    def _rows(self) -> list[str]:
        """Every row, in navigation order: the choices, Other, then Cancel."""
        rows = []
        if not self.options:
            rows.append("  [dim](no options)[/dim]")
        for i, o in enumerate(self.options):
            pointer = "▸" if i == self.cursor else " "
            if self.mode == "multi":
                # Escaped: Rich reads a bare "[x]" as a style tag and drops it.
                box = r"\[x]" if o.selected else "[ ]"
            else:
                box = "(•)" if o.selected else "( )"
            label = o.label.ljust(32)
            meta = f" [dim]{o.meta}[/dim]" if o.meta else ""
            row = f"{pointer} {box} {label}{meta}"
            rows.append(f"[reverse]{row}[/reverse]" if i == self.cursor else row)

        if self.allow_text:
            rows.append(self._render_other())
        rows.append(self._render_cancel())
        return rows

    def _render_other(self) -> str:
        pointer = "▸" if self.on_other else " "
        if self.on_other:
            # The caret marks the INSERTION point, not the end of the text
            # (left/right move it; typing inserts there).
            i = self.text_cursor
            if self.text:
                body = f"[cyan]{self.text[:i]}[/cyan]▌[cyan]{self.text[i:]}[/cyan]"
            else:
                body = "▌"
        elif self.text:
            body = f"[cyan]{self.text}[/cyan]"
        else:
            body = "[dim](type here)[/dim]"
        row = f"{pointer} Other: {body}"
        return f"[reverse]{row}[/reverse]" if self.on_other else row

    def _render_cancel(self) -> str:
        """An action row, so it carries no checkbox - nothing to tick."""
        pointer = "▸" if self.on_cancel else " "
        row = f"{pointer} Cancel"
        return f"[reverse]{row}[/reverse]" if self.on_cancel else row
