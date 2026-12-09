#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "textual>=0.85.0",
#     "pytest>=7.0.0",
#     "pytest-asyncio>=0.21.0",
# ]
# ///
"""Chat widget cap - integration tests.

Drives the REAL TUI with the REAL Agent against the built-in ``fake``
provider (``FakeOpenAIClient``): no network, no mock server - the fake IS
the model. Each message is a genuine turn through the agent loop, so this
tests what the user actually experiences: a long conversation whose chat
window stops growing.

``MAX_CHAT_MESSAGES`` is monkeypatched down to a handful so the test runs
in seconds instead of minutes. The trim loop is size-independent; the real
constant is covered by ``test_tui_widget_cap.py``.
"""

import asyncio

import pytest


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Isolated config dir: no MCP servers, skills or history from the real
    ~/.agent13 can leak into the run."""
    config_dir = tmp_path / "agent13-config"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text("# isolated empty config\n")
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(config_dir))


def _make_app():
    from agent13.fake import FakeOpenAIClient
    from ui.tui import AgentTUI

    return AgentTUI(
        client=FakeOpenAIClient(),
        model="fake",
        model_names=["fake"],
        provider="fake",
    )


async def _wait_turn_done(app, pilot, timeout=30.0):
    """Wait until the agent has finished the turn AND the queue is empty.

    Gates on the AGENT's state, never on a line the front-end printed (see
    the burn scar in AGENTS.md): a printed status line races the run loop.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        await pilot.pause()
        if app.agent.is_idle and not app.agent.has_pending_work:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("turn did not finish in time")


def _texts(chat):
    out = []
    for child in chat.children:
        render = getattr(child, "render", None)
        out.append(str(render()) if callable(render) else str(child))
    return out


async def _wait_chat_settled(pilot, chat, cap, expect=None, timeout=10.0):
    """Wait until the chat's tree has SETTLED, and return its widget count.

    A mount is ``await mount()`` then ``await _trim_chat()``, so a sample
    taken between those two awaits sees ``cap + 1`` - and the turn gate
    (``_wait_turn_done``) proves the AGENT is idle, never that the UI has
    finished rendering: a mount can still be in flight.

    Measured on this box with a deliberately slowed trim (the window widened
    to 50 ms): the gate returned with a mount in flight in 3 of 10 turns,
    sampling 7 widgets against a cap of 6 - and once 4 widgets, the newest
    mount not yet made. On macOS the window is sub-millisecond, which is why
    it never fires here; on the slow Windows box it is wide enough to hit
    unprompted (that is the reported flake). The invariant is "at or below
    the cap once the mount completes", so a single sample is a race in the
    TEST, not a cap bug.

    ``expect`` is a substring that must ALSO be visible: it is what stops the
    wait from returning early on a tree that is under the cap only because
    the newest widget has not been mounted yet.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        texts = _texts(chat)
        over = len(texts) > cap
        missing = expect is not None and not any(expect in t for t in texts)
        if not over and not missing:
            return len(texts)
        if asyncio.get_running_loop().time() >= deadline:
            why = []
            if over:
                why.append(f"{len(texts)} widgets > cap {cap}")
            if missing:
                why.append(f"{expect!r} not visible")
            raise AssertionError("chat never settled: " + "; ".join(why))
        await pilot.pause()
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_long_conversation_stops_growing_the_chat(isolated_config, monkeypatch):
    """After N real turns the chat holds at most the cap, and the messages
    that were dropped are still in the agent's history."""
    import ui.tui as tui_mod

    monkeypatch.setattr(tui_mod, "MAX_CHAT_MESSAGES", 6)

    app = _make_app()
    async with app.run_test() as pilot:
        await pilot.pause()
        chat = app.query_one("#chat")

        turns = 10
        for i in range(turns):
            await app._send_message(f"MSG-{i:02d}")
            await _wait_turn_done(app, pilot)

        # Let the tree settle before sampling: a mount that is still in
        # flight would show cap+1 (see _wait_chat_settled).
        await _wait_chat_settled(pilot, chat, 6, expect=f"MSG-{turns - 1:02d}")

        texts = _texts(chat)
        assert len(texts) <= 6, f"chat grew past the cap: {len(texts)} widgets"
        assert not any("MSG-00" in t for t in texts), "the oldest turn must be gone"
        assert any(f"MSG-{turns - 1:02d}" in t for t in texts), (
            "the newest turn must still be visible"
        )

        # The cap is display-only: every turn is still in the history.
        user_msgs = [
            m for m in app.agent.messages
            if m.get("role") == "user" and "MSG-" in str(m.get("content", ""))
        ]
        assert len(user_msgs) == turns, (
            f"history lost messages: {len(user_msgs)} of {turns}"
        )


@pytest.mark.asyncio
async def test_rebuild_restores_the_full_conversation(isolated_config, monkeypatch):
    """/rebuild is the escape hatch: it materialises every message again."""
    import ui.tui as tui_mod

    monkeypatch.setattr(tui_mod, "MAX_CHAT_MESSAGES", 6)

    app = _make_app()
    async with app.run_test() as pilot:
        await pilot.pause()
        chat = app.query_one("#chat")

        turns = 10
        for i in range(turns):
            await app._send_message(f"MSG-{i:02d}")
            await _wait_turn_done(app, pilot)

        capped = await _wait_chat_settled(pilot, chat, 6, expect=f"MSG-{turns - 1:02d}")

        await app._rebuild_chat()
        await pilot.pause()

        rebuilt = len(list(chat.children))
        assert rebuilt > capped, (
            f"/rebuild must show the full history ({rebuilt} vs {capped})"
        )
        texts = _texts(chat)
        assert any("MSG-00" in t for t in texts), (
            "/rebuild must bring the oldest turn back"
        )


@pytest.mark.asyncio
async def test_a_trim_in_flight_is_not_read_as_a_cap_violation(
    isolated_config, monkeypatch
):
    """A mount that has not finished trimming must not read as cap+1.

    ``_safe_mount`` awaits ``mount()`` then awaits ``_trim_chat()``, so the
    tree holds cap+1 while the trim runs, and the turn gate proves only that
    the AGENT is idle. Slowing the trim to 50 ms widens that window past the
    poll interval - the condition the Windows box meets unprompted. Sampled
    directly, the two tests above fail here (measured: 5 runs out of 5, with
    the reported ``assert 7 <= 6``); through ``_wait_chat_settled`` they pass.
    """
    import ui.tui as tui_mod
    from ui.tui import AgentTUI

    monkeypatch.setattr(tui_mod, "MAX_CHAT_MESSAGES", 6)

    original_trim = AgentTUI._trim_chat

    async def slow_trim(self):
        await asyncio.sleep(0.05)
        await original_trim(self)

    monkeypatch.setattr(AgentTUI, "_trim_chat", slow_trim)

    app = _make_app()
    async with app.run_test() as pilot:
        await pilot.pause()
        chat = app.query_one("#chat")

        turns = 10
        for i in range(turns):
            await app._send_message(f"MSG-{i:02d}")
            await _wait_turn_done(app, pilot)

        count = await _wait_chat_settled(pilot, chat, 6, expect=f"MSG-{turns - 1:02d}")
        assert count <= 6


# ── Resume (--continue / /load) ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_continue_resumes_with_the_recent_window(
    isolated_config, monkeypatch, tmp_path
):
    """--continue shows the recent window, not the whole history.

    The reported bug: resuming pumped every message of the save into the
    chat window. This runs the REAL resume path - ``_load_auto_save`` ->
    ``load_context`` -> ``_replay_loaded_messages`` - on a save written by
    real turns.
    """
    import ui.tui as tui_mod
    from agent13.persistence import save_context

    monkeypatch.setattr(tui_mod, "MAX_CHAT_MESSAGES", 6)

    # A real session (real turns through the fake model), then saved.
    app = _make_app()
    async with app.run_test() as pilot:
        await pilot.pause()
        turns = 10
        for i in range(turns):
            await app._send_message(f"MSG-{i:02d}")
            await _wait_turn_done(app, pilot)

        save_path = tmp_path / "resume.ctx"
        save_context(app.agent, save_path)
        saved_count = len(app.agent.messages)
        assert saved_count > 6, "the save must be longer than the cap"

    # A fresh TUI resuming it, exactly as --continue does.
    monkeypatch.setattr(tui_mod, "find_latest_auto_save", lambda *a, **k: save_path)
    resumed = _make_app()
    resumed._continue_session = True

    async with resumed.run_test() as pilot:
        chat = resumed.query_one("#chat")
        # The footer is the LAST thing the replay mounts, after its own trim,
        # so waiting for it is waiting for the replay to finish. The old gate
        # ("more than zero widgets") could fire mid-replay and sample a tree
        # that was under the cap only because the mounts had not happened yet.
        await _wait_chat_settled(
            pilot, chat, 6, expect=f"{saved_count} messages in history"
        )

        texts = _texts(chat)
        widgets = len(list(chat.children))
        assert widgets <= 6, f"resume ignored the cap: {widgets} widgets"
        assert not any("MSG-00" in t for t in texts), (
            "the oldest turn must be off screen"
        )
        assert any(f"MSG-{turns - 1:02d}" in t for t in texts), (
            "the newest turn must be visible"
        )
        assert any(f"{saved_count} messages in history" in t for t in texts), (
            f"the footer must say how much history there is: {texts!r}"
        )

        # The window is display-only: the model still has the whole session.
        assert len(resumed.agent.messages) == saved_count
