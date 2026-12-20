"""API-context reasoning strip: /remove-api-reasoning + [context] config.

The command follows the /thinking and /toolview convention: on|off set it for
the session, pin|unpin keep it for the project, and a bare invocation REPORTS
(it used to toggle). Startup precedence is the usual one - explicit flag >
per-project pin > config default.

This is the API-context switch, not the widget fold: /thinking folds what is
on screen, this decides what the model is sent on the next turn.
"""

import pytest

from agent13 import commands as C
from agent13.cli import _resolve_setting
from agent13.config import get_config, reset_config
from agent13.fileio import ConfigFileError
from agent13.pins import (
    get_pinned_remove_api_reasoning,
    pin_remove_api_reasoning,
)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Isolate the pins file, the config dir and the project dir.

    The status path reads the REAL pins file and the cached config, so a
    project pin or a previously-loaded config would leak into the assertions.
    Pins live in the project's own ``.agent13/pins.toml``, so the cwd must be
    a temp dir as well or a pin written here would land in the repo.
    """
    monkeypatch.setenv("AGENT13_CONFIG_DIR", str(tmp_path / "config"))
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)
    reset_config()
    yield
    reset_config()


class _Agent:
    """A stand-in carrying only what this command reads."""

    def __init__(self, remove_reasoning=False):
        self.remove_reasoning = remove_reasoning


def _run(args, remove_reasoning=False, agent=None):
    agent = agent if agent is not None else _Agent(remove_reasoning)
    return C.execute_remove_api_reasoning(agent, args), agent


class TestForms:
    def test_on_strips(self):
        result, agent = _run("on")
        assert result.success is True
        assert agent.remove_reasoning is True
        assert "stripped between turns" in result.message

    def test_off_preserves(self):
        result, agent = _run("off", remove_reasoning=True)
        assert result.success is True
        assert agent.remove_reasoning is False
        assert "preserved between turns" in result.message

    def test_bare_reports_instead_of_toggling(self):
        # The behaviour change: a bare invocation used to FLIP the setting.
        result, agent = _run("")
        assert result.success is True
        assert "Remove API reasoning: off" in result.message
        assert agent.remove_reasoning is False

        result, agent = _run("", remove_reasoning=True)
        assert "Remove API reasoning: on" in result.message
        assert agent.remove_reasoning is True

    def test_bare_shows_pin_and_config_default(self):
        result, _ = _run("")
        assert "Pinned for this project: no" in result.message
        assert "Config default: off" in result.message
        # The display-only sibling is named, because the two are confused.
        assert "/thinking" in result.message

    def test_bare_shows_the_pinned_value(self):
        pin_remove_api_reasoning(True)
        result, _ = _run("")
        assert "Pinned for this project: on" in result.message

    def test_invalid_argument_teaches(self):
        result, agent = _run("maybe", remove_reasoning=True)
        assert result.success is False
        assert "Usage: /remove-api-reasoning" in result.message
        assert "Current: on" in result.message
        # The setting is untouched by a bad argument.
        assert agent.remove_reasoning is True

    def test_unknown_argument_lists_the_valid_forms(self):
        result, _ = _run("maybe")
        for form in ("on", "off", "pin", "unpin"):
            assert form in result.message


class TestPin:
    def test_pin_round_trip(self):
        # ONE agent throughout: pin pins the CURRENT value, so a fresh agent
        # would pin its own default instead of the setting under test.
        agent = _Agent()
        _run("on", agent=agent)
        result = _run("pin", agent=agent)[0]
        assert result.success is True
        assert get_pinned_remove_api_reasoning() is True

        result = _run("unpin", agent=agent)[0]
        assert result.success is True
        assert get_pinned_remove_api_reasoning() is None

    def test_pinning_off_is_a_real_pin(self):
        # False is a value, not "no pin" - the distinction the bool helpers
        # exist to keep (a False pin must beat a config default of true).
        agent = _Agent(remove_reasoning=True)
        _run("off", agent=agent)
        result = _run("pin", agent=agent)[0]
        assert result.success is True
        assert get_pinned_remove_api_reasoning() is False
        assert "Pinned 'off'" in result.message

    def test_unpin_without_a_pin_reports_cleanly(self):
        result, _ = _run("unpin")
        assert result.success is False
        assert "No remove-api-reasoning pin" in result.message


class TestPrecedence:
    """The rule every pinned setting follows: flag > pin > config default."""

    def test_explicit_flag_wins_over_pin_and_config(self):
        assert _resolve_setting(True, False, False) is True
        assert _resolve_setting(False, True, True) is False

    def test_pin_wins_over_config(self):
        assert _resolve_setting(None, True, False) is True
        assert _resolve_setting(None, False, True) is False

    def test_config_is_the_fallback(self):
        assert _resolve_setting(None, None, True) is True
        assert _resolve_setting(None, None, False) is False


class TestConfigKey:
    def _write(self, tmp_path, body):
        config_dir = tmp_path / "config"
        config_dir.mkdir(exist_ok=True)
        (config_dir / "config.toml").write_text(body)
        reset_config()
        return get_config()

    def test_context_key_is_read(self, tmp_path):
        cfg = self._write(tmp_path, "[context]\nremove_reasoning = true\n")
        assert cfg.remove_reasoning is True

    def test_absent_key_defaults_to_off(self, tmp_path):
        cfg = self._write(tmp_path, "[ui]\ncursor_blink = false\n")
        assert cfg.remove_reasoning is False

    def test_bad_type_fails_fast(self, tmp_path):
        with pytest.raises(ConfigFileError) as exc:
            self._write(tmp_path, '[context]\nremove_reasoning = "yes"\n')
        assert "remove_reasoning" in str(exc.value)
        assert "[context]" in str(exc.value)
