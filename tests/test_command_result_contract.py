"""Contract tests for CommandResult.data (the DATA_FIELDS declaration).

The CommandResult analogue of the EVENT_FIELDS contract in agent13/events.py:
the dict's key set is declared in ONE place, construction validates it, and
``field()`` is the checked read. These tests pin the table, the validator,
the reader, and the two source-shape facts the declaration depends on:
every construction site writes declared keys only, and no front-end reads
``.data.get(``/``.data[`` any more.
"""

import ast
import pathlib

import pytest

from agent13.commands import DATA_FIELDS, CommandResult

# The declared keys, pinned exactly: adding a key without a census, or
# dropping one, fails here first. `model` was dropped 2026-12-15 (written by
# /model's switch path, read by nothing). The 2026-12-15 census's nine
# write-only keys were ALL PRUNED the same day (zero front-end readers each;
# see the KNOWN DEBT note in commands.py) - WRITE_ONLY is gone with them.
DECLARED = {
    "agent_message", "base_url", "clear_mode", "current", "load_path",
    "mcp_action", "mcp_configure", "models", "prompt_picker", "providers",
    "snippet_added", "snippet_removed", "snippet_text", "tools_configure",
    "user_text",
}


class TestTable:
    def test_declared_set_is_exact(self):
        assert set(DATA_FIELDS) == DECLARED

    def test_model_key_is_gone(self):
        assert "model" not in DATA_FIELDS

    def test_all_keys_are_presence_optional(self):
        # data={} is valid for every command; nothing is required today.
        assert all(v is False for v in DATA_FIELDS.values())


class TestConstructionValidation:
    def test_undeclared_key_raises_with_actionable_message(self):
        with pytest.raises(ValueError) as ei:
            CommandResult(True, "x", {"mcpconfigure": True})
        msg = str(ei.value)
        assert "mcpconfigure" in msg
        assert "mcp_configure" in msg  # names the declared near-miss

    def test_declared_keys_construction_ok(self):
        r = CommandResult(True, "x", {"mcp_action": "connect", "clear_mode": "all"})
        assert r.field("mcp_action") == "connect"

    def test_empty_data_is_valid(self):
        r = CommandResult(False, "usage")
        assert r.data == {}
        assert r.field("base_url") is None

    def test_model_write_is_gone_from_the_source(self):
        src = pathlib.Path("agent13/commands.py").read_text(encoding="utf-8")
        assert 'data={"model": model}' not in src


class TestFieldRead:
    def test_field_raises_for_undeclared_key(self):
        r = CommandResult(True, "x", {"base_url": "u"})
        with pytest.raises(KeyError) as ki:
            r.field("base_Url")
        assert "base_url" in str(ki.value)  # names what IS declared

    def test_field_returns_present_value(self):
        r = CommandResult(True, "x", {"base_url": "http://u"})
        assert r.field("base_url") == "http://u"

    def test_field_default_for_absent_declared_key(self):
        r = CommandResult(True, "x", {})
        assert r.field("current", "") == ""
        assert r.field("models") is None


def _constructed_data_keys():
    """AST scan: every CommandResult(...) in the product trees, data given
    positionally (3rd arg) or as a keyword, dict-literal keys only."""
    found = {}
    for tree_path in ["agent13/commands.py", "ui/tui.py", "agent13/repl.py",
                      "agent13/core.py", "tools/command.py"]:
        p = pathlib.Path(tree_path)
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(
                node.func, "id", getattr(node.func, "attr", "")
            ) == "CommandResult":
                dnode = node.args[2] if len(node.args) >= 3 else None
                for kw in node.keywords:
                    if kw.arg == "data":
                        dnode = kw.value
                if isinstance(dnode, ast.Dict):
                    for k in dnode.keys:
                        if isinstance(k, ast.Constant):
                            found.setdefault(k.value, []).append(
                                f"{tree_path}:{node.lineno}"
                            )
    return found


class TestCensusPins:
    def test_every_constructed_key_is_declared(self):
        found = _constructed_data_keys()
        undeclared = {k: v for k, v in found.items() if k not in DATA_FIELDS}
        assert not undeclared, f"undeclared writes: {undeclared}"

    def test_census_actually_found_the_keys(self):
        # Guard against the scan silently finding nothing (a renamed class
        # would empty `found` and make the test above vacuous). 15 after the
        # 2026-12-15 write-only prune (was >= 20 with the nine debt keys).
        assert len(_constructed_data_keys()) >= 15

    @pytest.mark.parametrize("frontend", ["ui/tui.py", "agent13/repl.py"])
    def test_no_frontend_reads_undeclared_shape(self, frontend):
        src = pathlib.Path(frontend).read_text(encoding="utf-8")
        assert ".data.get(" not in src, f"{frontend} still reads .data.get("
        assert ".data[" not in src, f"{frontend} still reads .data[...]"
