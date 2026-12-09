#!/usr/bin/env python3
"""Pin the full runtime dependency closure into pyproject.toml.

Why this exists
---------------
A wheel's METADATA is the only thing an installer ever reads. `uv tool
install --force <wheel>` - what `agent13 --update` runs - re-resolves from
scratch and never sees uv.lock, so any unpinned dependency floats to
whatever is latest on the day the *user* installs, not the day we tested.

That is exactly how 0.7.0 broke. httpx2 is openai's transport, a
transitive we never pinned; it floated to 2.17.0 four days after 0.7.0
shipped, 2.17 rejects the httpx.Timeout that 2.16 had accepted, and every
fresh install died at startup with a TypeError from create_client - while
the whole suite stayed green, because CI installs from the lock.

So the shipped wheel pins the whole runtime closure, and dev, CI and the
user resolve one identical set. Release 0.7.0 shipped `openai==3.13.0`
plus 10 floating names; a released wheel must not float anything.

Two lists, two jobs
-------------------
`[tool.agent13] roots` (hand-written, in pyproject.toml)
    What agent13 actually imports. This is the intent, and it is the ONLY
    hand-maintained list. A root may carry its own specifier when the pin
    is deliberate and must survive an upgrade - `openai==3.13.0` stays put,
    while a bare `textual` is free to float up.

`[project.dependencies]` (generated, in pyproject.toml)
    The full resolved closure, every entry an exact `==` pin, regenerated
    from uv.lock. Never edit it by hand; it has no author.

Usage
-----
    uv run utils/pin_deps.py                    # rewrite the pins from uv.lock
    uv run --frozen utils/pin_deps.py --check   # exit 1 if stale; see the note below
    uv run utils/pin_deps.py --upgrade          # re-resolve from the roots, then re-pin

`--check` MUST be invoked with `--frozen`. A bare `uv run` updates uv.lock
to match pyproject.toml before the script starts, so a hand-edited pin
would rewrite the lock and then agree with itself.

To ADD or REMOVE a dependency: edit the roots list, then run `--upgrade`.

Dev dependencies are deliberately NOT pinned: a user never installs them.

Platform markers are copied VERBATIM. Dropping `; sys_platform == 'win32'`
from pywin32 would make every macOS and Linux install try to build a
Windows-only package.
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = REPO_ROOT / "pyproject.toml"

# The array we own. Prose above it is hand-written and never touched.
BLOCK_START = re.compile(r"^dependencies = \[$")
BLOCK_END = re.compile(r"^\]$")

# `name==version` plus an optional `; marker` clause, as uv export emits it.
REQUIREMENT = re.compile(
    r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>[^;\s]+)(?P<marker>\s*;.*)?$"
)
# The same, for a root, where the specifier is optional.
ROOT = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)(?P<spec>[^;]*)(?P<marker>\s*;.*)?$")


class PinError(Exception):
    """A condition that must stop the run rather than write a bad file."""


def run_uv(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run uv in the repo root. Raises PinError unless check is False."""
    try:
        result = subprocess.run(
            ["uv", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment guard
        raise PinError(
            "uv is not on PATH; run this via `uv run utils/pin_deps.py`"
        ) from exc
    if check and result.returncode != 0:
        raise PinError(f"`uv {' '.join(args)}` failed:\n{result.stderr.strip()}")
    return result


def current_text() -> str:
    return PYPROJECT.read_text(encoding="utf-8")


def read_roots() -> list[str]:
    """The hand-maintained intent list, from [tool.agent13] roots."""
    try:
        data = tomllib.loads(current_text())
    except tomllib.TOMLDecodeError as exc:
        raise PinError(f"pyproject.toml is not valid TOML: {exc}") from exc
    roots = data.get("tool", {}).get("agent13", {}).get("roots")
    if not roots:
        raise PinError("no `[tool.agent13] roots = [...]` list found in pyproject.toml")
    return [str(r) for r in roots]


def root_names(roots: list[str]) -> set[str]:
    names = set()
    for root in roots:
        match = ROOT.match(root.strip())
        if not match:
            raise PinError(f"unparseable root in [tool.agent13] roots: {root!r}")
        names.add(match.group("name").lower().replace("_", "-"))
    return names


def export_requirements(frozen: bool = False) -> list[str]:
    """The runtime closure as pinned requirement strings, markers included.

    Reads uv.lock through `uv export`, which is the only supported way to
    get the resolution WITH the markers that make it correct per platform.
    """
    args = ["export", "--no-hashes", "--no-dev", "--format", "requirements-txt"]
    if frozen:
        args.append("--frozen")
    output = run_uv(args).stdout

    requirements: list[str] = []
    seen: dict[str, str] = {}
    for raw in output.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue  # comments, blanks, and the editable self-reference
        match = REQUIREMENT.match(line)
        if not match:
            raise PinError(f"unexpected line from `uv export`: {line!r}")

        name = match.group("name").lower().replace("_", "-")
        # A single `==` cannot express one package at two versions under
        # different markers. If the lock ever forks that way, stop rather
        # than silently drop one side of it.
        if name in seen:
            raise PinError(
                f"{name} appears twice in the lock ({seen[name]} and {line}); "
                "a single '==' pin cannot express two versions under different markers"
            )
        seen[name] = line
        requirements.append(line)

    if not requirements:
        raise PinError(
            "`uv export` produced no requirements; refusing to write an empty block"
        )
    return requirements


def render_block(requirements: list[str]) -> list[str]:
    """The `dependencies = [...]` lines, one pin per line, sorted."""
    body = [f'    "{req}",' for req in sorted(requirements, key=str.lower)]
    return ["dependencies = [", *body, "]"]


def find_block(lines: list[str]) -> tuple[int, int]:
    """(start, end) line indices of the dependencies array, inclusive."""
    start = next((i for i, line in enumerate(lines) if BLOCK_START.match(line)), None)
    if start is None:
        raise PinError(f"no `dependencies = [` line found in {PYPROJECT}")
    end = next(
        (i for i in range(start + 1, len(lines)) if BLOCK_END.match(lines[i])), None
    )
    if end is None:
        raise PinError(
            f"the dependencies array in {PYPROJECT} is never closed with `]`"
        )
    return start, end


def updated_text(text: str, block: list[str]) -> str:
    """text with only the dependency lines inside the array replaced."""
    lines = text.splitlines()
    start, end = find_block(lines)
    return "\n".join([*lines[:start], *block, *lines[end + 1 :]]) + "\n"


def check() -> int:
    """Report staleness without writing. Returns a process exit code.

    Invoke as `uv run --frozen utils/pin_deps.py --check`. A bare `uv run`
    updates uv.lock to match pyproject.toml BEFORE this script starts, so a
    hand-edited pin would rewrite the lock and then agree with itself.
    """
    # 1. The committed pins must be the lock's closure, verbatim. This runs
    #    before the lock-freshness check because its remedy - regenerate the
    #    pins - is the right one when the array and the lock disagree, and
    #    because it names the exact line. (`uv lock` would instead accept a
    #    hand-edited pin, which is the wrong advice for a generated array.)
    text = current_text()
    requirements = export_requirements(frozen=True)
    block = render_block(requirements)
    expected = updated_text(text, block)
    if text.splitlines() != expected.splitlines():
        print("pins are STALE against uv.lock:", file=sys.stderr)
        for line in difflib.unified_diff(
            text.splitlines(),
            expected.splitlines(),
            "pyproject.toml",
            "expected",
            lineterm="",
        ):
            print(line, file=sys.stderr)
        print("\nRun: uv run utils/pin_deps.py", file=sys.stderr)
        return 1

    # 2. The lock itself must be in step with pyproject, or the comparison
    #    above was made against a resolution that no longer applies.
    lock = run_uv(["lock", "--check"], check=False)
    if lock.returncode != 0:
        print("uv.lock is OUT OF DATE with pyproject.toml:", file=sys.stderr)
        print((lock.stderr or lock.stdout).strip(), file=sys.stderr)
        print("\nRun: uv run utils/pin_deps.py --upgrade", file=sys.stderr)
        return 1

    # 3. A root that never reaches the closure is a dependency that does not
    #    exist - usually a typo, or a removal that only half happened.
    declared = {
        REQUIREMENT.match(req).group("name").lower().replace("_", "-")
        for req in requirements
    }
    missing = sorted(root_names(read_roots()) - declared)
    if missing:
        print(
            "these roots are not in the resolved closure: " + ", ".join(missing),
            file=sys.stderr,
        )
        return 1

    print(f"pins are current with uv.lock ({len(block) - 2} pinned)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pin the runtime dependency closure into pyproject.toml from uv.lock."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report whether the committed pins match uv.lock; write nothing",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="re-resolve the closure from [tool.agent13] roots, then re-pin",
    )
    args = parser.parse_args(argv)

    try:
        if args.check:
            return check()

        if args.upgrade:
            # Put the roots back in as the only requirement, so the resolver
            # is free to move anything that is not deliberately pinned.
            roots = read_roots()
            PYPROJECT.write_text(
                updated_text(current_text(), render_block(roots)), encoding="utf-8"
            )
            print(f"re-resolving from {len(roots)} roots...")
            run_uv(["lock", "--upgrade"])

        block = render_block(export_requirements())
        text = current_text()
        new_text = updated_text(text, block)
        if new_text == text:
            print(f"pins already current ({len(block) - 2} pinned)")
            return 0

        PYPROJECT.write_text(new_text, encoding="utf-8")
        # uv.lock records the project's OWN dependency list, so it now names
        # the roots where pyproject names pins. Re-resolve so the two agree:
        # the pins are exact, so this cannot move a version, but without it
        # `--check` reports the lock as stale (and --upgrade always lands here,
        # because it writes the roots in first).
        run_uv(["lock"])
        print(f"pinned {len(block) - 2} requirements into {PYPROJECT.name}")
        return 0
    except PinError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
