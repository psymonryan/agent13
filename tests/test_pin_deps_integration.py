#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "pytest>=7.0.0",
# ]
# ///
"""utils/pin_deps.py - integration tests against the REAL repo, lock and wheel.

Nothing is stubbed here: this runs the actual generator against the actual
uv.lock, and builds the actual wheel to read the metadata a user's installer
will read.

Why the wheel, and not just pyproject: `Requires-Dist` in the built METADATA
is the ONLY thing `uv tool install --force <wheel>` ever sees. pyproject can
be perfectly pinned and the wheel still wrong if the generator's output never
reaches it. So the last test reads the artifact.

The regression this exists for: 0.7.0 shipped `openai==3.13.0` plus 9
unpinned names and no httpx2 pin at all, httpx2 floated to 2.17.0 four days
after the release, and every fresh install died at startup.
"""

import subprocess
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PIN_DEPS = REPO_ROOT / "utils" / "pin_deps.py"


def _pins_from_pyproject() -> list[str]:
    """The committed dependency array, as written."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line == "dependencies = [")
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "]")
    return [line.strip().strip('",') for line in lines[start + 1 : end]]


def _wheel_metadata(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        return zf.read(name).decode("utf-8").splitlines()


def test_the_committed_pins_match_the_lock():
    """`--check` must pass on the tree as committed.

    Invoked with --frozen deliberately: a bare `uv run` would update uv.lock
    to match pyproject first, letting a hand-edited pin agree with itself.
    """
    result = subprocess.run(
        ["uv", "run", "--frozen", str(PIN_DEPS), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, (
        f"pin check failed:\n{result.stdout}\n{result.stderr}"
    )
    assert "pins are current" in result.stdout


def test_the_closure_is_pinned_not_just_the_direct_deps():
    """The whole point: a released wheel must not float anything.

    Counted rather than sampled, because the failure mode is a MISSING pin,
    not a wrong one - 0.7.0's metadata looked perfectly healthy.
    """
    pins = _pins_from_pyproject()
    assert len(pins) > 40, f"only {len(pins)} pins; the closure is ~50"
    unpinned = [p for p in pins if "==" not in p]
    assert not unpinned, f"unpinned entries in the shipped closure: {unpinned}"


def test_httpx2_is_pinned():
    """The specific dependency that broke 0.7.0.

    It is openai's transport, nothing imports it, and it is the reason a
    transitive can kill a release.
    """
    pins = _pins_from_pyproject()
    assert any(p.startswith("httpx2==") for p in pins), pins


def test_a_platform_marker_reaches_the_shipped_array():
    """pywin32 is Windows-only; without its marker every other platform breaks."""
    pins = _pins_from_pyproject()
    pywin32 = [p for p in pins if p.startswith("pywin32")]
    assert pywin32, "pywin32 is not pinned at all"
    assert "sys_platform == 'win32'" in pywin32[0], pywin32[0]


def test_the_built_wheel_pins_every_runtime_requirement(tmp_path):
    """The artifact, not the manifest - this is what an installer reads."""
    result = subprocess.run(
        ["uv", "build", "--wheel", "-o", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, f"wheel build failed:\n{result.stderr}"

    wheel = next(tmp_path.glob("agent13-*.whl"))
    requires = [
        line for line in _wheel_metadata(wheel) if line.startswith("Requires-Dist:")
    ]

    # Every requirement is an exact pin, and the count matches what pyproject
    # declares - so the generated array really did reach the artifact.
    assert len(requires) == len(_pins_from_pyproject())
    loose = [r for r in requires if "==" not in r]
    assert not loose, f"unpinned runtime requirements in the wheel: {loose}"

    httpx2 = [r for r in requires if "httpx2==" in r]
    assert httpx2, "the wheel does not pin httpx2"
    pywin32 = [r for r in requires if "pywin32" in r]
    assert pywin32 and "sys_platform == 'win32'" in pywin32[0], pywin32
