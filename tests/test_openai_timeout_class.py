"""An openai client must be built with the SDK's OWN Timeout class.

Bug (2026-12-01): ``config.create_client`` and ``vision.describe_image`` both
passed a legacy ``httpx.Timeout`` into ``AsyncOpenAI``. openai 3.x talks to
**httpx2**, which accepted the foreign object until 2.16 only by coercing it -
and the coercion was itself broken: the client ended up holding
``httpx.Timeout`` objects where floats belong (``client._client.timeout.read``
WAS an ``httpx.Timeout``, which is why the old assertions read
``timeout.read.read``). httpx2 2.17 rejects it outright:

    TypeError: Invalid timeout: expected a number, ``None``, a tuple or
    ``httpx2.Timeout``, got <class 'httpx.Timeout'>

That crashed every startup for a fresh ``uv tool install`` (which resolves
httpx2 unpinned) while the dev tree and CI stayed green on the httpx2 2.16.2
that ``uv.lock`` pins. Fix: ``from openai import Timeout`` - ``openai.Timeout``
IS ``httpx2.Timeout``, resolved by the SDK, so it cannot drift with whichever
HTTP library openai uses next.

Why the source-shape pin below exists, and why a behavioural test cannot
replace it: on httpx2 2.16 the WRONG class still produced a working client, so
every runtime assertion passed. Only the shipped environment caught it. The pin
fails on any httpx2 version, which is the point.
"""

import io
import tokenize
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Every module that can construct an openai client.
PRODUCT_DIRS = ("agent13", "tools", "ui")


def _product_sources():
    for d in PRODUCT_DIRS:
        for path in sorted((REPO_ROOT / d).rglob("*.py")):
            yield path


def _foreign_timeout_sites(source: str) -> dict:
    """``{line number: line text}`` where ``httpx.Timeout`` is really USED.

    Tokenised, not grepped: the modules that explain this bug in their comments
    and docstrings would otherwise trip their own guard (measured - the first
    version of this pin reported four comment lines as offenders). Comments and
    string literals are skipped, so only executable code counts, and ``httpx2``
    is a different NAME token so it never matches.
    """
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    sites = {}
    for i in range(len(tokens) - 2):
        tok, dot, name = tokens[i], tokens[i + 1], tokens[i + 2]
        if (
            tok.type == tokenize.NAME
            and tok.string == "httpx"
            and dot.type == tokenize.OP
            and dot.string == "."
            and name.type == tokenize.NAME
            and name.string == "Timeout"
        ):
            sites[tok.start[0]] = tok.line.strip()
    return sites


class TestNoForeignTimeoutAnywhere:
    """The repo-wide guard: no product module builds an ``httpx.Timeout``."""

    def test_no_product_module_constructs_an_httpx_timeout(self):
        """The rule, stated once, for every module - not just the two that broke.

        An ``httpx.Timeout`` is only meaningful to a client from the ``httpx``
        package, and the product builds none: every client here is openai's
        (which uses httpx2) or a bare ``httpx.get``/``httpx.stream`` call that
        takes a number. If a genuine httpx client ever needs one, narrow this
        pin to the openai call sites rather than deleting it - the failure it
        guards cost every fresh install a crash at startup.
        """
        offenders = []
        for path in _product_sources():
            for lineno, line in _foreign_timeout_sites(
                path.read_text(encoding="utf-8")
            ).items():
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line}")
        assert offenders == [], (
            "an httpx.Timeout is being constructed in product code - it must not "
            "be handed to an openai client (use openai.Timeout). Offenders:\n"
            + "\n".join(offenders)
        )

    def test_the_pin_fires_on_the_exact_line_that_broke(self):
        """Mutation check: without this a typo'd matcher stays silently green."""
        assert _foreign_timeout_sites("timeout=httpx.Timeout(connect=1.0)\n") == {
            1: "timeout=httpx.Timeout(connect=1.0)"
        }

    def test_the_pin_ignores_comments_strings_and_lookalikes(self):
        """The three ways a naive grep gives a false positive."""
        # The explanation in config.py/vision.py names the class in comments.
        assert _foreign_timeout_sites("# we used to pass httpx.Timeout here\n") == {}
        # ... and in the TypeError text quoted in a docstring.
        assert _foreign_timeout_sites('msg = "got <class \'httpx.Timeout\'>"\n') == {}
        # The fixed form, and the module that actually owns the class.
        assert _foreign_timeout_sites("timeout=Timeout(connect=1.0)\n") == {}
        assert _foreign_timeout_sites("t = httpx2.Timeout(1.0)\n") == {}
        assert _foreign_timeout_sites("resp = httpx.get(url, timeout=60)\n") == {}


class TestCreateClientUsesTheSdkTimeout:
    """``create_client`` hands the SDK a class the SDK itself resolved."""

    def test_the_client_holds_the_sdks_own_timeout_class(self):
        import openai

        from agent13.config import create_client

        client = create_client("https://api.example.com/v1", "test-key")
        timeout = client._client.timeout
        assert isinstance(timeout, openai.Timeout)
        assert not isinstance(timeout, __import__("httpx").Timeout)

    def test_every_phase_is_a_plain_float(self):
        """The coercion bug left foreign objects where the numbers belong.

        This is the assertion the old suite could not make: on httpx2 2.16
        ``timeout.read`` came back as an ``httpx.Timeout``, so the tests read
        ``timeout.read.read`` instead - encoding the workaround.
        """
        from agent13.config import create_client

        timeout = create_client(
            "https://api.example.com/v1",
            "test-key",
            read_timeout=4800.0,
            connect_timeout=60.0,
        )._client.timeout
        assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (
            60.0,
            4800.0,
            600.0,
            600.0,
        )
        for phase in ("connect", "read", "write", "pool"):
            assert isinstance(getattr(timeout, phase), float), phase


class TestVisionClientUsesTheSdkTimeout:
    """The second site: the sidecar client built per image description."""

    @pytest.mark.asyncio
    async def test_describe_image_builds_its_client_with_the_sdk_timeout(self):
        import openai

        from agent13.vision import describe_image

        captured = {}

        def _factory(**kwargs):
            captured.update(kwargs)
            client = MagicMock()
            client.chat.completions.create = AsyncMock(
                return_value=SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content="described"))
                    ]
                )
            )
            return client

        provider = SimpleNamespace(
            api_base="http://localhost:8012/v1",
            connect_timeout=15.0,
            read_timeout=1200.0,
            get_api_key=lambda: "none",
        )

        with patch.object(openai, "AsyncOpenAI", _factory):
            text = await describe_image(
                provider, "vision-model", "data:image/png;base64,AAAA", "what is this?"
            )

        assert text == "described"
        timeout = captured["timeout"]
        assert isinstance(timeout, openai.Timeout), (
            "the vision client must be built with openai.Timeout - an "
            "httpx.Timeout here crashes on httpx2 2.17"
        )
        assert timeout.connect == 15.0
        assert timeout.read == 1200.0

    @pytest.mark.asyncio
    async def test_describe_image_still_sends_the_image(self):
        """The construction fix must not disturb the request it was wrapping."""
        import openai

        from agent13.vision import describe_image

        captured = {}

        def _factory(**kwargs):
            client = MagicMock()

            async def _create(**call_kwargs):
                captured.update(call_kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
                )

            client.chat.completions.create = _create
            return client

        provider = SimpleNamespace(
            api_base="http://localhost:8012/v1",
            connect_timeout=15.0,
            read_timeout=1200.0,
            get_api_key=lambda: "none",
        )

        with patch.object(openai, "AsyncOpenAI", _factory):
            await describe_image(
                provider, "vision-model", "data:image/png;base64,AAAA", "what is this?"
            )

        assert captured["model"] == "vision-model"
        blocks = captured["messages"][0]["content"]
        assert blocks[0]["text"] == "what is this?"
        assert blocks[1]["image_url"]["url"] == "data:image/png;base64,AAAA"
