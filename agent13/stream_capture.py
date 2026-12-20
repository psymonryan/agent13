"""Streaming stream capture with a complete spill file.

The old capture held a command's output in an unbounded list, joined it,
and sliced it to ``max_output`` - so memory grew with the output (200 MB
emitted cost 638 MB RSS) and, worse, the discarded bytes existed nowhere:
the tool-result bounding layer then spilled the ALREADY-truncated envelope
and its "full output saved to ... for reference" marker named a file that
was not full (reproduced 2026-12-14: a 2,000,000-byte command left a
100,214-byte "full output" file ending in "[Output truncated at 100000
bytes]").

``StreamCapture`` is the one sink a subprocess stream is pumped into. It
buffers in memory until the budget, then spills the COMPLETE stream to the
same temp dir the tool-result bounding layer uses (the sandbox profiles
permit it in every mode, so the file is always readable back) and keeps
only bounded head and tail windows inline. Memory is bounded at the budget
plus the two windows; the on-disk file is byte-identical to the stream.

The inline text is ``head + marker + tail``. The marker reports the REAL
total byte count and the real byte span that was elided, so the caller can
tell exactly how much data was not shown. A spill write failure never
fails the turn: the marker says the middle is unavailable.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from agent13.debug_log import log_event
from agent13.tool_output_bound import SPILL_DIRNAME

# Per-side inline window when the stream spilled. Sized so a command's
# result envelope (both streams' windows + keys) stays under the default
# [tools] max_result_chars (30,000), so the complete spill file named in
# the marker is the ONLY copy - the bounding layer does not fire a second
# spill of the envelope. Each side is also capped at max_output // 2 by
# the caller's budget, so a small max_output never yields a larger inline
# window than the old cap.
INLINE_HEAD = 14_000
INLINE_TAIL = 14_000

# Per-process sequence so spills in the same second never collide.
_seq = itertools.count(1)


def _spill_path(label: str, stream: str) -> Path:
    """<tempdir>/agent13_tool_output/<ts>_<label>_<seq>_<stream>.txt.

    Same dir as the tool-result bounding layer (agent13.sandbox.get_temp_dir
    - %TEMP% on Windows, /tmp on Unix) so the file is readable back in
    every mode. The import is local to avoid a module cycle (sandbox
    imports this module at top level).
    """
    from agent13.sandbox import get_temp_dir

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_") or "tool"
    return (
        Path(get_temp_dir())
        / SPILL_DIRNAME
        / f"{ts}_{safe}_{next(_seq)}_{stream}.txt"
    )


def _marker(
    total_bytes: int, head_bytes: int, tail_bytes: int, spill_path: str | None
) -> str:
    """The elision marker for spilled inline text.

    Reports the real total and the real elided byte span - never a
    post-truncation size (that was the second defect: the marker said
    "of 100246" for a 2,000,000-byte output).
    """
    elided = total_bytes - head_bytes - tail_bytes
    parts = [f"{elided:,} bytes elided"]
    if elided > 0:
        parts.append(f"(bytes {head_bytes + 1}-{total_bytes - tail_bytes} of {total_bytes})")
    if spill_path:
        parts.append(f"- full output saved to {spill_path} for reference")
    else:
        parts.append("- full output unavailable (spill write failed)")
    return "[... " + " ".join(parts) + "]"


@dataclass
class Captured:
    """A finished capture: inline text, the complete file (if spilled),
    and the real byte total."""

    text: str
    spill_path: str | None
    total_bytes: int
    spilled: bool


class StreamCapture:
    """Feed a subprocess stream in chunks; get bounded inline text plus a
    complete spill file when the stream outgrows the budget."""

    def __init__(self, label: str, budget: int, stream: str = "stdout"):
        self._label = label
        self._stream = stream
        self._budget = max(0, budget)
        self._head_budget = min(INLINE_HEAD, self._budget // 2)
        self._tail_budget = min(INLINE_TAIL, self._budget // 2)
        self._buf = bytearray()  # everything, while under budget
        self._head = bytearray()  # first _head_budget bytes, ever
        self._tail = bytearray()  # last _tail_budget bytes
        self._spill: Path | None = None
        self._spill_file = None
        self._spill_failed = False
        self._total = 0

    @property
    def total_bytes(self) -> int:
        return self._total

    @property
    def buffered_bytes(self) -> int:
        """How much of the stream is still held in memory - bounded once
        the spill is open (the memory-bound assertion in tests)."""
        return len(self._buf)

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._total += len(chunk)
        if self._spill_file is not None:
            # Spilling: everything after the open goes straight to disk.
            try:
                self._spill_file.write(chunk)
            except OSError:
                self._spill_failed = True
                self._close_spill()
                self._spill = None
                return
            self._track_tail(chunk)
        elif self._spill_failed:
            # The spill is permanently broken (disk full etc.): stop
            # buffering - the marker says the middle is unavailable.
            self._track_tail(chunk)
        else:
            self._buf.extend(chunk)
            if self._head_budget:
                self._head.extend(chunk)
                del self._head[self._head_budget :]
            if len(self._buf) > self._budget:
                self._open_spill()

    def _track_tail(self, chunk: bytes) -> None:
        if self._tail_budget:
            self._tail.extend(chunk)
            del self._tail[: len(self._tail) - self._tail_budget]

    def _open_spill(self) -> None:
        # Seed the tail from the buffered prefix, then flush it all.
        if self._tail_budget:
            self._tail = bytearray(self._buf[-self._tail_budget :])
        try:
            path = _spill_path(self._label, self._stream)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._spill_file = path.open("wb")
            self._spill_file.write(bytes(self._buf))
            self._spill = path
        except OSError:
            self._spill_failed = True
            self._close_spill()
            self._spill = None
            return
        self._buf = bytearray()

    def _close_spill(self) -> None:
        if self._spill_file is not None:
            try:
                self._spill_file.close()
            except OSError:
                pass
            self._spill_file = None

    def finish(self) -> Captured:
        """Join the capture: full decoded text under budget, or
        head + marker + tail with the complete stream on disk."""
        from agent13.sandbox import _decode_output

        self._close_spill()
        if self._spill is None and not self._spill_failed:
            return Captured(_decode_output(bytes(self._buf)), None, self._total, False)

        head = bytes(self._head)
        tail = bytes(self._tail)
        spill_path = str(self._spill) if not self._spill_failed else None
        inline = (
            _decode_output(head)
            + "\n"
            + _marker(self._total, len(head), len(tail), spill_path)
            + "\n"
            + _decode_output(tail)
        )

        log_event(
            "stream_spilled",
            {
                "label": self._label,
                "stream": self._stream,
                "total_bytes": self._total,
                "elided_bytes": self._total - len(head) - len(tail),
                "inline_bytes": len(head) + len(tail),
                "spill_path": spill_path,
            },
        )
        return Captured(inline, spill_path, self._total, True)
