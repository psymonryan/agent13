"""Wiring tests for the streaming capture (agent13/stream_capture.py).

The defect these pin (2026-12-14): the old capture accumulated the whole
stream in memory and sliced it to max_output, so the tool-result bounding
layer spilled an ALREADY-truncated envelope and its "full output saved to
... for reference" marker named a file that was not full. StreamCapture
spills the COMPLETE stream and reports the real byte total.
"""

import re
from pathlib import Path

from agent13.stream_capture import INLINE_HEAD, INLINE_TAIL, StreamCapture

CHUNK = 65536


def feed_blob(cap: StreamCapture, blob: bytes) -> None:
    for i in range(0, len(blob), CHUNK):
        cap.feed(blob[i : i + CHUNK])


class TestUnderBudget:
    def test_full_text_no_spill(self):
        cap = StreamCapture("command", 100000)
        cap.feed(b"hello world")
        r = cap.finish()
        assert r.text == "hello world"
        assert r.spill_path is None
        assert r.spilled is False
        assert r.total_bytes == 11

    def test_exact_budget_does_not_spill(self):
        blob = b"x" * 1000
        cap = StreamCapture("command", 1000)
        feed_blob(cap, blob)
        r = cap.finish()
        assert r.spilled is False
        assert r.text == "x" * 1000
        assert r.total_bytes == 1000

    def test_empty_stream(self):
        cap = StreamCapture("command", 100000)
        r = cap.finish()
        assert r.text == ""
        assert r.total_bytes == 0
        assert r.spilled is False


class TestSpill:
    def test_file_is_byte_identical_to_full_stream(self):
        """The regression test for the reported defect: the file named by
        the marker must hold EVERY byte, not a capped copy."""
        blob = bytes(range(256)) * 8000  # 2,048,000 bytes
        cap = StreamCapture("command", 100000)
        feed_blob(cap, blob)
        r = cap.finish()
        try:
            assert r.spilled is True
            assert r.total_bytes == len(blob)
            assert Path(r.spill_path).read_bytes() == blob
        finally:
            Path(r.spill_path).unlink(missing_ok=True)

    def test_marker_reports_real_total_not_capped_size(self):
        """The second defect: the marker said "of 100246" for a 2 MB
        output. It must report the real total and real elided span."""
        blob = b"a" * 2_000_000
        cap = StreamCapture("command", 100000)
        feed_blob(cap, blob)
        r = cap.finish()
        try:
            m = re.search(r"\[\.\.\. (.*)\]", r.text)
            assert m
            elided = 2_000_000 - INLINE_HEAD - INLINE_TAIL
            assert m.group(0).startswith(f"[... {elided:,} bytes elided")
            assert (
                f"(bytes {INLINE_HEAD + 1}-{2_000_000 - INLINE_TAIL} of 2000000)"
                in m.group(0)
            )
            assert "full output saved to" in m.group(0)
        finally:
            Path(r.spill_path).unlink(missing_ok=True)

    def test_inline_is_head_marker_tail(self):
        blob = b"a" * 2_000_000
        cap = StreamCapture("command", 100000)
        feed_blob(cap, blob)
        r = cap.finish()
        try:
            lines = r.text.split("\n")
            assert len(lines) == 3
            assert lines[0] == "a" * INLINE_HEAD
            assert lines[1].startswith("[... ")
            assert lines[2] == "a" * INLINE_TAIL
            # The envelope stays under the default result cap, so the
            # bounding layer does not spill a second (incomplete) file.
            assert len(r.text) < 30_000
        finally:
            Path(r.spill_path).unlink(missing_ok=True)

    def test_tail_is_the_real_end_of_the_stream(self):
        """Head+tail, not head-only: the last bytes of the stream are
        where errors live."""
        blob = b"START" + b"x" * 500_000 + b"END"
        cap = StreamCapture("command", 1000)
        feed_blob(cap, blob)
        r = cap.finish()
        try:
            assert r.text.startswith("START")
            assert r.text.rstrip().endswith("END")
        finally:
            Path(r.spill_path).unlink(missing_ok=True)

    def test_budget_caps_each_side(self):
        """A small budget never yields a larger inline window than the
        old cap: each side is at most budget//2."""
        blob = b"x" * 5000
        cap = StreamCapture("command", 1000)
        feed_blob(cap, blob)
        r = cap.finish()
        try:
            lines = r.text.split("\n")
            assert len(lines[0]) == 500
            assert len(lines[2]) == 500
        finally:
            Path(r.spill_path).unlink(missing_ok=True)


class TestMemoryBound:
    def test_buffered_bytes_stay_bounded_while_streaming(self):
        """The old capture held the whole stream (200 MB emitted cost
        638 MB RSS). After the spill opens, memory must stay at the
        budget plus the two windows."""
        cap = StreamCapture("command", 100000)
        blob = b"a" * 5_000_000
        for i in range(0, len(blob), CHUNK):
            cap.feed(blob[i : i + CHUNK])
            assert cap.buffered_bytes <= 100000
        r = cap.finish()
        try:
            assert r.spilled is True
        finally:
            Path(r.spill_path).unlink(missing_ok=True)


class TestSpillFailure:
    def test_write_failure_never_fails_the_turn(self, monkeypatch):
        import agent13.stream_capture as sc

        def boom(label, stream):
            raise OSError("disk full")

        monkeypatch.setattr(sc, "_spill_path", boom)
        cap = StreamCapture("command", 1000)
        feed_blob(cap, b"x" * 5000)
        r = cap.finish()
        # The turn survives: head + honest marker, no file claim.
        assert r.spilled is True
        assert r.spill_path is None
        assert "full output unavailable (spill write failed)" in r.text
        assert r.total_bytes == 5000
