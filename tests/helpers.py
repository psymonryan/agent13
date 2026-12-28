"""Shared test helpers for process spawning.

Uses pexpect.spawn on Unix (full terminal emulation) and
pexpect.popen_spawn.PopenSpawn on Windows (pipe-based, no pty).
"""

import os

# The FIRST spawn of a pytest session pays the box's cold-start cost, and on a
# CI checkout that cost is large: ci_remote.sh wipes the remote tree (including
# the venv) and ships a tarball with __pycache__/*.pyc excluded, then `uv sync`
# writes a brand-new venv - so the first spawned REPL compiles the whole import
# graph from source while Defender scans freshly written files. Warm, a spawn
# reaches its prompt in ~7s; cold on a loaded box it can exceed a fixed 30s
# budget (the intermittent Windows failure in test_auto_context_integration.py,
# the first file in the suite to spawn a process - every later spawn is warm).
# The cost is a property of the first spawn, not of any test, so only that
# first spawn gets the generous ceiling and every later spawn keeps its own
# budget. expect() returns as soon as its needle arrives, so a bigger timeout
# is a ceiling, not a sleep: this costs nothing on a warm box.
FIRST_SPAWN_TIMEOUT = 120
_first_spawn_done = False


def spawn_process(command, args=None, env=None, encoding="utf-8", timeout=30,
                  dimensions=(50, 200), maxread=4096):
    """Spawn a process using pexpect.spawn on Unix, PopenSpawn on Windows.

    PopenSpawn doesn't support dimensions or maxread -- those are silently
    dropped on Windows.  The returned object supports .expect(), .sendline(),
    .before, .close(), .terminate(), and .timeout on both platforms.
    """
    global _first_spawn_done
    if not _first_spawn_done:
        # First spawn of the session: pay the cold box at a generous ceiling
        # (see FIRST_SPAWN_TIMEOUT above). Every later spawn keeps the
        # timeout its caller asked for.
        timeout = max(timeout, FIRST_SPAWN_TIMEOUT)
        _first_spawn_done = True
    import pexpect
    import sys
    if sys.platform == "win32":
        from pexpect.popen_spawn import PopenSpawn
        cmd_str = f"{command} {' '.join(args or [])}"
        proc = PopenSpawn(cmd_str, encoding=encoding, codec_errors="replace",
                          timeout=timeout, env=env)

        # Kill the WHOLE tree, not just the direct child: the command is
        # `uv run agent13 ...`, so proc.proc is uv and the REPL is its
        # grandchild. terminate() on uv leaves the REPL alive, and its stdin
        # pipe is still held open by pytest, so it never sees EOF and leaks
        # until pytest exits. Measured on c181 2026-12-26: 8 leaked REPLs
        # after 17 min of one file, 31 during a full run - on the 5 GB box
        # that drove the suite from ~22 min to 59:48 and produced 18 pexpect
        # prompt timeouts that all passed when re-run alone.
        def _kill_tree():
            uv_pid = proc.proc.pid
            try:
                import psutil

                parent = psutil.Process(uv_pid)
                children = parent.children(recursive=True)
                for child in children:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                parent.kill()
            except Exception:
                try:
                    proc.proc.terminate()
                except Exception:
                    pass
            # uv may ALREADY be gone (the REPL exited on /quit, so uv exited
            # first) - then its children cannot be found by walking down from
            # uv, but they still carry uv's PID as their parent. Sweep for
            # them: without this the orphaned REPLs accumulate (11 alive
            # mid-run, measured on c181 2026-12-26).
            try:
                import psutil

                for p in psutil.process_iter(["pid", "ppid", "cmdline"]):
                    try:
                        cmdline = p.info["cmdline"] or []
                        if p.info["ppid"] == uv_pid and any(
                            "agent13" in part for part in cmdline
                        ):
                            p.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except Exception:
                pass
            # Reap the direct child so Popen.__del__ has nothing left to poll:
            # without this the GC'd Popen raises OSError WinError 6 ("The
            # handle is invalid") as a PytestUnraisableExceptionWarning.
            try:
                proc.proc.wait(timeout=5)
            except Exception:
                pass

        # PopenSpawn lacks .close() and .sendcontrol() that pexpect.spawn has.
        # .close(force) mirrors pexpect.spawn.close(force=False):
        #   force=False -> send EOF then terminate the underlying subprocess.
        #   force=True  -> terminate immediately (no EOF).
        # .sendcontrol(c) -> send the control character (Ctrl+C = \x03, Ctrl+D = \x04, etc).
        def _close(force=False):
            if not force:
                try:
                    proc.sendeof()
                except OSError:
                    pass
            _kill_tree()
        proc.close = _close

        # PopenSpawn also lacks .terminate() that pexpect.spawn has (tests call
        # proc.terminate(force=True) in finally blocks). Mirror pexpect.spawn's
        # terminate: stop the underlying subprocess.
        def _terminate(force=False):
            _kill_tree()
        proc.terminate = _terminate
        _orig_sendcontrol = getattr(proc, 'sendcontrol', None)
        if _orig_sendcontrol is None:
            def _sendcontrol(char):
                code = ord(char.lower()) - ord('a') + 1
                proc.send(chr(code))
            proc.sendcontrol = _sendcontrol
    else:
        # codec_errors="replace": macOS ttys interleave kernel-echoed input
        # bytes with app output under load (fast typing during redraws),
        # which can split a multi-byte UTF-8 char across writes -> invalid
        # stream. Real terminals survive it (next redraw overwrites); the
        # strict decoder must not crash the test. Same policy as Windows.
        proc = pexpect.spawn(
            command, args=args, env=env, encoding=encoding,
            codec_errors="replace",
            timeout=timeout, dimensions=dimensions, maxread=maxread,
        )
    proc.timeout = timeout
    return proc


def path_matches(expected, text) -> bool:
    """True when *text* carries *expected* as a path, ignoring CASE.

    Windows paths are case-INSENSITIVE but Python strings are not. pytest's
    ``tmp_path`` is built from ``getpass.getuser()``, which on the CI box is
    lowercase (``...\\pytest-of-admin\\...``) while the product resolves paths to
    their ON-DISK case (``...\\pytest-of-Admin\\...``) - the same directory, two
    spellings, so an exact ``in`` test fails for a reason that has nothing to do
    with the code under test. ``os.path.normcase`` lowercases and normalises
    separators on Windows, and is a no-op on POSIX.
    """
    return os.path.normcase(str(expected)) in os.path.normcase(str(text))
