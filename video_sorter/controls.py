from __future__ import annotations

import sys
import threading
import time


class RunControls:
    """
    Keyboard-driven pause/resume/quit for a running batch, plus a clean
    KeyboardInterrupt (Ctrl+C) path. Non-blocking: runs its own poll thread.

    p / space : toggle pause (workers finish their current image, then wait)
    r         : resume
    q         : request a clean stop (finish in-flight images, then exit)
    Ctrl+C    : same as 'q'; a second Ctrl+C force-exits immediately
    """

    def __init__(self) -> None:
        self.paused = threading.Event()
        self.quit = threading.Event()
        self._interrupts = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not sys.stdin.isatty():
            return  # no TTY (piped input, some IDEs): hotkeys unavailable, Ctrl+C still works
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            # Wait for _poll_posix's finally block to restore termios cbreak state
            # before the CLI resumes line-buffered prompts.
            self._thread.join(timeout=0.5)
        self._thread = None

    def on_sigint(self) -> bool:
        """Call from a SIGINT handler. Returns True if this was the 2nd+ press (force quit)."""
        self._interrupts += 1
        if self._interrupts >= 2:
            return True
        self.quit.set()
        self.paused.clear()
        return False

    def _poll(self) -> None:
        try:
            if sys.platform == "win32":
                self._poll_windows()
            else:
                self._poll_posix()
        except Exception:
            return  # hotkeys are a convenience; never take the run down with them

    def _poll_windows(self) -> None:
        import msvcrt
        while not self._stop.is_set():
            if msvcrt.kbhit():
                self._handle(msvcrt.getwch())
            time.sleep(0.05)

    def _poll_posix(self) -> None:
        import select
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self._stop.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if ready:
                    self._handle(sys.stdin.read(1))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def _handle(self, ch: str) -> None:
        if ch in ("p", " "):
            if self.paused.is_set():
                self.paused.clear()
            else:
                self.paused.set()
        elif ch == "r":
            self.paused.clear()
        elif ch in ("q", "\x03"):  # \x03: Ctrl+C read as a raw byte in cbreak mode
            self.quit.set()
            self.paused.clear()
