from __future__ import annotations

import ctypes
import logging
import os
import sys


_RESET = "\033[0m"
_DIM = "\033[2m"
_LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",
    logging.INFO: "\033[32m",
    logging.WARNING: "\033[33m",
    logging.ERROR: "\033[31m",
    logging.CRITICAL: "\033[35m",
}


def _enable_windows_ansi() -> None:
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-12)  # STDERR
        if handle == 0:
            return
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)) == 0:
            return
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        return


def _should_use_color(stream: object, color: bool | None) -> bool:
    if color is not None:
        return color
    if os.getenv("NO_COLOR") is not None:
        return False
    if os.getenv("ReMAS_COLOR") == "0":
        return False
    if os.getenv("ReMAS_COLOR") == "1":
        return True
    return bool(getattr(stream, "isatty", lambda: False)())


class _ColorFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        color = _LEVEL_COLORS.get(record.levelno, "")
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            message = f"{message}\n{self.formatStack(record.stack_info)}"
        return (
            f"{_DIM}{timestamp}{_RESET} "
            f"{color}{record.levelname:<8}{_RESET} "
            f"{record.name} "
            f"{message}"
        )


def configure_logging(
    level: int = logging.WARNING,
    package_name: str = "ReMAS",
    package_level: int = logging.DEBUG,
    color: bool | None = None,
) -> None:
    stream = sys.stderr
    use_color = _should_use_color(stream, color)
    if use_color:
        _enable_windows_ansi()

    handler = logging.StreamHandler(stream)
    if use_color:
        handler.setFormatter(_ColorFormatter(datefmt="%Y-%m-%d %H:%M:%S"))
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(handler)

    logging.getLogger(package_name).setLevel(package_level)
