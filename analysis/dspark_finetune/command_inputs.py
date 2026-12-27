"""The refusals that the commands taking --device and --out share."""

import contextlib
import tempfile
from pathlib import Path

import torch
from dense_cache import check_out
from verify_inputs import InputRefused


@contextlib.contextmanager
def refusing_os_errors():
    """Refuse an input or an output that the file system will not serve."""
    try:
        yield
    except OSError as error:
        raise InputRefused(str(error)) from error


def device_or_refuse(name: str) -> torch.device:
    try:
        device = torch.device(name)
        # A name can parse with no usable device behind it.
        torch.zeros(1, device=device).item()
    except (RuntimeError, AssertionError) as error:
        raise InputRefused(f"--device {name}: {error}") from error
    return device


def check_new_output(*, out: Path, sources: tuple) -> None:
    """check_out, and refuse a symlink loop. Makes out's directory and fails unless a file can be written there."""
    try:
        check_out(out=out, sources=sources)
    except RuntimeError as error:  # a symlink loop, before Python 3.13
        raise InputRefused(f"--out {out}: {error}") from error
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=out.parent):
        pass
