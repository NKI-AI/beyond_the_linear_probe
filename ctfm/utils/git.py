"""Git utilities for the CTFM framework."""

import subprocess
import sys


def git_hash() -> str:
    """Returns the current git hash.

    Returns:
        The current git hash.
    """
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.PIPE).decode().strip()
    except FileNotFoundError:
        git_hash = "git not installed."
    except subprocess.CalledProcessError as e:
        exit_code = e.returncode
        stdout = e.output.decode(sys.getfilesystemencoding())
        stderr = e.stderr.decode(sys.getfilesystemencoding())
        git_hash = f"cannot get git hash: git returned {exit_code}\nstdout: {stdout}.\nstderr: {stderr}."

    return git_hash
