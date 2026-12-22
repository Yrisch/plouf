# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Who signs the pictures: the watermark of the looks made here. The one entered last (kept in
the settings), else the name of git's user, else the OS account's. It is written in the look,
so a path keeps its author wherever it is rendered.
"""

import functools
import getpass
import subprocess

from ..path.campath import new_look


@functools.lru_cache(maxsize=1)
def system_name():
    """The user's name: git's (user.name), else the OS account's full name, else its login; "" if none is known."""
    try:
        out = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, timeout=2)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass  # no git
    try:
        import pwd  # (not on Windows)

        full = pwd.getpwnam(getpass.getuser()).pw_gecos.split(",")[0].strip()
        if full:
            return full
    except (ImportError, KeyError, OSError):
        pass
    try:
        return getpass.getuser()
    except (ImportError, KeyError, OSError):
        return ""


class Author:
    """The watermark new looks get. settings: the editor's QSettings."""

    def __init__(self, settings):
        self.settings = settings

    def name(self):
        """The watermark's text: the last one entered, else the user's name."""
        return self.settings.value("watermark_text", "") or system_name()

    def remember(self, text):
        """A watermark just entered: the next looks' one."""
        self.settings.setValue("watermark_text", text)

    def new_look(self):
        """A fresh default look, signed."""
        look = new_look()
        look["overlays"]["watermark"]["text"] = self.name()
        return look
