"""Preview and apply one exact change using the selected directory descriptor."""
import difflib
import os
import secrets
import stat
from dataclasses import dataclass

from .workspace import MAX_BYTES, source


@dataclass(frozen=True)
class Change:
    path: str
    before: str | None
    after: str

    def preview(self):
        # repr makes trailing spaces, terminal escapes and newline changes visible.
        def lines(text):
            return [repr(line) for line in text.splitlines(keepends=True)]
        diff = difflib.unified_diff(lines(self.before or ""), lines(self.after),
                                    fromfile=self.path if self.before is not None else "/dev/null",
                                    tofile=self.path, lineterm="")
        return "\n".join(diff)


def plan(workspace, path, old_text, new_text, create):
    names = workspace.names(path)
    if not names or not source(names[-1]) or path.endswith("/"):
        raise ValueError("Use a supported project file path.")
    path = "/".join(names)
    if create:
        if old_text:
            raise ValueError("Leave old_text empty when creating a file.")
        with workspace.directory(names[:-1]) as parent:
            try:
                os.stat(names[-1], dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("File already exists. Use an exact replacement.")
        before, after = None, new_text
    else:
        before = workspace.read(path)
        if (before and not old_text) or before.count(old_text) != 1:
            raise ValueError("old_text must match exactly once. Read the file and include more context.")
        after = before.replace(old_text, new_text, 1)
    if before == after or not after or "\x00" in after or len(after.encode()) > MAX_BYTES:
        raise ValueError("Change must produce different, nonempty UTF-8 text within 256 KiB.")
    return Change(path, before, after)


def apply(workspace, change):
    names = workspace.names(change.path)
    name = names[-1]
    with workspace.directory(names[:-1]) as parent:
        temp = ".devpilot-" + secrets.token_hex(16)
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(change.after.encode())
                out.flush()
                os.fsync(out.fileno())
            if change.before is None:
                # A new destination created during review must not be overwritten.
                os.link(temp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            else:
                if workspace.read_at(parent, name) != change.before:
                    raise ValueError("File changed during review. Read it again before editing.")
                info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("File is no longer a regular project file.")
                os.chmod(temp, info.st_mode & 0o777, dir_fd=parent)
                os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            try:
                os.unlink(temp, dir_fd=parent)
            except FileNotFoundError:
                pass
