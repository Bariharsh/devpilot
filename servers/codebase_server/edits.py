"""Preview and apply one exact change using the selected directory descriptor."""

import difflib
import hashlib
import json
import re
from pathlib import Path
import os
import secrets
import stat
from dataclasses import asdict, dataclass

from .workspace import MAX_BYTES, check_text


BACKUPS = Path(__file__).resolve().parents[2] / ".devpilot" / "backups"


@dataclass(frozen=True)
class Change:
    path: str
    before: str | None
    after: str | None

    def preview(self):
        # repr makes trailing spaces, terminal escapes and newline changes visible.
        def lines(text):
            return [repr(line) for line in text.splitlines(keepends=True)]

        diff = difflib.unified_diff(
            lines(self.before or ""),
            lines(self.after or ""),
            fromfile=self.path if self.before is not None else "/dev/null",
            tofile=self.path if self.after is not None else "/dev/null",
            lineterm="",
        )
        return "\n".join(diff)


def plan(workspace, path, old_text, new_text, create):
    names = workspace.names(path)
    if not names or path.endswith("/"):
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
            raise ValueError(
                "old_text must match exactly once. Read the file and include more context."
            )
        after = before.replace(old_text, new_text, 1)
    check_text(after)
    if before == after or not after or len(after.encode()) > MAX_BYTES:
        raise ValueError(
            "Change must produce different, nonempty UTF-8 text within 256 KiB."
        )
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
                os.link(
                    temp,
                    name,
                    src_dir_fd=parent,
                    dst_dir_fd=parent,
                    follow_symlinks=False,
                )
            else:
                if workspace.read_at(parent, name) != change.before:
                    raise ValueError(
                        "File changed during review. Read it again before editing."
                    )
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


def changeset(workspace, drafts):
    """Combine sequential exact replacements on each path into a single review."""
    changes = {}
    for item in drafts:
        name = "/".join(workspace.names(item["path"]))
        previous = changes.get(name)
        if previous is None:
            changes[name] = plan(
                workspace,
                name,
                item.get("old_text", ""),
                item["new_text"],
                item.get("create", False),
            )
            continue
        old = item.get("old_text", "")
        if item.get("create") or not old or previous.after.count(old) != 1:
            raise ValueError(
                "Each additional replacement must match the staged text exactly once."
            )
        updated = check_text(previous.after.replace(old, item["new_text"], 1))
        if not updated or len(updated.encode()) > MAX_BYTES:
            raise ValueError("Invalid staged text size.")
        changes[name] = Change(name, previous.before, updated)
    result = [c for c in changes.values() if c.before != c.after]
    if not result:
        raise ValueError("No changes proposed.")
    return result


def verify(workspace, change):
    if change.before is not None:
        if workspace.read(change.path) != change.before:
            raise ValueError(
                f"{change.path} changed since review. No overwrite allowed."
            )
    else:
        names = workspace.names(change.path)
        with workspace.directory(names[:-1]) as parent:
            try:
                os.stat(names[-1], dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                return
            raise ValueError(f"{change.path} already exists.")


def write_change(workspace, change):
    if change.after is not None:
        return apply(workspace, change)
    # Only reverse a creation whose contents are still exactly as approved.
    names = workspace.names(change.path)
    with workspace.directory(names[:-1]) as parent:
        if workspace.read_at(parent, names[-1]) != change.before:
            raise ValueError("Created file changed. Rollback stopped.")
        os.unlink(names[-1], dir_fd=parent)


def reverse(changes):
    return [Change(c.path, c.after, c.before) for c in reversed(changes)]


def commit(workspace, changes):
    for change in changes:
        verify(workspace, change)
    backup = backup_dir(workspace)
    backup.mkdir(mode=0o700, parents=True, exist_ok=True)
    identifier = secrets.token_hex(8)
    with os.fdopen(
        os.open(backup / identifier, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as out:
        json.dump([asdict(c) for c in changes], out)
        out.flush()
        os.fsync(out.fileno())
    applied = []
    try:
        for change in changes:
            write_change(workspace, change)
            applied.append(change)
    except (OSError, ValueError) as exc:
        conflicts = []
        for undo in reverse(applied):
            try:
                write_change(workspace, undo)
            except OSError, ValueError:
                conflicts.append(undo.path)
        if conflicts:
            raise ValueError(
                f"Recovery conflicts in {conflicts}. Inspect backup {identifier}."
            ) from exc
        raise ValueError(f"Change set failed. Earlier writes reversed. {exc}") from exc
    return identifier


def backup_dir(workspace):
    return BACKUPS / hashlib.sha256(str(workspace.root).encode()).hexdigest()


def rollback_plan(workspace, identifier):
    if not re.fullmatch("[0-9a-f]{16}", identifier):
        raise ValueError("Expected a backup ID from an approved change.")
    path = backup_dir(workspace) / identifier
    if not path.is_file():
        raise ValueError("Unknown backup for this workspace.")
    changes = reverse([Change(**row) for row in json.loads(path.read_text())])
    for change in changes:
        verify(workspace, change)
    return changes
