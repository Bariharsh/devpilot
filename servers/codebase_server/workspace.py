"""Bounded access to one user-selected POSIX project directory."""
import os
import stat
import weakref
from contextlib import contextmanager
from pathlib import Path

MAX_BYTES = 256 * 1024
MAX_ENTRIES = 5000
MAX_DEPTH = 16
SKIP = {"venv", "node_modules", "__pycache__", "vendor", "dist", "build", "target", "coverage"}
SENSITIVE = ("secret", "credential", "password", "private_key", "id_rsa", "id_ed25519", "token", ".env")
EXTENSIONS = set(
    "py pyi js jsx ts tsx mjs cjs go rs java c cpp h hpp cs rb php swift kt sh html css scss "
    "sql md rst txt toml yaml yml json astro vue svelte ipynb dart gradle kts scala lua r pl ex exs "
    "csproj xml svg htm sass less graphql proto ini cfg conf properties bash zsh bat ps1 m mdx "
    "tex tf hcl sol zig cxx cc".split()
)


def allowed(name):
    lower = name.lower()
    return (not lower.startswith(".") and lower not in SKIP
            and not any(part in lower for part in SENSITIVE)
            and name.isprintable() and "/" not in name and "\\" not in name)


def source(name):
    return name in {"Dockerfile", "Makefile", "CMakeLists.txt", "Jenkinsfile", "Procfile", "Gemfile", "Rakefile", "go.mod", "go.sum"} or Path(name).suffix[1:].lower() in EXTENSIONS


def parts(path):
    if path in ("", "."):
        return []
    names = path.removesuffix("/").split("/")
    if len(names) > MAX_DEPTH or not all(allowed(n) for n in names):
        raise ValueError("Use an allowed relative path inside the workspace.")
    return names


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir() or self.root == Path("/") or self.root == Path.home():
            raise ValueError("Select a project directory, not the filesystem root or home directory.")

        self.fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        weakref.finalize(self, os.close, self.fd)

    @contextmanager
    def directory(self, names):
        # Resolve every component via an already open directory, never following links.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(".", flags, dir_fd=self.fd)
        try:
            for name in names:
                child = os.open(name, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        except OSError:
            raise ValueError("Path missing, inaccessible or a symbolic link.") from None
        finally:
            os.close(fd)

    def names(self, path):
        if os.path.isabs(path):
            try:
                path = str(Path(path).relative_to(self.root))
            except ValueError:
                raise ValueError("Path is outside the selected workspace.") from None
        return parts(path)

    def read(self, path):
        names = self.names(path)
        if not names or not source(names[-1]):
            raise ValueError("Expected a supported source or documentation file.")
        with self.directory(names[:-1]) as parent:
            return self.read_at(parent, names[-1])

    @staticmethod
    def read_at(parent, name):
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Links and special files are excluded.")
        if info.st_size > MAX_BYTES:
            raise ValueError("File exceeds 256 KiB.")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Links and special files are excluded.")
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("File exceeds 256 KiB.")
        if b"\0" in data:
            raise ValueError("Binary file excluded.")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Expected UTF-8 text.") from None

    def walk(self, path="", depth=MAX_DEPTH):
        """Return relative entries plus a signal when the traversal budget runs out."""
        base = self.names(path)
        pending = [base]
        entries = []
        remaining = MAX_ENTRIES
        truncated = False
        while pending:
            names = pending.pop()
            try:
                with self.directory(names) as fd, os.scandir(fd) as children:
                    for child in children:
                        remaining -= 1
                        if remaining < 0:
                            return sorted(entries), True
                        if not allowed(child.name):
                            continue
                        if len(names) >= MAX_DEPTH:
                            truncated = True
                            continue
                        full = names + [child.name]
                        relative = "/".join(full)
                        if child.is_dir(follow_symlinks=False):
                            entries.append(relative + "/")
                            if len(full) < min(MAX_DEPTH, len(base) + depth):
                                pending.append(full)
                            elif depth == MAX_DEPTH:
                                truncated = True
                        elif (child.is_file(follow_symlinks=False) and source(child.name)
                              and child.stat(follow_symlinks=False).st_nlink == 1):
                            entries.append(relative)
            except ValueError:
                if names == base:
                    raise
                truncated = True
        return sorted(entries), truncated
