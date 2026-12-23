"""Fixed project tasks, run in a networkless Bubblewrap sandbox after review."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from servers.codebase_server.workspace import Workspace

mcp = MCPServer("DevPilot Terminal")
GIT = {
    "git_status": ["status", "--short"],
    "git_log": ["log", "-10", "--oneline"],
    "git_diff": ["diff", "--no-ext-diff", "--no-textconv", "--no-color"],
}
TIMEOUT = 90


class Consent(BaseModel):
    run_command: bool


def project(workspace):
    paths = set(workspace.walk(depth=1)[0])
    tasks = {}
    languages = []
    if "package.json" in paths:
        languages.append("Node")
        doc = json.loads(workspace.read("package.json"))
        if not isinstance(doc, dict) or not isinstance(doc.get("scripts", {}), dict):
            raise ValueError("Invalid package.json scripts.")
        scripts = doc.get("scripts", {})
        for name, script in [
            ("run_tests", "test"),
            ("run_build", "build"),
            ("run_linter", "lint"),
        ]:
            if script in scripts:
                tasks[name] = ["npm", "run", script]
    if paths & {"pyproject.toml", "requirements.txt", "setup.py", "tests/"} or any(
        p.endswith(".py") for p in paths
    ):
        languages.append("Python")
        tasks.setdefault("run_tests", ["python", "-m", "unittest", "discover"])
        tasks.setdefault("run_build", ["python", "-m", "compileall", "-q", "."])
        tasks.setdefault("run_linter", ["/tools/ruff", "check", "--no-cache", "."])
    manager = next(
        (
            m
            for f, m in [
                ("pnpm-lock.yaml", "pnpm"),
                ("yarn.lock", "yarn"),
                ("package.json", "npm"),
                ("uv.lock", "uv"),
                ("pyproject.toml", "pip"),
            ]
            if f in paths
        ),
        "",
    )
    frameworks = []
    if "package.json" in paths:
        for package in ("astro", "svelte", "react", "vue", "next", "express"):
            if any(
                package in (doc.get(key) or {})
                for key in ("dependencies", "devDependencies")
            ):
                frameworks.append(package)
    return {
        "frameworks": frameworks,
        "languages": languages,
        "manager": manager,
        "tasks": tasks,
        "manifests": sorted(
            paths
            & {
                "package.json",
                "pyproject.toml",
                "requirements.txt",
                "Cargo.toml",
                "go.mod",
                "pom.xml",
                "astro.config.mjs",
            }
        ),
    }


def snapshot(workspace, dest):
    entries, partial = workspace.walk()
    if partial:
        raise ValueError("Incomplete workspace scan. Select a smaller project.")
    budget = 32 * 1024 * 1024
    for name in entries:
        path = dest / name
        if name.endswith("/"):
            path.mkdir(exist_ok=True, parents=True)
            continue
        data = workspace.read(name).encode()
        budget -= len(data)
        if budget < 0:
            raise ValueError("Test snapshot exceeds 32 MiB.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def sandbox(workspace, cmd, temp):
    if not Path("/usr/bin/bwrap").is_file():
        raise ValueError("Install Bubblewrap to enable isolated commands.")
    args = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/home/dev",
        "--ro-bind",
        sys.base_prefix,
        "/runtime",
    ]
    for name in ("bin", "lib", "lib64", "sbin"):
        if Path("/" + name).exists():
            args += ["--ro-bind", "/" + name, "/" + name]
    root = workspace.root
    if cmd[0] == "git":
        args += ["--ro-bind", str(root), "/project"]
    else:
        snapshot(workspace, temp)
        args += ["--bind", str(temp), "/project"]
        if cmd[0] == "/tools/ruff":
            args += [
                "--ro-bind",
                str(Path(sys.executable).with_name("ruff")),
                "/tools/ruff",
            ]
        node = shutil.which("node")
        if cmd[0] == "npm" and node:
            args += ["--ro-bind", str(Path(node).resolve().parents[1]), "/node"]
        deps = root / "node_modules"
        if deps.is_dir() and deps.resolve() == deps:
            args += ["--ro-bind", str(deps), "/project/node_modules"]
        site = (
            root
            / ".venv"
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        if site.is_dir() and site.resolve() == site:
            args += ["--ro-bind", str(site), "/deps"]
    return args + ["--chdir", "/project", "--", *cmd]


async def execute(workspace, cmd):
    with TemporaryDirectory() as temp:
        args = await asyncio.to_thread(sandbox, workspace, cmd, Path(temp))
        env = {
            "PATH": "/runtime/bin:/node/bin:/usr/bin:/bin",
            "HOME": "/home/dev",
            "PYTHONPATH": "/deps",
            "CI": "true",
            "LANG": "C.UTF-8",
            "GIT_OPTIONAL_LOCKS": "0",
        }
        process = await asyncio.create_subprocess_exec(
            *args,
            env=env,
            start_new_session=True,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output = bytearray()

        async def drain():
            while block := await process.stdout.read(8192):
                output.extend(block)
                del output[:-12000]
            return await process.wait()

        try:
            code = await asyncio.wait_for(drain(), TIMEOUT)
        except asyncio.TimeoutError:
            raise ToolError("Command timed out. Sandbox stopped.") from None
        finally:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
        text = output.decode(errors="replace")
        text = "".join(c for c in text if c.isprintable() or c in "\n\t")
        if text.startswith("bwrap:"):
            raise ToolError("Sandbox failed. " + text[:300])
        return {"command": cmd, "exit_code": code, "output": text}


@mcp.tool()
def detect_project() -> dict[str, Any]:
    """Identify project manifests and available fixed commands."""
    return project(root)


async def run(name, ctx):
    try:
        if name in GIT:
            cmd = ["git", "--no-pager", "-c", "core.fsmonitor=false", *GIT[name]]
        else:
            cmd = project(root)["tasks"].get(name)
        if not cmd:
            raise ValueError("No supported command for this project.")
        if not ctx.client_capabilities or not ctx.client_capabilities.elicitation:
            raise ValueError("Interactive approval required.")
        answer = await ctx.elicit(
            f"Workspace {str(root.root)!r}\nRun isolated command {cmd!r}? "
            "Output can include project data. Repair mode may send it to your model.",
            Consent,
        )
        if answer.action != "accept" or not answer.data.run_command:
            return {"status": "cancelled"}
        return await execute(root, cmd)
    except (OSError, ValueError) as exc:
        raise ToolError(str(exc)) from None


def register(name):
    async def task(ctx: Context) -> dict[str, Any]:
        return await run(name, ctx)

    task.__name__ = name
    task.__doc__ = f"Request approval for {name} in an isolated workspace."
    mcp.tool()(task)


for action in [*GIT, "run_tests", "run_build", "run_linter"]:
    register(action)

if __name__ == "__main__":
    root = Workspace(os.environ["DEVPILOT_WORKSPACE"])
    mcp.run(transport="stdio")
