"""Discover user-configured stdio servers without executing model-supplied commands."""
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field

if __package__:
    from .connection import collect
else:
    from connection import collect


class Server(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    servers: dict[str, Server]


class Discovery:
    def __init__(self, stack, config=None):
        self.stack = stack
        self.config = Config.model_validate_json(Path(config).read_text()).servers if config else {}
        if any(not name.isidentifier() or name in {"github", "local", "terminal"} for name in self.config):
            raise ValueError("Use unique server identifiers other than github and local.")
        self.connected = {}

    async def command(self, text, sessions):
        if text == "/servers":
            catalog = {name: [t.name for t in tools] for name, (_, tools) in sessions.items()}
            if "local" in sessions:
                catalog["terminal"] = "available on demand via /detect /test /build /lint /git-status /diff /log"
            if "local" in sessions and "github" not in sessions:
                catalog["github"] = "available on demand"
            for name in self.config:
                catalog[name] = list(self.connected[name][1]) if name in self.connected else "configured"
            return json.dumps(catalog, indent=2)
        args = text.split(maxsplit=3)
        if len(args) < 2 or args[1] not in self.config:
            return "Use /mcp NAME [TOOL JSON] with a server configured via --mcp-config."
        name = args[1]
        server = self.config[name]
        if name not in self.connected:
            params = StdioServerParameters(command=server.command, args=server.args, env={})
            streams = await self.stack.enter_async_context(stdio_client(params))
            session = await self.stack.enter_async_context(ClientSession(*streams))
            await session.initialize()
            tools = await collect(session.list_tools, "tools")
            self.connected[name] = session, {t.name: t for t in tools if t.name in server.tools}
        session, tools = self.connected[name]
        if len(args) == 2:
            return json.dumps({n: t.input_schema for n, t in tools.items()}, indent=2)
        if args[2] not in tools:
            return "Tool unavailable or outside the configured allowlist."
        tool = tools[args[2]]
        data = json.loads(args[3]) if len(args) == 4 else {}
        if not isinstance(data, dict) or not Draft202012Validator(tool.input_schema).is_valid(data):
            return f"Invalid arguments. Use /mcp {name} to inspect the schemas."
        result = await session.call_tool(tool.name, data)
        content = result.structured_content
        if content is None:
            content = [part.text for part in result.content if part.type == "text"]
        return ("Error> " if result.is_error else "") + json.dumps(content, indent=2)[:12000]
