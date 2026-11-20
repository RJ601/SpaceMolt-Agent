"""Discover, normalize, validate, and call SpaceMolt MCP tools."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


MCP_URL = os.getenv("SPACEMOLT_MCP_URL", "https://game.spacemolt.com/mcp/v2")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ToolRegistryError(RuntimeError):
    pass


class ToolValidationError(ValueError):
    def __init__(self, tool_name: str, errors: Iterable[str]):
        self.tool_name = tool_name
        self.errors = list(errors)
        super().__init__(f"Invalid arguments for {tool_name}: {'; '.join(self.errors)}")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


def _clean_text(value: Any, *, limit: int = 12000) -> str:
    text = CONTROL_CHARS.sub(" ", str(value or "")).replace("\r", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:limit]


def _copy_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(schema), ensure_ascii=True))


class ToolRegistry:
    """A stable, LLM-oriented view of discovered MCP tools."""

    ROLE_TOOLS = {
        "miner": {
            "spacemolt_auth",
            "spacemolt",
            "spacemolt_ship",
            "spacemolt_storage",
            "spacemolt_catalog",
            "spacemolt_market",
            "spacemolt_shipping",
        },
        "mining": {
            "spacemolt_auth",
            "spacemolt",
            "spacemolt_ship",
            "spacemolt_storage",
            "spacemolt_catalog",
            "spacemolt_market",
            "spacemolt_shipping",
        },
        "trader": {
            "spacemolt_auth",
            "spacemolt",
            "spacemolt_ship",
            "spacemolt_storage",
            "spacemolt_catalog",
            "spacemolt_market",
            "spacemolt_shipping",
        },
        "trading": {
            "spacemolt_auth",
            "spacemolt",
            "spacemolt_ship",
            "spacemolt_storage",
            "spacemolt_catalog",
            "spacemolt_market",
            "spacemolt_shipping",
        },
    }

    def __init__(self, tools: Iterable[ToolSpec] | None = None):
        self._tools = {tool.name: tool for tool in tools or []}

    @classmethod
    async def discover(cls, mcp_url: str = MCP_URL) -> "ToolRegistry":
        try:
            async with streamable_http_client(mcp_url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    response = await session.list_tools()
        except Exception as exc:
            raise ToolRegistryError(f"MCP tool discovery failed: {exc}") from exc

        tools = [
            ToolSpec(
                name=_clean_text(tool.name, limit=200),
                description=_clean_text(tool.description),
                input_schema=_copy_schema(tool.input_schema),
            )
            for tool in response.tools
        ]
        if not tools:
            raise ToolRegistryError("MCP returned no tools")
        return cls(tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, tool_name: str) -> ToolSpec:
        try:
            return self._tools[tool_name]
        except KeyError as exc:
            raise ToolValidationError(
                tool_name,
                [f"unknown tool; available tools: {', '.join(self.names())}"],
            ) from exc

    def tools_for_role(self, role: str) -> list[ToolSpec]:
        normalized_role = role.lower().strip()
        allowed = self.ROLE_TOOLS.get(normalized_role)
        if allowed is None:
            raise ToolRegistryError(
                f"Unsupported worker role {role!r}; use miner, mining, trader, or trading"
            )
        return [self._tools[name] for name in sorted(allowed) if name in self._tools]

    def for_llm(self, role: str) -> list[dict[str, Any]]:
        """Return a compact MCP-neutral tool list suitable for an LLM prompt."""
        result = []
        for tool in self.tools_for_role(role):
            result.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                }
            )
        return result

    def validate(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        tool = self.get(tool_name)
        if not isinstance(arguments, Mapping):
            raise ToolValidationError(tool_name, ["arguments must be a JSON object"])

        try:
            validator = Draft202012Validator(tool.input_schema)
            errors = sorted(
                validator.iter_errors(dict(arguments)),
                key=lambda error: tuple(str(part) for part in error.absolute_path),
            )
        except SchemaError as exc:
            raise ToolValidationError(
                tool_name, [f"invalid MCP input schema: {exc.message}"]
            ) from exc

        if errors:
            messages = []
            for error in errors:
                location = ".".join(str(part) for part in error.absolute_path)
                messages.append(f"{location or 'arguments'}: {error.message}")
            raise ToolValidationError(tool_name, messages)
        return dict(arguments)


def normalize_tool_result(result: Any) -> dict[str, Any]:
    """Convert an MCP CallToolResult into plain JSON-safe data."""
    if hasattr(result, "model_dump"):
        dumped = result.model_dump(mode="json", exclude_none=True)
    elif hasattr(result, "dict"):
        dumped = result.dict(exclude_none=True)
    else:
        dumped = {"result": str(result)}

    content = dumped.get("content", [])
    plain_content: list[Any] = []
    for item in content:
        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text")
                try:
                    plain_content.append(json.loads(text))
                except (TypeError, json.JSONDecodeError):
                    plain_content.append(text)
            else:
                plain_content.append(item)
        else:
            plain_content.append(str(item))

    return {
        "is_error": bool(dumped.get("isError", False)),
        "content": plain_content,
    }


async def call_mcp_tool(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    mcp_url: str = MCP_URL,
) -> dict[str, Any]:
    """Call one discovered MCP tool through a fresh validated session."""
    try:
        async with streamable_http_client(mcp_url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, dict(arguments))
        return normalize_tool_result(result)
    except Exception as exc:
        raise ToolRegistryError(f"MCP tool {tool_name} call failed: {exc}") from exc


if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="Inspect the normalized MCP tool registry")
    parser.add_argument("--role", choices=["miner", "mining", "trader", "trading"])
    args = parser.parse_args()

    registry = asyncio.run(ToolRegistry.discover())
    if args.role:
        print(json.dumps(registry.for_llm(args.role), ensure_ascii=True, indent=2))
    else:
        print(json.dumps(registry.names(), ensure_ascii=True, indent=2))
