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


# MCP server URL. Can be overridden with the SPACEMOLT_MCP_URL env variable.
MCP_URL = os.getenv("SPACEMOLT_MCP_URL", "https://game.spacemolt.com/mcp/v2")

# Matches control characters (except \t and \n) that can corrupt prompts/logs.
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ToolRegistryError(RuntimeError):
    """Raised when discovery, a tool call, or role lookup fails."""


class ToolValidationError(ValueError):
    """Raised when arguments for a tool do not match its schema."""

    def __init__(self, tool_name: str, errors: Iterable[str]):
        self.tool_name = tool_name
        self.errors = list(errors)
        super().__init__(f"Invalid arguments for {tool_name}: {'; '.join(self.errors)}")


@dataclass(frozen=True)
class ToolSpec:
    """One discovered MCP tool: its name, description, and JSON input schema."""
    name: str
    description: str
    input_schema: dict[str, Any]


def _clean_text(value: Any, *, limit: int = 12000) -> str:
    """Strip control characters, collapse extra whitespace, and cap the length."""
    text = CONTROL_CHARS.sub(" ", str(value or "")).replace("\r", " ")
    text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text).strip()  # at most one blank line
    return text[:limit]


def _copy_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy a schema through JSON so we never share mutable state with the SDK."""
    return json.loads(json.dumps(dict(schema), ensure_ascii=True))


def _without_session_id(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of `schema` with the `session_id` parameter removed.

    The LLM must never see or fill session_id: our code injects it on every
    call (see `call_validated`). Removing it from the LLM-facing schema stops
    the model from inventing or leaking it.
    """
    copied = _copy_schema(schema)
    copied.get("properties", {}).pop("session_id", None)
    if "required" in copied:
        copied["required"] = [r for r in copied["required"] if r != "session_id"]
    return copied


# Tools shared by every worker role. Defined once instead of repeating the set 4 times.
# NOTE: `spacemolt_auth` is deliberately NOT here. Login/register is handled by
# our own code so the LLM never sees passwords or session ids.
_COMMON_TOOLS = frozenset(
    {
        "spacemolt",
        "spacemolt_ship",
        "spacemolt_storage",
        "spacemolt_catalog",
        "spacemolt_market",
        "spacemolt_shipping",
    }
)


class ToolRegistry:
    """A stable, LLM-oriented view of discovered MCP tools."""

    # Which tools each worker role is allowed to see.
    ROLE_TOOLS = {
        "miner": _COMMON_TOOLS,
        "mining": _COMMON_TOOLS,
        "trader": _COMMON_TOOLS,
        "trading": _COMMON_TOOLS,
    }

    # Valid values for the free-string `action` parameter, per tool.
    # The server does not publish these as an enum (they only exist inside the
    # description text), so we fill them in by hand from each tool's
    # action="help" output. Example:
    #   KNOWN_ACTIONS = {"spacemolt": {"mine", "travel", "sell"}}
    # While a tool has no entry here, its `action` value is not checked locally.
    # Valid values for the free-string `action` parameter, per tool.
    # Filled from each tool's action="help" output. Tools whose schema already
    # has an `action` enum (spacemolt_auth, spacemolt_storage, spacemolt_shipping,
    # spacemolt_social, ...) don't need an entry: the JSON-schema check covers them.
    KNOWN_ACTIONS: dict[str, set[str]] = {
        # ---------------- core gameplay tool ----------------
        "spacemolt": {
            # navigation: move between systems / POIs, dock and undock
            "jump", "travel", "dock", "undock", "find_route", "search_systems",
            # resources: mining and consumables / cargo handling
            "mine", "jettison", "use_item", "refuel", "repair",
            # trading: instant buy/sell at the station exchange
            "buy", "sell",
            # crafting
            "craft", "recycle",
            # missions
            "get_missions", "accept_mission", "complete_mission", "abandon_mission",
            "decline_mission", "get_active_missions", "completed_missions",
            "view_completed_mission", "distress_signal",
            # passengers
            "list_passengers", "list_station_passengers", "load_passenger",
            "unload_passenger",
            # ship modules
            "install_mod", "uninstall_mod",
            # exploration / scanning
            "survey_system", "scan", "interact_poi",
            # combat (listed so the validator knows them; role prompts can hide them)
            "attack", "hunt", "cloak", "self_destruct",
            # tax / bounty
            "pay_bounty", "prepay_tax", "get_tax_estimate",
            # read-only info queries
            "get_status", "get_player", "get_ship", "get_cargo", "get_skills",
            "get_location", "get_system", "get_poi", "get_map", "get_nearby",
            "get_base", "get_queue", "get_notifications", "get_player_profile",
            "get_empire_info", "get_guide", "get_commands", "get_version",
            "get_achievements", "get_faction_achievements", "inspect",
            # live subscriptions
            "subscribe_observation", "unsubscribe_observation",
            # NOTE: "get_system_agents" is left out on purpose: it is deprecated
            # and always returns an empty list.
        },
        # ---------------- ship / fleet / shipyard tool ----------------
        "spacemolt_ship": {
            "list_ships", "switch_ship", "rename_ship", "refit_ship",
            "fit_preview", "generator",
            "browse_ships", "buy_listed_ship", "list_ship_for_sale",
            "sell_ship_to_order", "place_ship_buy_order",
            "cancel_ship_buy_order", "cancel_ship_listing", "view_ship_buy_orders",
            "commission_quote", "commission_ship", "commission_status",
            "cancel_commission", "supply_commission",
            "recruit_personnel", "treat_personnel", "transfer_personnel",
            "faction_personnel",
        },
        # ---------------- station exchange (order book) tool ----------------
        "spacemolt_market": {
            "view_market", "view_orders", "analyze_market", "estimate_purchase",
            "create_buy_order", "create_sell_order", "modify_order", "cancel_order",
            "subscribe_market", "unsubscribe_market",
        },
    }

    def __init__(self, tools: Iterable[ToolSpec] | None = None):
        self._tools = {tool.name: tool for tool in tools or []}

    @classmethod
    async def discover(cls, mcp_url: str = MCP_URL) -> "ToolRegistry":
        """Connect to the MCP server once and load every tool it exposes."""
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
        """Sorted names of all discovered tools."""
        return sorted(self._tools)

    def get(self, tool_name: str) -> ToolSpec:
        """Look up one tool by name; raises ToolValidationError if unknown."""
        try:
            return self._tools[tool_name]
        except KeyError as exc:
            raise ToolValidationError(
                tool_name,
                [f"unknown tool; available tools: {', '.join(self.names())}"],
            ) from exc

    def tools_for_role(self, role: str) -> list[ToolSpec]:
        """Tools a given role may use (only those the server actually exposes)."""
        normalized_role = role.lower().strip()
        allowed = self.ROLE_TOOLS.get(normalized_role)
        if allowed is None:
            raise ToolRegistryError(
                f"Unsupported worker role {role!r}; use miner, mining, trader, or trading"
            )
        return [self._tools[name] for name in sorted(allowed) if name in self._tools]

    # ------------------------------------------------------------------
    # LLM-facing views
    # ------------------------------------------------------------------

    def for_llm(self, role: str) -> list[dict[str, Any]]:
        """FULL tool list (long descriptions + full schemas), session_id hidden.

        Large; prefer `for_llm_compact` for the action-selection step.
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": _without_session_id(tool.input_schema),
            }
            for tool in self.tools_for_role(role)
        ]

    @staticmethod
    def _first_line(text: str, limit: int = 160) -> str:
        """First line of a description, capped at `limit` chars.
        Descriptions are long (action lists, examples); the first line is
        usually just the one-sentence purpose of the tool."""
        return text.strip().split("\n", 1)[0][:limit]

    @staticmethod
    def _compact_param(prop: Mapping[str, Any]) -> str:
        """Collapse one JSON-schema property into a short string.
        - If it has an enum, show the allowed values: 'a|b|c'
        - Otherwise show just its type: 'string', 'integer', ...
        The long per-parameter description text is dropped on purpose."""
        if "enum" in prop:
            return "|".join(str(v) for v in prop["enum"])
        t = prop.get("type", "any")
        # JSON schema allows a list of types, e.g. ["string", "boolean"]
        return "/".join(t) if isinstance(t, list) else str(t)

    def for_llm_compact(self, role: str) -> list[dict[str, Any]]:
        """Token-light tool list for the 'which tool?' prompt to Groq.
        Per tool: name, one-line summary, param name -> type/enum, required params.
        session_id is hidden. If KNOWN_ACTIONS has an entry for a tool, its
        valid actions are included so the LLM does not have to guess."""
        result = []
        for tool in self.tools_for_role(role):
            schema = _without_session_id(tool.input_schema)
            props = schema.get("properties", {})
            entry: dict[str, Any] = {
                "name": tool.name,
                "summary": self._first_line(tool.description),
                "params": {p: self._compact_param(d) for p, d in props.items()},
                "required": schema.get("required", []),
            }
            if tool.name in self.KNOWN_ACTIONS:
                entry["actions"] = sorted(self.KNOWN_ACTIONS[tool.name])
            result.append(entry)
        return result

    def describe(self, tool_name: str) -> dict[str, Any]:
        """Full description + schema for ONE tool (session_id hidden).
        Call this only after the LLM picked a tool, and send just this to
        Groq for the 'fill in the arguments' step."""
        tool = self.get(tool_name)
        return {
            "name": tool.name,
            "description": tool.description,
            "parameters": _without_session_id(tool.input_schema),
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Check `arguments` against the tool's schema; return a plain dict if OK.

        Beyond plain JSON-schema validation this also:
          - rejects unknown parameter names (the server schemas do not set
            additionalProperties=false, so hallucinated params would pass);
          - checks `action` against KNOWN_ACTIONS when we have a list for the tool.
        """
        tool = self.get(tool_name)
        if not isinstance(arguments, Mapping):
            raise ToolValidationError(tool_name, ["arguments must be a JSON object"])

        messages: list[str] = []

        # 1) Standard JSON-schema validation (types, enums, required fields).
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

        for error in errors:
            location = ".".join(str(part) for part in error.absolute_path)
            messages.append(f"{location or 'arguments'}: {error.message}")

        # 2) Reject parameter names the schema does not define.
        known_props = set(tool.input_schema.get("properties", {}))
        if known_props:
            unknown = sorted(set(arguments) - known_props)
            if unknown:
                messages.append(
                    f"unknown parameter(s): {', '.join(unknown)}; "
                    f"allowed: {', '.join(sorted(known_props))}"
                )

        # 3) Check the free-string `action` against our hand-filled list (if any).
        allowed_actions = self.KNOWN_ACTIONS.get(tool_name)
        action = arguments.get("action")
        if allowed_actions and action is not None and action not in allowed_actions:
            messages.append(
                f"action: {action!r} is not a known action; "
                f"allowed: {', '.join(sorted(allowed_actions))}"
            )

        if messages:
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
            if item.get("type") == "text":
                text = item.get("text")
                # Many tools return JSON inside a text block; parse it if possible,
                # otherwise keep the raw text.
                try:
                    plain_content.append(json.loads(text))
                except (TypeError, json.JSONDecodeError):
                    plain_content.append(text)
            else:
                plain_content.append(item)  # images, resources, etc. kept as-is
        else:
            plain_content.append(str(item))

    # SDK versions differ: the flag may be "isError" (camelCase) or "is_error"
    # (snake_case). Check both so a failed tool call is never reported as success.
    is_error = bool(dumped.get("isError", dumped.get("is_error", False)))

    structured_content = dumped.get("structuredContent", dumped.get("structured_content"))
    return {
        "is_error": is_error,
        "content": plain_content,
        "structured_content": structured_content,
    }


async def call_mcp_tool(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    mcp_url: str = MCP_URL,
    mcp_session: ClientSession | None = None,
) -> dict[str, Any]:
    """Call one MCP tool through a fresh session. Does NOT validate:
    use `call_validated` unless you have already validated the arguments.

    Pass an existing `mcp_session` to keep multiple calls on one MCP connection.
    """
    try:
        if mcp_session is not None:
            result = await mcp_session.call_tool(tool_name, dict(arguments))
            return normalize_tool_result(result)

        async with streamable_http_client(mcp_url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, dict(arguments))
        return normalize_tool_result(result)
    except Exception as exc:
        raise ToolRegistryError(f"MCP tool {tool_name} call failed: {exc}") from exc


async def call_validated(
    registry: ToolRegistry,
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    session_id: str | None = None,
    mcp_url: str = MCP_URL,
    mcp_session: ClientSession | None = None,
) -> dict[str, Any]:
    """Inject session_id, validate against the discovered schema, then call.

    - `session_id` is added by OUR code (never by the LLM), and only for tools
      whose schema actually has a `session_id` parameter.
    - Raises ToolValidationError on bad arguments, before anything is sent.
    """
    args = dict(arguments)
    args.pop("session_id", None)  # ignore anything the LLM tried to put here

    if session_id and "session_id" in registry.get(tool_name).input_schema.get("properties", {}):
        args["session_id"] = session_id

    args = registry.validate(tool_name, args)  # raises ToolValidationError if invalid
    return await call_mcp_tool(
        tool_name, args, mcp_url=mcp_url, mcp_session=mcp_session
    )


if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="Inspect the normalized MCP tool registry")
    parser.add_argument("--role", choices=["miner", "mining", "trader", "trading"])
    parser.add_argument(
        "--compact", action="store_true", help="print the token-light view (needs --role)"
    )
    args = parser.parse_args()

    registry = asyncio.run(ToolRegistry.discover())
    if args.role:
        view = registry.for_llm_compact(args.role) if args.compact else registry.for_llm(args.role)
        print(json.dumps(view, ensure_ascii=True, indent=2))
    else:
        print(json.dumps(registry.names(), ensure_ascii=True, indent=2))