"""Log in to SpaceMolt and print a redacted status response for prompt design."""
import asyncio
import getpass
import json
import os
import re

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from tools import MCP_URL, ToolRegistry, call_mcp_tool, call_validated

SENSITIVE_KEYS = {"password", "session_id", "token", "authorization", "secret"}


def _find_session_id(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in {"session_id", "sessionid"} and isinstance(item, str):
                return item
        for item in value.values():
            found = _find_session_id(item)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_session_id(item)
            if found:
                return found
    elif isinstance(value, str):
        try:
            return _find_session_id(json.loads(value))
        except json.JSONDecodeError:
            match = re.search(
                r"(?:session[_ ]id)\s*:\s*([A-Za-z0-9_-]+)",
                value,
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(1)
    return None


def _redact(value):
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if any(marker in str(key).lower() for marker in SENSITIVE_KEYS)
                else _redact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return re.sub(
            r"((?:session[_ ]id)\s*:\s*)[A-Za-z0-9_-]+",
            r"\1[REDACTED]",
            value,
            flags=re.IGNORECASE,
        )
    return value


async def main():
    username = os.getenv("SPACEMOLT_USERNAME") or input("Pilot username: ").strip()
    password = getpass.getpass("Pilot password (hidden): ")
    if not username or not password:
        raise SystemExit("A pilot username and password are required.")

    registry = await ToolRegistry.discover()
    registry = await ToolRegistry.discover()
    async with streamable_http_client(MCP_URL) as (read, write):
        async with ClientSession(read, write) as mcp_session:
            await mcp_session.initialize()
            login = await call_mcp_tool(
                "spacemolt_auth",
                {"action": "login", "username": username, "password": password},
                mcp_session=mcp_session,
            )
            if login["is_error"]:
                raise RuntimeError(
                    "SpaceMolt login failed: "
                    + json.dumps(_redact(login["content"]), ensure_ascii=False)
                )

            session_id = _find_session_id(
                [login.get("structured_content"), login.get("content")]
            )
            if not session_id:
                raise RuntimeError(
                    "Login returned no session_id; response (redacted): "
                    + json.dumps(_redact(login), ensure_ascii=False)
                )

            result = await call_validated(
                registry,
                "spacemolt",
                {"action": "get_status"},
                session_id=session_id,
                mcp_session=mcp_session,
            )
            if result["is_error"]:
                raise RuntimeError(
                    "SpaceMolt get_status failed: "
                    + json.dumps(_redact(result["content"]), ensure_ascii=False)
                )
            print(json.dumps(_redact(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())