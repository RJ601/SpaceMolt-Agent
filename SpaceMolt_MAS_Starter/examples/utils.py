
# structured prompts for plan and steps

import json
import re
from typing import Any

SENSITIVE_KEYS = {
    "password",
    "api_key",
    "token",
    "registration_code",
    "session_id",
    "authorization",
    "secret",
    "cookie",
}

# ---------------------------------------------------------------------------
# Role-specific system prompt snippets
# ---------------------------------------------------------------------------
ROLE_PROMPTS: dict[str, str] = {
    "miner": (
        "You are a miner pilot in SpaceMolt. Your expertise is navigating to "
        "asteroid fields and resource-rich POIs, mining ores and minerals, "
        "managing cargo capacity, and selling resources at stations for profit. "
        "You should travel efficiently, mine valuable resources, and return to "
        "stations to sell when your cargo is full or the mission requires it."
    ),
    "trader": (
        "You are a trader pilot in SpaceMolt. Your expertise is buying goods "
        "cheaply at one station and selling them at a profit elsewhere, using "
        "the market order book to find opportunities, managing credits and "
        "cargo space, and fulfilling delivery or trade missions efficiently."
    ),
}

# 0. Mission schema – input passed from the coordinator to a worker
MISSION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mission_id": {
            "type": "string",
            "minLength": 1,
            "description": "Unique identifier for this mission.",
        },
        "objective": {
            "type": "string",
            "minLength": 1,
            "description": "Concrete outcome the assigned worker must achieve.",
        },
        "issuer": {
            "type": "string",
            "minLength": 1,
            "description": "Agent or system that created and assigned the mission.",
        },
        "assignee": {
            "type": "string",
            "minLength": 1,
            "description": "Agent role responsible for carrying out the mission.",
        },
        "status": {
            "type": "string",
            "enum": ["proposed", "queued", "active", "completed", "failed"],
            "description": "Current mission lifecycle state.",
        },
        "details": {
            "type": "object",
            "description": "Optional mission-specific context for planning.",
            "additionalProperties": True,
        },
        "constraints": {
            "type": "object",
            "properties": {
                "max_actions": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Maximum number of tool calls allowed for this mission.",
                },
                "allow_combat": {
                    "type": "boolean",
                    "description": "Whether combat actions are permitted.",
                },
                "allow_purchase": {
                    "type": "boolean",
                    "description": "Whether purchase actions are permitted.",
                },
            },
            "additionalProperties": False,
            "description": "Execution limits and permissions for the worker.",
        },
        "observations": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "description": "Evidence or facts observed while pursuing the mission.",
        },
        "source_of_truth": {
            "type": "string",
            "minLength": 1,
            "description": "Authoritative source used to verify mission outcomes.",
        },
    },
    "required": [
        "mission_id",
        "objective",
        "issuer",
        "assignee",
        "status",
        "constraints",
    ],
    "additionalProperties": False,
}

MISSION_EXAMPLE: dict[str, Any] = {
    "mission_id": "group-unique-id-001",
    "objective": "Acquire resources and report verified economic outcome",
    "issuer": "coordinator",
    "assignee": "mining",
    "status": "proposed",
    "constraints": {
        "max_actions": 1,
        "allow_combat": False,
        "allow_purchase": False,
    },
    "observations": [],
    "source_of_truth": "SpaceMolt server response",
}

# ---------------------------------------------------------------------------
# 1. PLAN SCHEMA  –  only what the LLM generates
#    (mission_id, objective, constraints, role, tools → hum dete hain prompt mein)
# ---------------------------------------------------------------------------
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective_summary": {
            "type": "string",
            "description": "One-sentence restatement of the mission objective in your own words.",
        },
        "steps": {
            "type": "array",
            "description": "Ordered list of high-level steps to accomplish the mission.",
            "items": {
                "type": "object",
                "properties": {
                    "step_number": {"type": "integer"},
                    "description": {
                        "type": "string",
                        "description": "What to do in this step.",
                    },
                    "tool_hint": {
                        "type": "string",
                        "description": "The MCP tool most likely needed (e.g. 'spacemolt').",
                    },
                    "action_hint": {
                        "type": "string",
                        "description": "The action within the tool (e.g. 'travel', 'mine', 'sell').",
                    },
                },
                "required": ["step_number", "description"],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 15,
        },
        "success_criteria": {
            "type": "string",
            "description": "How to know the mission is complete.",
        },
        "risk_notes": {
            "type": "string",
            "description": "Potential risks or things to watch out for.",
        },
    },
    "required": ["objective_summary", "steps", "success_criteria"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# 2. TASK (ACTION) SCHEMA  –  returned by the LLM at each step of execution
# ---------------------------------------------------------------------------
TASK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {
            "type": "string",
            "description": (
                "Brief chain-of-thought reasoning: what has happened so far, "
                "what the plan says to do next, and why this action is chosen."
            ),
        },
        "action_type": {
            "type": "string",
            "enum": ["tool_call", "close_task"],
            "description": (
                "'tool_call' to invoke an MCP tool, or 'close_task' when the "
                "mission objective has been fully achieved."
            ),
        },
        "tool_name": {
            "type": "string",
            "description": "Name of the MCP tool to call (required when action_type is 'tool_call').",
        },
        "tool_arguments": {
            "type": "object",
            "description": (
                "Arguments dict for the MCP tool call. Must match the tool's "
                "input schema. Never include session_id."
            ),
        },
        "close_reason": {
            "type": "string",
            "description": "Why the mission is considered complete (required when action_type is 'close_task').",
        },
    },
    "required": ["thought", "action_type"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# 3. Constraint helpers  –  turn mission constraints into prompt text
#    and enforce hard limits in code
# ---------------------------------------------------------------------------

# Actions blocked by each boolean constraint flag.
# The worker checks these BEFORE calling the tool, so the LLM cannot bypass them.
BLOCKED_ACTIONS: dict[str, set[str]] = {
    "allow_combat":   {"attack", "hunt", "cloak", "self_destruct"},
    "allow_purchase": {"buy", "create_buy_order"},
}


def _constraints_to_prompt_lines(constraints: dict[str, Any]) -> list[str]:
    """Convert the mission constraints dict into human-readable bullet points
    for the LLM prompt.  Unknown keys are passed through as-is."""
    lines: list[str] = []
    for key, val in constraints.items():
        if key == "allow_combat" and not val:
            lines.append("- Do NOT use combat actions (attack, hunt, cloak, self_destruct).")
        elif key == "allow_purchase" and not val:
            lines.append("- Do NOT buy anything (no buy, no create_buy_order).")
        elif key == "max_actions":
            lines.append(f"- You may call tools at most {val} time(s).")
        else:
            # generic fallback for future / custom constraints
            lines.append(f"- {key}: {val}")
    return lines


def check_action_allowed(
    action: dict[str, Any],
    constraints: dict[str, Any],
    trajectory: list[dict[str, Any]],
) -> str | None:
    """Return an error string if the proposed action violates a hard constraint,
    or None if it is allowed.  Called by the worker BEFORE executing the tool.

    Parameters
    ----------
    action : dict       – the LLM's TASK_SCHEMA response (has tool_name, tool_arguments)
    constraints : dict  – from mission["constraints"]
    trajectory : list   – actions executed so far (to count occurrences)
    """
    tool_args = action.get("tool_arguments") or {}
    tool_action = tool_args.get("action", "")

    # Boolean flags: block entire categories of actions
    for flag, blocked in BLOCKED_ACTIONS.items():
        if not constraints.get(flag, True) and tool_action in blocked:
            return (
                f"Constraint violation: '{tool_action}' is blocked by "
                f"{flag}={constraints[flag]}."
            )

    # Numeric limits: count all tool-call actions in the trajectory.
    max_actions = constraints.get("max_actions")
    if max_actions is not None:
        action_count = sum(
            1 for entry in trajectory
            if entry.get("executed") is True
        )
        if action_count >= max_actions:
            return (
                f"Constraint violation: {action_count} tool action(s) already used, "
                f"limit is {max_actions}."
            )

    return None  # all good


# ---------------------------------------------------------------------------
# 4. Message builders  –  construct the `messages` list for structured_completion
#
#    What WE inject (from mission + WorkerState):
#      mission_id, objective, constraints, role, tools, game_state
#    What the LLM generates:
#      PLAN_SCHEMA → objective_summary, steps, success_criteria, risk_notes
#      TASK_SCHEMA → thought, action_type, tool_name, tool_arguments, close_reason
# ---------------------------------------------------------------------------

def build_plan_messages(
    *,
    role: str,
    mission: dict[str, Any],
    game_state: dict[str, Any] | None,
    tools_compact: list[dict[str, Any]],
    trajectory: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build the messages list for a planning call to structured_completion.

    Parameters
    ----------
    role : str          – "miner" or "trader"
    mission : dict      – the mission object (must have 'mission_id' and 'objective')
    game_state : dict   – latest game state from get_status (may be None on failure)
    tools_compact : list – from registry.for_llm_compact(role)
    trajectory : list   – actions and results from an earlier plan (optional)
    """
    role_desc = ROLE_PROMPTS.get(role, f"You are a {role} pilot in SpaceMolt.")

    system = (
        f"{role_desc}\n\n"
        "You are creating a step-by-step plan for a mission. "
        "The plan should be concrete and actionable: each step should map to "
        "one or two tool calls. Keep plans short (under 15 steps). "
        "Only use tools and actions from the provided tool list.\n\n"
        "Reply with ONLY a JSON object matching the required schema."
    )

    user_parts = [
        f"## Mission\n"
        f"- **Mission ID**: {mission.get('mission_id', 'unknown')}\n"
        f"- **Objective**: {mission.get('objective', 'No objective provided')}\n",
    ]

    if mission.get("details"):
        user_parts.append(f"- **Details**: {json.dumps(mission['details'], ensure_ascii=False)}\n")

    if game_state and not game_state.get("is_error"):
        state_str = json.dumps(game_state.get("content", game_state), ensure_ascii=False, indent=1)
        if len(state_str) > 3000:
            state_str = state_str[:3000] + "\n... (truncated)"
        user_parts.append(f"\n## Current Game State\n```json\n{state_str}\n```\n")

    if trajectory:
        user_parts.append(
            "\n## Previous Trajectory\n```json\n"
            f"{json.dumps(trajectory, ensure_ascii=False, indent=1)}\n```\n"
        )

    tools_str = json.dumps(tools_compact, ensure_ascii=False, indent=1)
    user_parts.append(f"\n## Available Tools\n```json\n{tools_str}\n```\n")

    # Constraints: fixed rules + mission-specific constraints
    constraint_lines = [
        "- Never include session_id in any tool arguments.",
        "- Keep the plan to 15 steps or fewer.",
        "- Each step should be achievable with the available tools.",
    ]
    user_parts.append("\n## Constraints\n" + "\n".join(constraint_lines) + "\n")

    mission_constraints = mission.get("constraints") or {}

    # constraint_lines.extend(_constraints_to_prompt_lines(mission_constraints))
    # user_parts.append("\n## Constraints\n" + "\n".join(constraint_lines) + "\n")

    user_parts.append(
        "\n## Mission Constraints (as received)\n```json\n"
        f"{json.dumps(mission_constraints, ensure_ascii=False, indent=2)}\n"
        "```\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def build_task_messages(
    *,
    role: str,
    mission: dict[str, Any],
    plan: dict[str, Any],
    game_state: dict[str, Any] | None,
    trajectory: list[dict[str, Any]],
    tools_compact: list[dict[str, Any]],
    call_number: int,
    max_calls: int = 20,
) -> list[dict[str, str]]:
    """Build the messages list for one action-selection step.

    Parameters
    ----------
    role : str              – "miner" or "trader"
    mission : dict          – the mission object
    plan : dict             – the plan generated by the planning call
    game_state : dict       – latest game state
    trajectory : list       – list of {action, result} dicts from prior steps
    tools_compact : list    – from registry.for_llm_compact(role)
    call_number : int       – which step we are on (0-based)
    max_calls : int         – budget of total LLM calls for this mission
    """
    role_desc = ROLE_PROMPTS.get(role, f"You are a {role} pilot in SpaceMolt.")

    system = (
        f"{role_desc}\n\n"
        "You are executing a plan step by step. At each turn you must choose "
        "exactly ONE action: either call a tool or close the task (if the "
        "mission objective has been fully achieved).\n\n"
        "Rules:\n"
        "- Pick the NEXT logical action from the plan, adapting if earlier "
        "  steps produced unexpected results.\n"
        "- Use only parameter names shown for the selected tool; never invent arguments.\n"
        "- If a tool result has is_error=true, correct the call from its error; do not repeat it unchanged.\n"
        "- Never include session_id in tool_arguments.\n"
        "- If the mission is truly complete, use action_type 'close_task'.\n"
        "- Do NOT close_task unless the objective is verifiably done.\n"
    )

    # Append mission-specific constraint rules to the system prompt
    mission_constraints = mission.get("constraints") or {}
    # constraint_rules = _constraints_to_prompt_lines(mission_constraints)
    # if constraint_rules:
    #      system += "\n".join(constraint_rules) + "\n"

    if mission_constraints:
        system += (
            "\nMission constraints (JSON, exactly as received):\n"
            "```json\n"
            f"{json.dumps(mission_constraints, ensure_ascii=False, indent=2)}\n"
            "```\n"
        )

    system += "\nReply with ONLY a JSON object matching the required schema."

    user_parts = [
        f"## Mission\n"
        f"- **Mission ID**: {mission.get('mission_id', 'unknown')}\n"
        f"- **Objective**: {mission.get('objective', 'No objective provided')}\n",
        f"\n## Plan\n```json\n{json.dumps(plan, ensure_ascii=False, indent=1)}\n```\n",
    ]

    # Current game state (refreshed)
    if game_state and not game_state.get("is_error"):
        state_str = json.dumps(game_state.get("content", game_state), ensure_ascii=False, indent=1)
        if len(state_str) > 3000:
            state_str = state_str[:3000] + "\n... (truncated)"
        user_parts.append(f"\n## Current Game State\n```json\n{state_str}\n```\n")

    # Trajectory of past actions
    if trajectory:
        recent = trajectory[-8:]
        traj_str = json.dumps(recent, ensure_ascii=False, indent=1)
        if len(traj_str) > 4000:
            traj_str = traj_str[:4000] + "\n... (truncated)"
        user_parts.append(f"\n## Trajectory (last {len(recent)} of {len(trajectory)} steps)\n```json\n{traj_str}\n```\n")
    else:
        user_parts.append("\n## Trajectory\nNo actions taken yet.\n")

    # Tools
    tools_str = json.dumps(tools_compact, ensure_ascii=False, indent=1)
    user_parts.append(f"\n## Available Tools\n```json\n{tools_str}\n```\n")

    # Budget info
    remaining = max_calls - call_number
    user_parts.append(
        f"\n## Budget\n"
        f"- Step {call_number + 1} of {max_calls} ({remaining} remaining)\n"
        f"- If you cannot finish in time, focus on the most valuable actions.\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]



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