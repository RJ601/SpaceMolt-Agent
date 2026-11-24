"""config.py

Loads config.json once, when this module is first imported, and exposes
every value as a module-level constant. Other files just do:

    from config import AGENTS, LLM_MODEL, PATHS

and never open config.json themselves, so there is one single place
where the settings are read.
"""
import json
from pathlib import Path

# config.json is expected to sit in the same folder as this file.
# Using __file__ (instead of a relative path like "config.json") means it is
# found correctly no matter which folder the script is launched from.
CONFIG_PATH = Path(__file__).parent / "config.json"

# Open the file as UTF-8 and parse it into a plain Python dict.
# If the file is missing or contains invalid JSON, this raises immediately
# at import time, so a broken config stops the program before anything starts.
with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    _cfg = json.load(_f)

# ---------------------------------------------------------------- identity
# Group ID, used in names and logs (e.g. "TeamSJ").
GROUP_ID = _cfg["group_id"]

# The two pilot usernames, as a list of strings.
PILOT_USERNAMES = _cfg["pilot_usernames"]

# Empire both pilots started in ("nebula").
STARTING_EMPIRE = _cfg["starting_empire"]

# ---------------------------------------------------------------- LLM
# Groq model name used by the coordinator and the workers.
LLM_MODEL = _cfg["llm_model"]

# ---------------------------------------------------------------- endpoints
# MCP server: tool discovery and all gameplay calls go through this.
MCP_ENDPOINT = _cfg["mcp_endpoint"]

# HTTP API used only for account registration / status (not for gameplay).
HTTP_BOOTSTRAP_ENDPOINT = _cfg["http_bootstrap_endpoint"]

# ---------------------------------------------------------------- agents
# Dict keyed by role, e.g. AGENTS["miner"] ->
#   {"pilot": "TeamSJ-P1-A", "host": "127.0.0.1", "port": 9999}
# The worker uses its entry to know which pilot to log in as and which port
# to serve on. The coordinator uses host + port to reach each worker.
AGENTS = _cfg["agents"]

# ---------------------------------------------------------------- limits
# Assignment limits: total runtime for the assessed run, in seconds.
MAX_ASSESSED_RUNTIME_SECONDS = _cfg["max_assessed_runtime_seconds"]

# Assignment limits: total Groq requests allowed across the whole group.
MAX_GROUP_LLM_REQUESTS = _cfg["max_group_llm_requests"]

# Assignment limits: total input + output tokens allowed across the group.
MAX_GROUP_INPUT_OUTPUT_TOKENS = _cfg["max_group_input_output_tokens"]

# Assignment limits: Groq requests allowed in any 60-second window.
MAX_LLM_REQUESTS_PER_60_SECONDS = _cfg["max_llm_requests_per_60_seconds"]

# Loop guard: max LLM calls for one task (plan creation and transient
# retries are not counted).
MAX_LLM_CALLS_PER_TASK = _cfg["max_llm_calls_per_task"]

# Loop guard: the same tool called this many times in a row means the LLM
# is stuck.
MAX_SAME_TOOL_IN_A_ROW = _cfg["max_same_tool_in_a_row"]

# ---------------------------------------------------------------- paths
# Dict with the keys: decision_log, error_log_dir, trajectory_dir, mission_log.
# These are plain strings exactly as written in config.json.
PATHS = _cfg["paths"]

# ---------------------------------------------------------------- safety
# Dict of safety flags (combat, external_transfers, unsafe_repeat_actions).
SAFETY = _cfg["safety"]