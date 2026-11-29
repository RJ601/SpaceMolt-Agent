"""agent_client.py - the coordinator (A2A client).

Run from the project root, with the workers already running:

    $env:PYTHONPATH = ".;examples"
    python examples/agent_client.py --check-only          # just read both workers
    python examples/agent_client.py                       # miner + trader, 1 mission each
    python examples/agent_client.py --roles miner         # one role only

FLOW (per role, roles run side by side)
  1. READ      get_state from the worker over A2A  -> game state + queue status
  2. DECIDE    one LLM call (structured_completion) -> a mission_task
  3. ASSIGN    assign_mission over A2A              -> the worker queues it
  4. MONITOR   poll get_state until the worker says completed / failed
  5. VERIFY    read the state again and compare the goal metric with the
               snapshot taken before the mission.  The worker's word is only a
               signal; the client decides if the goal was really achieved.
  6. CLOSE     closed only if verified.  A failed mission is NEVER re-assigned.

Every step is written to the decision log (PATHS["decision_log"]).
Exit code: 0 all closed, 1 some mission not closed, 2 LLM permanently broken.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from typing import Any

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest, TaskState

from config import AGENTS, GROUP_ID, MAX_LLM_CALLS_PER_TASK, PATHS, SAFETY
from groq_plan import LLMError, LLMPermanentError, structured_completion
from scripts.evidence import record

AGENT = "coordinator"
A2A_TIMEOUT_S = 60.0       # one A2A request
POLL_SECONDS = 15.0        # get_state polling (no LLM involved, cheap)
MISSION_TIMEOUT_S = 900.0  # give up waiting for one mission (~20 LLM calls at 2/min)
ROLE_METRICS = {           # what can be measured, per role
    "miner": ["ore_mined", "credits"],
    "trader": ["credits"],
}


# ------------------------------------------------------------------ errors
class WorkerUnavailable(RuntimeError):
    """Network problem talking to a worker (maybe transient)."""


class WorkerRejected(RuntimeError):
    """The worker answered, but with a failed A2A task (reason in the message)."""


class WorkerStartupFailed(RuntimeError):
    """The worker itself could not log in / start. Retrying here cannot help."""


# ----------------------------------------------------------------- logging
def log(event: str, mission_id: str | None = None, **data: Any) -> None:
    record(event, agent=AGENT, task_id=mission_id, data=data, path=PATHS["decision_log"])


# ----------------------------------------------------- A2A link to a worker
class WorkerLink:
    """One A2A connection to one worker."""

    def __init__(self, role: str):
        cfg = AGENTS[role]
        self.role = role
        self.url = f"http://{cfg['host']}:{cfg['port']}"
        self._client = None

    async def open(self, attempts: int = 3) -> str:
        last: Exception | None = None
        for i in range(attempts):
            try:
                async with httpx.AsyncClient(timeout=20.0) as http:
                    card = await A2ACardResolver(httpx_client=http, base_url=self.url).get_agent_card()
                self._client = await create_client(
                    agent=card, client_config=ClientConfig(streaming=False))
                return card.name
            except Exception as exc:  # connection refused, bad card, ...
                last = exc
                await asyncio.sleep(2 * (i + 1))
        raise WorkerUnavailable(f"cannot reach {self.role} worker at {self.url}: {last}")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def _send(self, request: dict) -> tuple[bool, str, list[str]]:
        """Send one JSON request. Returns (ok, status_text, artifact_texts)."""
        message = new_text_message(json.dumps(request), role=Role.ROLE_USER)

        async def go():
            task = None
            async for response in self._client.send_message(SendMessageRequest(message=message)):
                if response.HasField("task"):
                    task = response.task
            return task

        try:
            task = await asyncio.wait_for(go(), timeout=A2A_TIMEOUT_S)
        except Exception as exc:
            raise WorkerUnavailable(f"{self.role} worker request failed: {exc}") from exc
        if task is None:
            raise WorkerUnavailable(f"{self.role} worker returned no task")
        status_text = ""
        if task.status.HasField("message"):
            status_text = "".join(p.text for p in task.status.message.parts)
        artifacts = [p.text for a in task.artifacts for p in a.parts if p.text]
        return task.status.state == TaskState.TASK_STATE_COMPLETED, status_text, artifacts

    async def get_state(self, attempts: int = 3) -> dict:
        """Fresh game state + queue status. Retries transient problems."""
        last = "unknown"
        for i in range(attempts):
            try:
                ok, text, artifacts = await self._send({"type": "get_state"})
                if ok and artifacts:
                    return json.loads(artifacts[0])
                if "startup failed" in text.lower():
                    raise WorkerStartupFailed(text)
                last = text or "empty reply"       # e.g. "not ready yet"
            except WorkerUnavailable as exc:
                last = str(exc)
            await asyncio.sleep(3 * (i + 1))
        raise WorkerUnavailable(f"{self.role}: get_state failed after {attempts} tries: {last}")

    async def assign(self, mission: dict, before: dict) -> None:
        """Queue a mission. Never blindly re-sent: a lost reply is checked via get_state."""
        try:
            ok, text, artifacts = await self._send({"type": "assign_mission", "mission": mission})
        except WorkerUnavailable:
            state = await self.get_state()          # did it arrive anyway?
            if mission_is_known(state, mission["mission_id"], before):
                return
            raise
        if not ok:
            raise WorkerRejected(text or "worker rejected the mission")
        try:
            accepted = json.loads(artifacts[0]).get("accepted") is True
        except (IndexError, ValueError, AttributeError):
            accepted = False
        if not accepted:
            raise WorkerRejected(f"worker did not accept the mission: {artifacts}")


# --------------------------------------------------------- reading the state
def find_number(obj: Any, key: str, depth: int = 0) -> float | None:
    """First numeric value stored under `key` anywhere in a nested structure."""
    if depth > 8:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() == key and isinstance(v, (int, float)) and not isinstance(v, bool):
                return v
        for v in obj.values():
            found = find_number(v, key, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_number(v, key, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, str):  # plain-text status: "credits: 1,250"
        if key.lower() == "credits":
            m = re.search(r"^\s*[^|\r\n]*\|\s*(\d[\d,]*)\s*cr\s*\|", obj, re.IGNORECASE)
            if m:
                return int(m.group(1).replace(",", ""))
        m = re.search(rf"\b{re.escape(key)}\b[\"'\s:=]+(\d[\d,]*)", obj, re.IGNORECASE)
        if m:
            return int(m.group(1).replace(",", ""))
    return None


def read_metric(state: dict, metric: str) -> float | None:
    return find_number(state.get("game_state"), metric)


def mission_is_known(state: dict, mission_id: str, before: dict) -> bool:
    current = state.get("current_mission")
    return (
        (isinstance(current, dict) and current.get("mission_id") == mission_id)
        or mission_id in (state.get("completed") or [])
        or mission_id in (state.get("failed") or [])
        or mission_id in (state.get("results") or {})
        or state.get("queued", 0) > before.get("queued", 0)
    )


def interpret(state: dict, mission_id: str) -> tuple[str, str]:
    """Turn the worker's state payload into (signal, reason).

    signal: completed | failed | active | queued.
    Uses `results` / `failed` when the worker sends them (patched worker);
    otherwise falls back on what the current a2a_worker.py exposes.
    """
    result = (state.get("results") or {}).get(mission_id)
    if isinstance(result, dict):
        outcome = str(result.get("outcome", "")).lower()
        reason = str(result.get("reason", ""))
        if outcome in ("completed", "close_requested", "closed"):
            return "completed", reason
        if outcome:
            return "failed", reason or outcome
    if mission_id in (state.get("failed") or []):
        return "failed", "worker reported failure"
    if mission_id in (state.get("completed") or []):
        return "completed", ""
    current = state.get("current_mission")
    if isinstance(current, dict) and current.get("mission_id") == mission_id:
        return "active", ""
    if state.get("queued", 0) > 0:
        return "queued", ""
    return "failed", "worker is idle but never reported this mission as completed"


# ------------------------------------------------ LLM: environment -> mission
def mission_schema(allowed_metrics: list[str]) -> dict:
    """What the LLM may decide. Everything else (ids, issuer, status...) is set by code."""
    return {
        "type": "object",
        "properties": {
            "objective": {"type": "string", "minLength": 10, "maxLength": 300},
            "verify": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": allowed_metrics},
                    "min_increase": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["metric", "min_increase"],
                "additionalProperties": False,
            },
            "max_actions": {"type": "integer", "minimum": 1, "maximum": 15},
            "reasoning": {"type": "string"},
        },
        "required": ["objective", "verify", "max_actions"],
        "additionalProperties": False,
    }


def _clip(value: Any, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " ...(truncated)"


def build_mission_messages(role: str, state: dict, metrics: dict, allowed: list[str]) -> list[dict]:
    game = state.get("game_state") or {}
    game_view = game.get("structured_content") or game.get("content") or game
    missions = (state.get("missions") or {}).get("content")
    system = (
        f"You are the coordinator of a two-pilot SpaceMolt fleet. Create exactly ONE small "
        f"mission for the {role} pilot, based on the pilot's current situation.\n"
        "Rules:\n"
        "- The objective must be one concrete sentence the pilot can finish in about 10 tool actions.\n"
        f"- 'verify.metric' must be one of {allowed}; 'verify.min_increase' is how much that "
        "number must rise for the mission to count as achieved. Keep it small and realistic.\n"
        "- No combat, no transfers to other players.\n"
        "- Reply with ONLY a JSON object matching the required schema."
    )
    user = (
        f"## Pilot role\n{role}\n\n"
        f"## Current measurable values\n{json.dumps(metrics)}\n\n"
        f"## Game state\n{_clip(game_view, 2500)}\n\n"
        f"## Missions offered by the game\n{_clip(missions, 1200)}\n\n"
        f"## Worker queue\ncurrent={_clip(state.get('current_mission'), 200)} "
        f"queued={state.get('queued')} completed={state.get('completed')}\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def create_mission(role: str, state: dict, metrics: dict, seq: int) -> dict:
    """One LLM call. Returns a complete mission_task dict (worker's MISSION_SCHEMA shape)."""
    mission_id = f"{GROUP_ID}-{role}-{int(time.time())}-{seq:03d}"
    allowed = list(metrics)
    messages = build_mission_messages(role, state, metrics, allowed)
    # structured_completion is synchronous (blocking sleeps): keep the event loop free.
    result = await asyncio.to_thread(
        structured_completion, messages, mission_schema(allowed),
        schema_name="mission_task", agent=AGENT, task_id=mission_id)
    d = result.data
    return {
        "mission_id": mission_id,
        "objective": d["objective"],
        "issuer": AGENT,
        "assignee": role,
        "status": "proposed",
        "details": {"verify": d["verify"], "reasoning": d.get("reasoning", "")},
        "constraints": {
            "max_actions": min(d["max_actions"], 15),
            "allow_combat": bool(SAFETY.get("combat", False)),   # never taken from the LLM
            "allow_purchase": role == "trader",
        },
        "observations": [],
        "source_of_truth": "SpaceMolt server response",
    }


# ------------------------------------------------------------- per-role run
async def wait_for_worker(link: WorkerLink, mission_id: str, timeout: float, poll: float):
    """Poll until the worker reports completed/failed, or the deadline passes."""
    deadline = time.monotonic() + timeout
    last_signal = None
    while time.monotonic() < deadline:
        state = await link.get_state()
        signal, reason = interpret(state, mission_id)
        if signal != last_signal:
            log("task.progress", mission_id, role=link.role, signal=signal)
            last_signal = signal
        if signal in ("completed", "failed"):
            return signal, reason, state
        await asyncio.sleep(poll)
    return "timeout", f"no result after {int(timeout)}s", await link.get_state()


def judge(mission: dict, signal: str, before: dict, after: dict) -> tuple[bool, str, dict]:
    """Decide from the game state (not the worker's claim) whether the goal was met."""
    verify = mission["details"]["verify"]
    metric, needed = verify["metric"], verify["min_increase"]
    b, a = read_metric(before, metric), read_metric(after, metric)
    evidence = {"metric": metric, "before": b, "after": a, "needed_increase": needed}
    if b is None or a is None:
        return False, "unverifiable: metric missing from game state", evidence
    gained = a - b
    evidence["gained"] = gained
    if gained >= needed:
        note = "goal achieved" if signal == "completed" else f"goal achieved although worker said {signal}"
        return True, note, evidence
    if signal == "completed":
        return False, "worker claimed completion but the game state does not show it", evidence
    return False, f"goal not achieved (worker signal: {signal})", evidence


async def run_one_mission(link: WorkerLink, role: str, seq: int, timeout: float, poll: float):
    before = await link.get_state()
    if before.get("current_mission") or before.get("queued", 0) > 0:
        return {"outcome": "worker_busy", "note": "worker already has a mission; not adding more"}
    metrics = {m: v for m in ROLE_METRICS[role] if (v := read_metric(before, m)) is not None}
    if not metrics:
        return {"outcome": "unverifiable",
                "note": "could not read any goal metric from the game state; refusing to start"}

    mission = await create_mission(role, before, metrics, seq)
    mid = mission["mission_id"]
    log("task.created", mid, role=role, mission=mission, baseline=metrics)

    await link.assign(mission, before)
    log("task.assigned", mid, role=role, url=link.url)
    print(f"[client] {role}: assigned {mid}: {mission['objective']}")

    signal, reason, after = await wait_for_worker(link, mid, timeout, poll)
    log("task.signal", mid, role=role, signal=signal, reason=reason)

    achieved, note, evidence = judge(mission, signal, before, after)
    log("task.verified", mid, role=role, achieved=achieved, note=note, **evidence)
    if achieved:
        log("task.closed", mid, role=role, status="completed")
        return {"outcome": "closed", "mission_id": mid, "note": note, "evidence": evidence}
    # Not achieved: record it and stop. The mission is NOT re-assigned.
    outcome = "unverified" if "unverifiable" in note else f"failed_{signal}"
    log("task.failed", mid, role=role, status="failed", outcome=outcome, note=note, reason=reason)
    return {"outcome": outcome, "mission_id": mid, "note": f"{note}. {reason}".strip(), "evidence": evidence}


async def run_role(role: str, missions: int, timeout: float, poll: float, check_only: bool) -> dict:
    link = WorkerLink(role)
    results: list[dict] = []
    try:
        name = await link.open()
        print(f"[client] {role}: connected to '{name}' at {link.url}")
        if check_only:
            state = await link.get_state()
            m = {k: read_metric(state, k) for k in ROLE_METRICS[role]}
            print(f"[client] {role}: metrics={m} queued={state.get('queued')} "
                  f"current={'yes' if state.get('current_mission') else 'no'} "
                  f"completed={state.get('completed')}")
            return {"role": role, "results": [{"outcome": "checked", "metrics": m}]}
        for seq in range(1, missions + 1):
            res = await run_one_mission(link, role, seq, timeout, poll)
            results.append(res)
            if res["outcome"] != "closed":
                break          # no retry loops: a failed mission ends this role's run
    except LLMPermanentError as exc:
        log("client.error", None, role=role, kind="llm_permanent", error=str(exc))
        print(f"[client] {role}: LLM cannot continue: {exc}", file=sys.stderr)
        return {"role": role, "results": results, "fatal": True}
    except LLMError as exc:                         # retries used up (transient / validation)
        log("client.error", None, role=role, kind="llm_gave_up", error=str(exc))
        results.append({"outcome": "mission_creation_failed", "note": str(exc)})
    except (WorkerUnavailable, WorkerRejected, WorkerStartupFailed) as exc:
        log("client.error", None, role=role, kind=type(exc).__name__, error=str(exc))
        results.append({"outcome": "worker_error", "note": str(exc)})
    finally:
        await link.close()
    return {"role": role, "results": results}


# --------------------------------------------------------------------- main
async def amain(args) -> int:
    roles = args.roles or sorted(AGENTS)
    outcomes = await asyncio.gather(
        *(run_role(r, args.missions, args.timeout, args.poll, args.check_only) for r in roles))
    print("\n=== client summary ===")
    code = 0
    for o in outcomes:
        for res in o["results"] or [{"outcome": "no_result"}]:
            print(f"{o['role']:>7}: {res['outcome']:<24} {res.get('note', '')}")
            if res["outcome"] not in ("closed", "checked"):
                code = max(code, 1)
        if o.get("fatal"):
            code = 2
    return code


def main() -> None:
    p = argparse.ArgumentParser(description="SpaceMolt coordinator (A2A client)")
    p.add_argument("--roles", nargs="+", choices=sorted(AGENTS), help="default: all roles")
    p.add_argument("--missions", type=int, default=1, help="missions per role (default 1)")
    p.add_argument("--timeout", type=float, default=MISSION_TIMEOUT_S, help="seconds to wait per mission")
    p.add_argument("--poll", type=float, default=POLL_SECONDS, help="seconds between state polls")
    p.add_argument("--check-only", action="store_true", help="read the workers; no LLM, no missions")
    args = p.parse_args()
    try:
        sys.exit(asyncio.run(amain(args)))
    except KeyboardInterrupt:
        print("\n[client] interrupted; workers keep running whatever they already have.")
        sys.exit(1)


if __name__ == "__main__":
    main()