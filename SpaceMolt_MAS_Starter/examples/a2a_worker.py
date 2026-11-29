"""a2a_worker.py

One worker process = one pilot. The role (miner / trader) comes from the
command line:

    python a2a_worker.py --role miner
    python a2a_worker.py --role trader

What happens when it starts:
  1. The role's pilot name and port are read from config.AGENTS.
  2. The pilot password is asked once (hidden), before the server starts.
  3. The Agent Card is built and the A2A server starts, so the card is
     published at http://HOST:PORT/.well-known/agent-card.json
  4. In the background, the worker discovers the MCP tools, logs in to
     SpaceMolt, then reads the game state and the missions.

The game state and missions are kept in the WorkerState object below.
Sending them to the coordinator (via send_message) is a later step.
"""
import argparse
import asyncio
import getpass
import json
import re
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette

from a2a.helpers import get_message_text, new_task_from_user_message
from a2a.helpers import new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from config import AGENTS, PATHS  # {"miner": {"pilot":..., "host":..., "port":...}, ...}
from groq_plan import structured_completion
from scripts.evidence import record
from tools import MCP_URL, ToolRegistry, ToolRegistryError, call_mcp_tool, call_validated
from utils import check_action_allowed
from utils import PLAN_SCHEMA, TASK_SCHEMA, build_plan_messages, build_task_messages, _find_session_id, _redact

READY_TIMEOUT = 30  # login poora hone ka max intezar (seconds)

class WorkerState:
    """Everything this worker process knows about its own game session.

    One instance is created in main() and shared with the background login
    task (which fills it in) and with the A2A executor (which will read it).
    """

    def __init__(self, role: str, username: str, password: str):
        self.role = role                # "miner" or "trader"
        self.username = username        # pilot name from config
        self.password = password        # only kept until login succeeds
        self.registry = None            # ToolRegistry, set after discovery
        self.mcp_session = None         # open MCP ClientSession, set after connecting
        self.session_id = None          # SpaceMolt session id, set after login
        self.game_state = None          # normalized result of get_status
        self.missions = None            # normalized result of get_missions
        self.error = None               # text of the failure, if startup failed
        self.ready = asyncio.Event()    # set when startup finished (success OR failure)
        self.queue = asyncio.Queue()    # coordinator ke missions, FIFO
        self.current_mission = None     # jo mission abhi chal raha hai
        self.completed = []             # khatam hue mission ids


async def refresh_game_data(state: WorkerState) -> None:
    """Read the current game state and the missions from the game server.

    Both results are stored exactly as returned by call_validated, which
    includes the `is_error` flag. A failed call is therefore never stored as
    if it had succeeded; we only print a warning here.
    """
    # Game state: same call that probe.py makes.
    state.game_state = await call_validated(
        state.registry,
        "spacemolt",
        {"action": "get_status"},
        session_id=state.session_id,   # injected by our code, never by the LLM
        mcp_session=state.mcp_session,
    )
    if state.game_state["is_error"]:
        print(f"[{state.role}] WARNING get_status failed:",
              json.dumps(_redact(state.game_state["content"]), ensure_ascii=False))

    # Missions available to this pilot.
    state.missions = await call_validated(
        state.registry,
        "spacemolt",
        {"action": "get_missions"},
        session_id=state.session_id,
        mcp_session=state.mcp_session,
    )
    if state.missions["is_error"]:
        print(f"[{state.role}] WARNING get_missions failed:",
              json.dumps(_redact(state.missions["content"]), ensure_ascii=False))


async def run_game_session(state: WorkerState, stop_event: asyncio.Event) -> None:
    """Background task: discover tools, log in, load game data, stay connected.

    The MCP connection is opened with `async with`, so it only stays open
    while this function is running. After startup it therefore waits on
    `stop_event` and keeps the session alive until the server shuts down.
    """
    try:
        # 1) Discover the MCP tools (needed by call_validated for schema checks).
        state.registry = await ToolRegistry.discover()

        # 2) Open ONE MCP connection that this worker keeps for its whole life.
        async with streamable_http_client(MCP_URL) as (read, write):
            async with ClientSession(read, write) as mcp_session:
                await mcp_session.initialize()
                state.mcp_session = mcp_session

                # 3) Log in. Login is done by our code, never by the LLM,
                #    so the LLM never sees the password or the session id.
                login = await call_mcp_tool(
                    "spacemolt_auth",
                    {"action": "login", "username": state.username,
                     "password": state.password},
                    mcp_session=mcp_session,
                )
                if login["is_error"]:
                    raise RuntimeError(
                        "SpaceMolt login failed: "
                        + json.dumps(_redact(login["content"]), ensure_ascii=False)
                    )

                # 4) Pull the session id out of the login response.
                state.session_id = _find_session_id(
                    [login.get("structured_content"), login.get("content")]
                )
                if not state.session_id:
                    raise RuntimeError(
                        "Login returned no session_id; response (redacted): "
                        + json.dumps(_redact(login), ensure_ascii=False)
                    )

                # The password is no longer needed; do not keep it in memory.
                state.password = None
                print(f"[{state.role}] logged in as {state.username}")

                # 5) Read the game state and the missions.
                await refresh_game_data(state)
                print(f"[{state.role}] game state:",
                      json.dumps(_redact(state.game_state), indent=2, ensure_ascii=False))
                print(f"[{state.role}] missions:",
                      json.dumps(_redact(state.missions), indent=2, ensure_ascii=False))

                # Tell anyone waiting that startup is finished.
                state.ready.set()

                # 6) Keep the MCP session open until the server is stopping.
                await stop_event.wait()

    except Exception as exc:
        # Startup failed (discovery, connection, or login). Record why, print
        # it, and release anyone waiting on `ready` so they can see the error.
        state.error = str(exc)
        print(f"[{state.role}] STARTUP FAILED: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        state.ready.set()

async def run_mission_loop(state: WorkerState, stop_event: asyncio.Event) -> None:
    """Background task: queue se missions FIFO uthata hai, ek ek karke chalata hai."""
    # Login/startup khatam hone tak ruko
    await state.ready.wait()
    if state.error:
        return  # startup fail hua, chalane ko kuch nahi

    while not stop_event.is_set():
        # Queue se agla mission lo. 1 second ka timeout isliye ke
        # server band hone par stop_event check ho sake (warna get() hamesha atka rahega)
        try:
            mission = await asyncio.wait_for(state.queue.get(), timeout=1)
        except asyncio.TimeoutError:
            continue  # queue khali hai, dobara check karo

        state.current_mission = mission
        mission["status"] = "active"
        print(f"[{state.role}] starting mission {mission['mission_id']}")

        # Build the role-specific planning context from the live game state and tools.
        role = state.role
        tools_compact = state.registry.for_llm_compact(role)
        plan_messages = build_plan_messages(
            role=role, mission=mission, game_state=state.game_state, tools_compact=tools_compact
        )

        # Ask Groq for a structured plan that follows PLAN_SCHEMA.
        plan_result = await asyncio.to_thread(
            structured_completion,
            plan_messages,
            PLAN_SCHEMA,
            schema_name="mission_plan",
            agent=role,
            task_id=mission["mission_id"],
        )
        plan = plan_result.data

        # Keep one trajectory and call budget for this mission, including replans.
        trajectory = []
        outcome = "failed"
        limit = 20
        constraints = mission.get("constraints") or {}
        print(f"[{role}] plan: {plan['objective_summary']}")

        # Select one structured action per call using the current plan and trajectory.
        for call_no in range(limit):

            task_messages = build_task_messages(
                role=role, mission=mission, plan=plan, game_state=state.game_state,
                trajectory=trajectory, tools_compact=tools_compact,
                call_number=call_no, max_calls=limit)
            
            action_result = await asyncio.to_thread(
                structured_completion,
                task_messages,
                TASK_SCHEMA,
                schema_name="mission_action",
                agent=role,
                task_id=mission["mission_id"],
            )
            action = action_result.data

            # Treat close_task as a request; only SpaceMolt can confirm completion.
            if action["action_type"] == "close_task":
                completion = await call_validated(
                    state.registry, "spacemolt",
                    {"action": "complete_mission", "mission_id": mission["mission_id"]},
                    session_id=state.session_id, mcp_session=state.mcp_session)
                if not completion["is_error"]:
                    outcome = "completed"
                    break
                trajectory.append({"action": action, "result": completion})
                continue

            # Enforce mission constraints and reject malformed tool actions before execution.
            """
            constraint_error = check_action_allowed(action, constraints, trajectory)
            if constraint_error:
                result = {"is_error": True, "content": [constraint_error]}
                trajectory.append({"action": action, "result": result, "executed": False})
                continue
            """

            tool_name = action.get("tool_name")
            tool_arguments = action.get("tool_arguments")
            if not isinstance(tool_name, str) or not isinstance(tool_arguments, dict):
                trajectory.append({"action": action, "result": {"is_error": True, "content": ["missing tool fields"]}})
                continue

            # Three consecutive selections of one tool mean the plan is stuck.
            previous_tools = [
                entry["action"].get("tool_name")
                for entry in trajectory
                if entry.get("executed") is True
            ]
            if len(previous_tools) >= 2 and previous_tools[-2:] == [tool_name, tool_name]:
                result = {"is_error": True, "content": ["stuck: same tool selected three times in a row"]}
                trajectory.append({"action": action, "result": result, "executed": False})
                replan_messages = build_plan_messages(
                    role=role, mission=mission, game_state=state.game_state,
                    tools_compact=tools_compact, trajectory=trajectory,
                )
                plan_result = await asyncio.to_thread(
                    structured_completion,
                    replan_messages,
                    PLAN_SCHEMA,
                    schema_name="mission_replan",
                    agent=role,
                    task_id=mission["mission_id"],
                )
                plan = plan_result.data
                continue
            
            # Validate arguments, inject the worker's session ID, execute, and record the result.
            result = await call_validated(
                state.registry, tool_name, tool_arguments,
                session_id=state.session_id, mcp_session=state.mcp_session,
            )
            trajectory.append({"action": action, "result": result, "executed": True})

            # record() creates the missing file and parent directory, and stamps each JSONL event with UTC time_utc.
            record(
                "tool.result", agent=role, task_id=mission["mission_id"],
                data={"tool": tool_name, "arguments": tool_arguments, "result": result},
                path=PATHS["decision_log"],
            )

        # Dump the trajectory to the configured directory after the loop, using a safe filename.
        # Replace every character except ASCII letters, digits, "_" and "-" with "_".
        safe_mission_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(mission["mission_id"]))
        trajectory_path = Path(PATHS["trajectory_dir"]) / f"{safe_mission_id}.json"
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        with trajectory_path.open("w", encoding="utf-8") as trajectory_file:
            json.dump(_redact(trajectory), trajectory_file, ensure_ascii=False, indent=2)

        await asyncio.sleep(1)  # placeholder, asli kaam ki jagah

        mission["status"] = outcome
        if outcome == "completed":
            state.completed.append(mission["mission_id"])
        else:
            state.failed.append(mission["mission_id"])
        state.current_mission = None
        print(f"[{state.role}] mission {mission['mission_id']} ended: {outcome}")
        # loop dobara upar jaata hai = queue mein naya mission dekhta hai

class Worker(AgentExecutor):

    def __init__(self, role: str, state: WorkerState):
        self.role = role
        self.state = state

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        # A2A Task record (starter code wala, jaisa pehle tha)
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id,
                              context_id=task.context_id)

        async def fail(reason: str):
            await updater.update_status(state=TaskState.TASK_STATE_FAILED,
                                        message=new_text_message(reason))

        # Client ka message JSON mein parse karo
        raw = get_message_text(context.message) or ''
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            return await fail('Invalid request: message must be JSON')
        if not isinstance(req, dict):
            return await fail('Request must be a JSON object')

        # "type" dekh kar sahi handler par bhejo
        req_type = req.get('type')
        if req_type == 'get_state':
            await self._handle_get_state(updater, fail)
        elif req_type == 'assign_mission':
            await self._handle_assign_mission(updater, fail, req)
        else:
            await fail(f'Unknown request type: {req_type!r}')

    async def _handle_get_state(self, updater, fail) -> None:
        # Login/startup khatam hone ka intezar
        try:
            await asyncio.wait_for(self.state.ready.wait(), timeout=READY_TIMEOUT)
        except asyncio.TimeoutError:
            return await fail('Worker not ready yet (login still in progress)')
        if self.state.error:
            return await fail(f'Worker startup failed: {self.state.error}')

        # Client polling must not issue MCP status calls while a mission is
        # using the same session; refresh only when the worker is idle.
        if self.state.current_mission is None and self.state.queue.empty():
            try:
                await refresh_game_data(self.state)
            except ToolRegistryError as exc:
                return await fail(f'Could not refresh worker state from MCP: {exc}')

        # Client ko state + missions + apni queue ki halat bhi bhejo,
        # taake woh poll karke dekh sake ke worker kya kar raha hai
        payload = json.dumps(_redact({
            'role': self.role,
            'game_state': self.state.game_state,
            'missions': self.state.missions,
            'current_mission': self.state.current_mission,
            'queued': self.state.queue.qsize(),
            'completed': self.state.completed,
        }), ensure_ascii=False)
        await updater.add_artifact(parts=[new_text_part(text=payload, media_type='text/plain')])
        await updater.update_status(state=TaskState.TASK_STATE_COMPLETED,
                                    message=new_text_message('State sent'))

    async def _handle_assign_mission(self, updater, fail, req: dict) -> None:
        # Client ka bheja mission: {"type": "assign_mission", "mission": {...}}
        mission = req.get('mission')
        if not isinstance(mission, dict) or not mission.get('mission_id') or not mission.get('objective'):
            return await fail('Mission must be an object with mission_id and objective')

        # Queue mein daalo (put_nowait = foran, intezar nahi) aur seedha "accepted" bolo.
        # Mission chalana yahan nahi hota, woh run_mission_loop ka kaam hai.
        mission["status"] = "queued"
        self.state.queue.put_nowait(mission)

        await updater.add_artifact(parts=[new_text_part(
            text=json.dumps({'accepted': True, 'mission_id': mission['mission_id'],
                             'queued': self.state.queue.qsize()}),
            media_type='text/plain')])
        await updater.update_status(state=TaskState.TASK_STATE_COMPLETED,
                                    message=new_text_message('Mission accepted'))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        return


def main():
    # --- command line: only the role; pilot, host and port come from config.
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', required=True, choices=sorted(AGENTS))
    args = parser.parse_args()

    role = args.role
    cfg = AGENTS[role]                      # {"pilot":..., "host":..., "port":...}
    host, port, username = cfg["host"], cfg["port"], cfg["pilot"]

    # --- password is asked here (hidden), BEFORE the server starts, because
    #     getpass blocks and must not run inside the async server.
    password = getpass.getpass(f"Password for pilot {username} (hidden): ")
    if not password:
        raise SystemExit("A pilot password is required.")

    state = WorkerState(role, username, password)

    # --- Agent Card: this object is what gets published as agent-card.json.
    card = AgentCard(
        name=f'FAST {role.title()} Worker',
        description=f'{role} A2A worker for pilot {username}',
        version='0.1.0',
        default_input_modes=['text/plain'],
        default_output_modes=['text/plain'],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(
            protocol_binding='JSONRPC',
            url=f'http://{host}:{port}',
            protocol_version='1.0')],
        skills=[AgentSkill(
            id=f'{role}_task', name=f'{role.title()} Task',
            description='Acknowledges an assigned task',
            input_modes=['text/plain'], output_modes=['text/plain'],
            tags=['mas', 'training'], examples=['inspect current task'])],
    )

    handler = DefaultRequestHandler(agent_executor=Worker(role, state),
                                    task_store=InMemoryTaskStore(), agent_card=card)

    # --- Lifespan: runs once when the server starts and once when it stops.
    #     The server begins serving the card straight away; the login task
    #     runs in the background next to it.
    @asynccontextmanager
    async def lifespan(app):
        stop_event = asyncio.Event()
        login_task = asyncio.create_task(run_game_session(state, stop_event))
        mission_task = asyncio.create_task(run_mission_loop(state, stop_event))  # doosra task
        yield
        stop_event.set()
        await login_task
        await mission_task

    routes = [*create_agent_card_routes(card), *create_jsonrpc_routes(handler, '/')]
    print(f'A2A {role} at http://{host}:{port}/.well-known/agent-card.json')
    uvicorn.run(Starlette(routes=routes, lifespan=lifespan), host=host, port=port)


if __name__ == '__main__':
    main()