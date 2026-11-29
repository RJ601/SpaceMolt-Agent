"""One strategic Groq planning request; no SpaceMolt game actions.
Set GROQ_API_KEY as an environment variable privately before running.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import groq
from groq import Groq
from jsonschema import Draft202012Validator

from scripts import budget
from scripts.evidence import record

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

REQUEST_TIMEOUT_S = 30.0
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 30.0
MAX_WAIT_S = 90.0  # a Retry-After longer than this is treated as a hard limit
TRANSIENT_STATUS = {408, 409, 425, 429}


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class LLMError(RuntimeError):
    """Base class for everything this module raises."""


class LLMPermanentError(LLMError):
    """Retrying cannot help: inform the user and exit."""


class LLMBudgetExhausted(LLMPermanentError):
    """Group request/token budget is used up."""


class LLMTransientRetriesExhausted(LLMError):
    """Provider kept failing transiently past the retry limit."""


class LLMValidationRetriesExhausted(LLMError):
    """Model kept returning invalid structured output past the retry limit."""


@dataclass
class StructuredResult:
    data: dict[str, Any]
    raw: str
    usage_in: int
    usage_out: int
    llm_calls: int  # provider calls made inside this invocation
    # usage_in / usage_out are TOTALS across every attempt, including rejected ones


# --------------------------------------------------------------------------
# Classification helpers
# --------------------------------------------------------------------------
def _body_text(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if body is None:
        return str(exc)
    try:
        return json.dumps(body, default=str)
    except Exception:
        return str(body)


def _is_json_validate_failed(exc: Exception) -> bool:
    # Groq answers HTTP 400 `json_validate_failed` when best-effort structured
    # output does not match the schema. That is a model problem, not a bad request.
    return "json_validate_failed" in _body_text(exc)


def _failed_generation(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict):
            return str(inner.get("failed_generation") or "")
    return ""


def classify(exc: Exception) -> str:
    """Return 'transient', 'validation' or 'permanent'."""
    if isinstance(exc, groq.APIConnectionError):  # includes APITimeoutError
        return "transient"
    if isinstance(exc, groq.APIStatusError):
        if _is_json_validate_failed(exc):
            return "validation"
        status = exc.status_code
        if status in TRANSIENT_STATUS or status >= 500:
            return "transient"
    return "permanent"  # 400/401/403/404/422, or an unexpected exception type


def _retry_after(exc: Exception) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after"))  # type: ignore[attr-defined]
    except Exception:
        return None


def _backoff(attempt: int, retry_after: float | None) -> float:
    ceiling = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (attempt - 1))
    delay = random.uniform(ceiling / 2, ceiling)
    return max(delay, retry_after) if retry_after is not None else delay


def _log_error(kind, attempt, error_type, message, *, agent, task_id,
               will_retry, backoff_s=0.0, **extra):
    """One consistent 'llm.error' decision-log event for every failure.

    kind: 'transient' | 'permanent' | 'validation' | 'budget'
    """
    record("llm.error", agent=agent, task_id=task_id, data={
        "model": MODEL, "kind": kind, "attempt": attempt, "error_type": error_type,
        "message": str(message)[:300], "will_retry": will_retry,
        "backoff_s": round(backoff_s, 2), **extra,
    })


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------
def _reserve(agent: str, task_id: str | None, attempt: int) -> int:
    """Reserve a budget slot; wait out the 60s window, fail hard on the caps."""
    for _ in range(10):
        try:
            return budget.reserve(MODEL)
        except RuntimeError as exc:
            db = budget.connection()
            try:
                used = budget.usage(db)
                oldest = db.execute(
                    "SELECT MIN(t) FROM usage WHERE status IN ('ok','reserved','failed') AND t>?",
                    (time.time() - 60,),
                ).fetchone()[0]
            finally:
                db.close()
            if used["requests"] >= budget.CAP_REQUESTS or used["tokens"] >= budget.CAP_TOKENS:
                _log_error("budget", attempt, "BudgetExhausted", used, agent=agent,
                           task_id=task_id, will_retry=False)
                raise LLMBudgetExhausted(f"LLM budget exhausted: {used}") from exc
            wait = max(1.0, (oldest or time.time()) + 60 - time.time() + 0.5)
            record("llm.rate_wait", agent=agent, task_id=task_id, data={"wait_s": round(wait, 1), **used})
            time.sleep(wait)
    raise LLMPermanentError("Could not reserve an LLM budget slot after 10 attempts")


# --------------------------------------------------------------------------
# Response validation
# --------------------------------------------------------------------------
def _check(raw: str, finish_reason: str | None, validator: Draft202012Validator):
    """Return (data, problems). Empty `problems` means the reply is acceptable."""
    if finish_reason == "length":
        return None, ["reply was cut off by the token limit; keep it shorter"]
    if not raw.strip():
        return None, ["reply was empty"]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [f"reply is not valid JSON: {exc.msg} at character {exc.pos}"]
    errors = sorted(validator.iter_errors(data), key=lambda e: [str(p) for p in e.absolute_path])
    problems = [f"{'.'.join(str(p) for p in e.absolute_path) or 'root'}: {e.message}" for e in errors]
    return (data if not problems else None), problems[:8]


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def structured_completion(
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    *,
    schema_name: str,
    agent: str,
    task_id: str | None = None,
    max_tokens: int = 1500,
    temperature: float = 0.2,
    max_transient_retries: int = 4,
    max_validation_retries: int = 2,
) -> StructuredResult:
    """Call Groq for a JSON object matching `schema`, handling all error classes."""
    if not os.environ.get("GROQ_API_KEY"):
        raise LLMPermanentError("Missing GROQ_API_KEY: set it as an environment variable.")
    Draft202012Validator.check_schema(schema)  # programmer error -> SchemaError
    validator = Draft202012Validator(schema)

    # max_retries=0: the SDK must not retry silently, or the budget ledger undercounts.
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0, timeout=REQUEST_TIMEOUT_S)
    extra = {"reasoning_effort": "low"} if "gpt-oss" in MODEL else {}

    transient = validation = calls = 0
    total_in = total_out = 0
    while True:
        reservation = _reserve(agent, task_id, calls + 1)
        calls += 1
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "strict": False, "schema": schema},
                },
                **extra,
            )
        except Exception as exc:  # classified below
            budget.complete(reservation, 0, 0, ok=False)
            kind = classify(exc)
            detail = f"{type(exc).__name__}: {str(exc)[:300]}"

            if kind == "permanent":
                _log_error("permanent", calls, type(exc).__name__, exc, agent=agent,
                           task_id=task_id, will_retry=False)
                raise LLMPermanentError(detail) from exc

            if kind == "transient":
                transient += 1
                retry_after = _retry_after(exc)
                if transient > max_transient_retries:
                    _log_error("permanent", calls, type(exc).__name__, exc, agent=agent,
                               task_id=task_id, will_retry=False, reason="transient retries exhausted")
                    raise LLMTransientRetriesExhausted(detail) from exc
                delay = _backoff(transient, retry_after)
                if delay > MAX_WAIT_S:  # e.g. daily quota: waiting is pointless
                    _log_error("permanent", calls, type(exc).__name__, exc, agent=agent,
                               task_id=task_id, will_retry=False, retry_after_s=retry_after)
                    raise LLMPermanentError(f"Provider asked for a {delay:.0f}s wait: {detail}") from exc
                _log_error("transient", calls, type(exc).__name__, exc, agent=agent,
                           task_id=task_id, will_retry=True, backoff_s=delay)
                time.sleep(delay)
                continue

            # kind == "validation": Groq rejected the model's own output
            raw = _failed_generation(exc)
            problems = ["the provider rejected your output as not matching the JSON schema"]
        else:
            usage = response.usage
            usage_in = getattr(usage, "prompt_tokens", 0) or 0
            usage_out = getattr(usage, "completion_tokens", 0) or 0
            budget.complete(reservation, usage_in, usage_out)
            total_in += usage_in
            total_out += usage_out
            choice = response.choices[0]
            raw = choice.message.content or ""
            data, problems = _check(raw, choice.finish_reason, validator)
            if not problems:
                record("llm.response", agent=agent, task_id=task_id,
                       data={"model": MODEL, "attempts": calls, "usage_in": total_in,
                             "usage_out": total_out, "response": data})
                return StructuredResult(data, raw, total_in, total_out, calls)

        # Shared path: bad structured output -> extend trajectory and retry
        validation += 1
        _log_error("validation", calls, "ValidationFailure", "; ".join(problems), agent=agent,
                   task_id=task_id, will_retry=validation <= max_validation_retries, raw=raw[:500])
        if validation > max_validation_retries:
            raise LLMValidationRetriesExhausted("; ".join(problems))
        messages.append({"role": "assistant", "content": raw[:2000] or "(empty reply)"})
        messages.append({
            "role": "user",
            "content": (
                "Your previous reply was rejected: " + "; ".join(problems) + ". "
                "Reply again with ONLY a JSON object that matches the required schema."
            ),
        })


# --------------------------------------------------------------------------
# Demo (replaces the old one-shot planning call; no gameplay)
# --------------------------------------------------------------------------
DEMO_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["checks", "risk_level"],
    "additionalProperties": False,
}


def main() -> int:
    messages = [
        {"role": "system", "content": "You are a cautious fleet coordinator. Return only JSON, no game actions."},
        {"role": "user", "content": "We have two pilots, limited fuel, and 250 credits. "
                                    "Give three safe checks before mining and an overall risk_level."},
    ]
    try:
        result = structured_completion(messages, DEMO_SCHEMA, schema_name="pre_mining_checks",
                                       agent="coordinator", task_id="plan-001", max_tokens=800)
    except LLMPermanentError as exc:
        print(f"[FATAL] LLM cannot continue: {exc}", file=sys.stderr)
        return 2
    except (LLMTransientRetriesExhausted, LLMValidationRetriesExhausted) as exc:
        print(f"[FAILED] LLM gave up after retries: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
