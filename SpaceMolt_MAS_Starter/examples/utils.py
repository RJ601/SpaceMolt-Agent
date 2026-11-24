

# structured prompts for plan and steps

# ask_llm_for_plan

# ask_llm_next_action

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