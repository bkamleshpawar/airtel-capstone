"""E1: the contract for a ticket extraction. Defined ONCE, used twice:
build_prompt() writes it into the prompt, check() uses it to test the reply."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False,
                   "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False,
                "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Remove '!' and squeeze repeated spaces, so the prompt is shorter."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction + contract + optional feedback + the message LAST.
    The fake model reads everything after the last 'MESSAGE:' as the customer text,
    so the feedback must come BEFORE that line."""
    lines = ["Write only valid JSON following this contract",
             json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict: the reply must be a JSON object, nothing else. No repairing:
    a reply wrapped in a code fence is a failure."""
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("the reply is not JSON (%s)" % error.msg)
    if not isinstance(result, dict):
        raise ValueError("the reply is not a JSON object")
    return result


def check(result):
    """Return a list of problems (empty list = the reply follows the contract)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        kind = rule["type"]
        if kind == "string" and not isinstance(value, str):
            problems.append("%s must be a string" % key)
        elif kind == "boolean" and not isinstance(value, bool):
            problems.append("%s must be true or false" % key)
        elif kind == "number" and (isinstance(value, bool)
                                   or not isinstance(value, (int, float))):
            problems.append("%s must be a number" % key)   # a boolean is not a number
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, rule["allowed"]))
    return problems