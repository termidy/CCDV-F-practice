import json
import re
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()

MODEL = "claude-sonnet-5-6"

SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {
            "type": ["string", "null"],
            "description": "null if there is no order number",
        },
        "item": {"type": "string"},
        "reason": {
            "type": "string",
            "enum": ["too_small", "too_big", "damaged", "other"],
        },
    },
    "required": ["order_id", "item", "reason"],
    "additionalProperties": False,
}


def ask_claude(messages):
    response = client.messages.create(
        model=MODEL,
        max_tokens=300,
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": SCHEMA},
        },
        messages=messages,
    )
    # A refusal or a reply cut off at max_tokens has no complete JSON.
    if response.stop_reason != "end_turn":
        print("  stopped early:", response.stop_reason)
        return None
    for block in response.content:
        if block.type == "text":
            return block.text
    return None


def is_valid(order_id):
    if order_id is None:
        return True
    # ORD-, then exactly eight digits: ORD-ABCDEFGH is not valid.
    return re.fullmatch(r"ORD-[0-9]{8}", order_id) is not None


def extract(email):
    prompt = ("Extract the return request from this "
              "customer email.\n\n" + email)
    messages = [{"role": "user", "content": prompt}]
    rejected = None
    for attempt in [1, 2, 3]:
        text = ask_claude(messages)
        if text is None:
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if data is None:
            error = "the reply is not valid JSON"
        elif is_valid(data["order_id"]):
            # Keep the number we rejected, so the caller can tell
            # "no order number" from "a number that was not valid".
            if rejected:
                data["rejected_order_id"] = rejected
            return data
        else:
            rejected = data["order_id"]
            error = "order_id " + repr(rejected) + " is not a valid order ID"
        print("  attempt", attempt, "rejected:", error)
        messages.append({"role": "assistant", "content": text})
        feedback = error + ". Fix it, or use null."
        messages.append({"role": "user", "content": feedback})
    return None


EMAILS = [
    "Hi, I want to return the blue jacket from order "
    "ORD-12345678. It arrived last week but it is too small. Alex",
    "Hello, the shoes I got are damaged. Please tell me how "
    "to send them back. Thanks, Sam",
    "The headphones from order ORD-7788 stopped working after "
    "two days. I want a return. Kim",
]

if __name__ == "__main__":
    for email in EMAILS:
        data = extract(email)
        print(data)
