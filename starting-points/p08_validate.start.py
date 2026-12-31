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
    for block in response.content:
        if block.type == "text":
            return block.text


def extract(email):
    prompt = ("Extract the return request from this "
              "customer email.\n\n" + email)
    messages = [{"role": "user", "content": prompt}]
    return json.loads(ask_claude(messages))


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
