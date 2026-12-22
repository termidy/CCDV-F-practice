import json
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()

MODEL = "claude-sonnet-5-6"
SYSTEM = (
    "You are ShopAssist, an online store's support assistant. "
    "Returns are accepted within 30 days of delivery. "
    "Answer in one or two sentences."
)

# The customer who is signed in. The app knows this, not Claude.
CUSTOMER_ID = "CUS-1001"

ORDERS = {
    "ORD-12345678": {
        "item": "jacket",
        "status": "delivered",
        "delivered_days_ago": 20,
        "customer_id": "CUS-1001",
    },
}

TOOLS = [
    {
        "name": "lookup_order",
        "description": "Look up an order by its ID. Returns the "
                       "item, the status and how many days ago "
                       "it was delivered.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID, like ORD-12345678",
                }
            },
            "required": ["order_id"],
        },
    }
]


def lookup_order(order_id):
    order = ORDERS.get(order_id)
    # Someone else's order looks the same as a missing one.
    if order is None or order["customer_id"] != CUSTOMER_ID:
        return None
    return {k: v for k, v in order.items() if k != "customer_id"}


messages = [{
    "role": "user",
    "content": "Can I still return the jacket "
               "from order ORD-12345678?",
}]

response = client.messages.create(
    model=MODEL,
    max_tokens=300,
    output_config={"effort": "low"},
    system=SYSTEM,
    tools=TOOLS,
    messages=messages,
)
print("stop_reason:", response.stop_reason)

# Claude may ask for more than one tool in one reply:
# answer every tool_use block, all in one user message.
results = []
for block in response.content:
    if block.type == "tool_use":
        print("Claude asks for:", block.name, block.input)
        result = lookup_order(block.input.get("order_id"))
        print("our code returns:", result)
        if result is None:
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": "No such order for this customer.",
                            "is_error": True})
        else:
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(result)})

if results:
    messages.append({"role": "assistant", "content": response.content})
    messages.append({"role": "user", "content": results})
    final = client.messages.create(
        model=MODEL,
        max_tokens=300,
        output_config={"effort": "low"},
        system=SYSTEM,
        tools=TOOLS,
        messages=messages,
    )
    print("stop_reason:", final.stop_reason)
else:
    final = response  # Claude answered without the tool
for block in final.content:
    if block.type == "text":
        print(block.text)
