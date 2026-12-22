import json
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()

MODEL = "claude-sonnet-5-6"
MAX_ROUNDS = 8
SYSTEM = (
    "You are ShopAssist, an online store's support assistant. "
    "Use the tools for orders and returns; the tools "
    "check the policy and tell you what is missing. When the "
    "policy refuses, our code hands the case to a person: give "
    "the customer the ticket number. Answer in two sentences."
)

ORDERS = {
    "ORD-87654321": {
        "item": "lamp",
        "status": "delivered",
        "delivered_days_ago": 45,
        "customer_id": "CUS-1001",
    },
}

TOOLS = [
    {
        "name": "lookup_order",
        "description": "Look up an order by its ID.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "start_return",
        "description": "Start a return for a delivered order inside "
                       "the 30-day window.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "escalate",
        "description": "Hand the case to a human agent with a short "
                       "reason. Use it when the customer needs a "
                       "person for something the tools cannot do.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]

case = {"customer_id": None, "order_id": None, "escalated": False}


def lookup_order(order_id):
    order = ORDERS.get(order_id)
    if order is None:
        return {"found": False, "message": "No order with this ID."}
    case["order_id"] = order_id
    return {"found": True, "order": order}


def start_return(order_id):
    order = ORDERS[order_id]
    if order["delivered_days_ago"] > 30:
        return {"isError": True, "errorCategory": "business",
                "isRetryable": False,
                "customerMessage": "Past the 30-day return window."}
    return {"return_label": "RET-2048"}


def escalate(reason):
    case["escalated"] = True
    return {"ticket": "ESC-507", "reason": reason}


TOOL_FUNCTIONS = {"lookup_order": lookup_order,
                  "start_return": start_return,
                  "escalate": escalate}


def before_tool(name, args):
    """The hook: runs before every tool call and can block it."""
    if case["customer_id"] is None:
        return {"isError": True, "errorCategory": "permission",
                "customerMessage": "Please sign in first."}
    order = ORDERS.get(args.get("order_id"))
    if order and order["customer_id"] != case["customer_id"]:
        return {"isError": True, "errorCategory": "permission",
                "customerMessage": "This order is not on your account."}
    if name == "start_return" and args["order_id"] != case["order_id"]:
        return {"isError": True, "errorCategory": "validation",
                "customerMessage": "Look up the order first."}
    return None


def run(text, signed_in=None):
    # Who is asking comes from the store's login session, not the chat.
    case.update(customer_id=signed_in, order_id=None, escalated=False)
    messages = [{"role": "user", "content": text}]
    for _ in range(MAX_ROUNDS):
        response = client.messages.create(
            model=MODEL, max_tokens=600,
            output_config={"effort": "low"},
            system=SYSTEM, tools=TOOLS, messages=messages,
        )
        if response.stop_reason != "tool_use":
            break
        messages.append({"role": "assistant",
                         "content": response.content})
        results = []
        for block in response.content:
            if block.type == "tool_use":
                output = before_tool(block.name, block.input)
                if output is None:
                    output = TOOL_FUNCTIONS[block.name](**block.input)
                if (output.get("errorCategory") == "business"
                        and not case["escalated"]):
                    output["ticket"] = escalate(
                        output["customerMessage"])["ticket"]
                print(f"  {block.name}({block.input}) -> {output}")
                results.append({"type": "tool_result",
                                "tool_use_id": block.id,
                                "content": json.dumps(output),
                                "is_error": bool(output.get("isError"))})
        messages.append({"role": "user", "content": results})
    else:
        escalate(f"No answer after {MAX_ROUNDS} rounds")
        print(f"ShopAssist: stopped after {MAX_ROUNDS} rounds; "
              "a person takes over.")
        print("case:", case)
        return
    for block in response.content:
        if block.type == "text":
            print("ShopAssist:", block.text)
    print("case:", case)


run("I want to return the lamp from order ORD-87654321.")
run("The lamp from order ORD-87654321 arrived broken and I want "
    "to return it.", signed_in="CUS-1001")
