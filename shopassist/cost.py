import json

# dollars per million tokens: input, output
PRICES = {
    "claude-sonnet-5-6": (2, 10),
}

tokens_in = tokens_out = 0
cost_in = cost_out = 0

for row in open("usage.jsonl"):
    call = json.loads(row)
    price_in, price_out = PRICES[call["model"]]
    tokens_in += call["input"]
    tokens_out += call["output"]
    cost_in += call["input"] * price_in / 1_000_000
    cost_out += call["output"] * price_out / 1_000_000

chat = cost_in + cost_out
print(f"input:  {tokens_in:6,} tokens  ${cost_in:.3f}")
print(f"output: {tokens_out:6,} tokens  ${cost_out:.3f}")
print(f"one chat:              ${chat:.3f}")
print(f"2,000 chats a day, 30 days: ${chat * 2000 * 30:,.0f}")
