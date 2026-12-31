import json
import sys

for line in sys.stdin:
    event = json.loads(line)
    if event["type"] not in ("assistant", "user"):
        continue
    for block in event["message"]["content"]:
        if block["type"] == "tool_use":
            tool = block["input"]
            print("Claude uses:", block["name"], tool.get("skill") or tool.get("command"))
        elif block["type"] == "tool_result":
            print("  result:", block["content"][:100])
        elif block["type"] == "text" and event["type"] == "assistant":
            print("Claude:", block["text"].split("\n")[0])
