import json
from pathlib import Path

from validate import extract

requests = []
for path in sorted(Path("emails").glob("*.txt")):
    data = extract(path.read_text())
    if data is None:
        # Three failed attempts, or no usable reply: a person reads it.
        data = {"order_id": None, "item": None, "reason": None,
                "status": "extraction_failed"}
    elif data["order_id"]:
        data["status"] = "ok"
    elif data.get("rejected_order_id"):
        data["status"] = "invalid_id"   # a number, but not a valid one
    else:
        data["status"] = "missing_id"   # no order number in the email
    data["source_file"] = path.name
    requests.append(data)
    print(f"{path.name}  {str(data['order_id']):14} "
          f"{str(data['item']):12} {str(data['reason']):10} {data['status']}")

Path("return_requests.json").write_text(json.dumps(requests, indent=2))
print(len(requests), "requests saved,",
      sum(r["status"] != "ok" for r in requests), "need review")
