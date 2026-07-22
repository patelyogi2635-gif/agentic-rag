import httpx
import json

with httpx.stream(
    "POST",
    "http://localhost:8000/api/v1/chat/stream",
    json={"query": "What does the document say about evaluation methodology?"},
    timeout=60,
) as r:
    for line in r.iter_lines():
        if line.startswith("data:"):
            data = json.loads(line[len("data:"):])
            if "text" in data:
                print(data["text"], end="", flush=True)
            elif "route" in data:
                print(f"[route: {data['route']}]")
            elif "session_id" in data:
                print(f"\n\n[done — session_id: {data['session_id']}]")
print()