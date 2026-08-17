"""
Lesson 4 — Client gọi graph qua LangGraph Server HTTP API.

Mục tiêu học:
  1. LangGraph Server expose 2 graph thành REST + streaming.
  2. Dùng SDK để tạo thread, gửi input, đọc output.
  3. Streaming events realtime (giống ChatGPT typing).

Trước khi chạy: mở terminal khác chạy `uv run langgraph dev` để bật server.

Chạy:
  uv run python -m src.lesson4_client                # sync mode
  uv run python -m src.lesson4_client stream         # streaming mode
"""

from __future__ import annotations

import sys

from langgraph_sdk import get_sync_client

SERVER_URL = "http://localhost:2024"


def demo_sync():
    """Sync: gửi input, chờ đến khi graph chạy xong, in state cuối."""
    client = get_sync_client(url=SERVER_URL)

    thread = client.threads.create()
    print(f"▶ Thread id: {thread['thread_id']}")

    result = client.runs.wait(
        thread_id=thread["thread_id"],
        assistant_id="single_agent",  # tên trong langgraph.json
        input={"messages": [{"role": "user", "content": "Tính 25 * 4 giúp mình"}]},
    )

    print(f"\n▶ Kết quả cuối:")
    for msg in result["messages"]:
        role = msg.get("type", msg.get("role", "?"))
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        tc = msg.get("tool_calls")
        if tc:
            calls = ", ".join(f"{c['name']}({c['args']})" for c in tc)
            print(f"  [{role.upper()}] → {calls}")
        else:
            print(f"  [{role.upper()}] {str(content)[:200]}")


def demo_stream():
    """Streaming: yield từng update sau mỗi node — thấy graph chạy realtime."""
    client = get_sync_client(url=SERVER_URL)

    thread = client.threads.create()
    print(f"▶ Thread id: {thread['thread_id']}\n")

    for chunk in client.runs.stream(
        thread_id=thread["thread_id"],
        assistant_id="supervisor",
        input={
            "messages": [{"role": "user", "content": "Viết đoạn 80 từ tiếng Việt về LangSmith."}],
            "next": "",
        },
        stream_mode="updates",  # yield state update sau mỗi node
    ):
        if chunk.event == "updates" and chunk.data:
            for node_name, update in chunk.data.items():
                msgs = update.get("messages", [])
                for m in msgs:
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                    print(f"[node={node_name}] {str(content)[:200]}\n")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sync"
    print(f"▶ Server: {SERVER_URL} | Mode: {mode}\n")
    if mode == "stream":
        demo_stream()
    else:
        demo_sync()


if __name__ == "__main__":
    main()
