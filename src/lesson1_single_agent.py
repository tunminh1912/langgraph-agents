"""
Lesson 1 — Single ReAct agent (built manually with StateGraph).

Mục tiêu học:
  1. State là gì trong LangGraph (dict được reduce qua các node).
  2. Node và Edge: agent_node quyết định, tool_node thực thi.
  3. Conditional edge: dựa vào output có tool_call hay không để loop hoặc thoát.
  4. Tool binding: LLM biết gọi tool nào qua schema.

Chạy:
  uv run python -m src.lesson1_single_agent "câu hỏi của anh"
"""

from __future__ import annotations

import operator
import os
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

load_dotenv()


# ── Tools ────────────────────────────────────────────────────────────────────

@tool
def calculator(expression: str) -> str:
    """Tính biểu thức số học đơn giản (+, -, *, /, **, dấu ngoặc). Chỉ số, không biến."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "error: chỉ nhận số và toán tử + - * / ( ) ."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"error: {exc}"


@tool
def web_search(query: str, max_results: int = 3) -> str:
    """Tìm web bằng DuckDuckGo. Trả về tiêu đề + snippet + URL của top kết quả."""
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        hits = list(ddgs.text(query, max_results=max_results))
    if not hits:
        return "no results"
    return "\n\n".join(f"[{h['title']}]({h['href']})\n{h['body']}" for h in hits)


TOOLS = [calculator, web_search]


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # operator.add nối message mới vào cuối list — đây là "reducer" của LangGraph.
    messages: Annotated[list[AnyMessage], operator.add]


# ── Model ────────────────────────────────────────────────────────────────────

def build_llm():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("Thiếu GOOGLE_API_KEY trong .env")
    # Alias auto-update, không bị 404 khi Google deprecate bản pinned.
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
    return llm.bind_tools(TOOLS)


# ── Nodes ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Bạn là trợ lý dùng tool khi cần. "
    "Ưu tiên gọi calculator cho tính toán, web_search cho thông tin thời sự hoặc chưa chắc. "
    "Khi đã đủ dữ kiện, trả lời tiếng Việt ngắn gọn."
)


def agent_node(state: AgentState, llm):
    """Cho LLM xem toàn bộ hội thoại và quyết định: trả lời hoặc gọi tool."""
    reply = llm.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [reply]}


def should_continue(state: AgentState) -> str:
    """Nếu LLM vừa yêu cầu gọi tool → sang tool_node; ngược lại → END."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


# ── Graph ────────────────────────────────────────────────────────────────────

def build_graph():
    llm = build_llm()
    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda s: agent_node(s, llm))
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # tool xong quay lại agent để LLM đọc kết quả
    return graph.compile()


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    question = " ".join(sys.argv[1:]) or "2026 giải Nobel Hoà bình về tay ai? Và 137 * 42 bằng bao nhiêu?"
    app = build_graph()

    print(f"\n▶ Hỏi: {question}\n")
    final_state = app.invoke({"messages": [HumanMessage(question)]})

    for msg in final_state["messages"]:
        role = msg.__class__.__name__.replace("Message", "").upper()
        if getattr(msg, "tool_calls", None):
            calls = ", ".join(f"{c['name']}({c['args']})" for c in msg.tool_calls)
            print(f"[{role}] → gọi tool: {calls}")
        else:
            # Gemini 3.x trả content dạng list[dict] với các "part" (text, image…).
            if isinstance(msg.content, list):
                text = "".join(p.get("text", "") for p in msg.content if isinstance(p, dict))
            else:
                text = str(msg.content)
            print(f"[{role}] {text[:400]}")
        print()


if __name__ == "__main__":
    main()
