"""
Lesson 2 — Multi-agent Supervisor pattern.

Mục tiêu học:
  1. Nhiều agent chuyên biệt cùng share 1 state.
  2. Supervisor dùng LLM + structured output để route.
  3. Recursion limit chống infinite loop.
  4. Cách dùng prebuilt create_react_agent làm sub-agent có tool.

Chạy:
  uv run python -m src.lesson2_supervisor "brief của anh"
"""

from __future__ import annotations

import operator
import os
import sys
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent  # API mới thay cho langgraph.prebuilt.create_react_agent
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()


# ── Tools ────────────────────────────────────────────────────────────────────

@tool
def web_search(query: str, max_results: int = 3) -> str:
    """Tìm web bằng DuckDuckGo. Trả về tiêu đề + snippet + URL."""
    from ddgs import DDGS  # package cũ `duckduckgo_search` đã đổi tên thành `ddgs`
    with DDGS() as ddgs:
        hits = list(ddgs.text(query, max_results=max_results))
    if not hits:
        return "no results"
    return "\n\n".join(f"[{h['title']}]({h['href']})\n{h['body']}" for h in hits)


# ── State ────────────────────────────────────────────────────────────────────

class TeamState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    next: str  # supervisor viết vào, conditional edge đọc để route


# ── Model factory ────────────────────────────────────────────────────────────

def llm(temp: float = 0.0) -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("Thiếu GOOGLE_API_KEY trong .env")
    return ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=temp)


# ── Supervisor — LLM router có structured output ─────────────────────────────

WORKERS = ["researcher", "writer", "critic"]


class Route(BaseModel):
    """Quyết định của Supervisor."""
    next: Literal["researcher", "writer", "critic", "FINISH"] = Field(
        description="worker kế tiếp; 'FINISH' khi bài đã đạt yêu cầu"
    )
    reason: str = Field(description="lý do ngắn cho quyết định")


SUPERVISOR_PROMPT = (
    "Bạn là Supervisor điều phối team gồm: researcher (search + tóm tắt nguồn), "
    "writer (viết draft), critic (chấm điểm draft, gợi ý sửa). "
    "Đọc lịch sử hội thoại và quyết định worker kế tiếp. Quy tắc:\n"
    "- Nếu chưa có research → 'researcher'.\n"
    "- Nếu có research nhưng chưa có draft → 'writer'.\n"
    "- Nếu có draft mới nhất chưa được critic đánh giá → 'critic'.\n"
    "- Nếu critic đã chấm ≥8/10 hoặc đã sửa ≥2 vòng → 'FINISH'.\n"
    "- Nếu critic đề xuất sửa và điểm <8 → 'writer' để viết lại.\n"
)


def supervisor_node(state: TeamState) -> dict:
    router_llm = llm().with_structured_output(Route)
    decision: Route = router_llm.invoke(
        [SystemMessage(SUPERVISOR_PROMPT), *state["messages"]]
    )
    log = AIMessage(f"[Supervisor] → {decision.next} — {decision.reason}")
    return {"next": decision.next, "messages": [log]}


# ── Worker: Researcher (dùng prebuilt ReAct để có tool loop) ─────────────────

researcher_agent = create_agent(
    model=llm(),
    tools=[web_search],
    system_prompt=(
        "Bạn là Researcher. Dựa trên brief mới nhất từ user, sinh query, "
        "gọi web_search, rồi tóm tắt 3-5 gạch đầu dòng thông tin quan trọng "
        "kèm nguồn URL. Chỉ tóm tắt, KHÔNG viết bài."
    ),
)


def researcher_node(state: TeamState) -> dict:
    result = researcher_agent.invoke({"messages": state["messages"]})
    # Lấy AIMessage cuối cùng của sub-agent làm "báo cáo" đưa vào state chính.
    summary = result["messages"][-1]
    return {"messages": [AIMessage(f"[Researcher]\n{_text(summary)}")]}


# ── Worker: Writer ───────────────────────────────────────────────────────────

WRITER_PROMPT = (
    "Bạn là Writer. Dựa trên brief + [Researcher] gần nhất trong lịch sử "
    "(và [Critic] nếu có gợi ý sửa), viết bài tiếng Việt đúng độ dài yêu cầu. "
    "Chỉ trả về BÀI VIẾT, không giải thích thêm."
)


def writer_node(state: TeamState) -> dict:
    reply = llm(temp=0.7).invoke([SystemMessage(WRITER_PROMPT), *state["messages"]])
    return {"messages": [AIMessage(f"[Writer]\n{_text(reply)}")]}


# ── Worker: Critic (có structured output để chấm điểm) ───────────────────────

class Critique(BaseModel):
    score: int = Field(ge=0, le=10, description="điểm 0-10")
    strengths: list[str] = Field(description="2-3 điểm mạnh")
    issues: list[str] = Field(description="2-3 vấn đề cần sửa")
    verdict: Literal["approve", "revise"]


CRITIC_PROMPT = (
    "Bạn là Critic khắt khe. Đánh giá [Writer] gần nhất theo tiêu chí: "
    "bám brief, chính xác so với [Researcher], mạch lạc, đúng độ dài. "
    "Chấm 0-10. ≥8 → approve; <8 → revise kèm issues cụ thể."
)


def critic_node(state: TeamState) -> dict:
    critic_llm = llm().with_structured_output(Critique)
    c: Critique = critic_llm.invoke(
        [SystemMessage(CRITIC_PROMPT), *state["messages"]]
    )
    body = (
        f"[Critic] score={c.score}/10 — {c.verdict}\n"
        f"strengths: {'; '.join(c.strengths)}\n"
        f"issues: {'; '.join(c.issues)}"
    )
    return {"messages": [AIMessage(body)]}


# ── Router edge ──────────────────────────────────────────────────────────────

def route_from_supervisor(state: TeamState) -> str:
    nxt = state["next"]
    return END if nxt == "FINISH" else nxt


# ── Graph ────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("researcher", researcher_node)
    g.add_node("writer", writer_node)
    g.add_node("critic", critic_node)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"researcher": "researcher", "writer": "writer", "critic": "critic", END: END},
    )
    # Sau khi worker chạy xong, luôn về supervisor để hỏi bước tiếp theo.
    for w in WORKERS:
        g.add_edge(w, "supervisor")

    return g.compile()


# ── Helpers + CLI ────────────────────────────────────────────────────────────

def _text(msg) -> str:
    """Trích text từ AIMessage của Gemini 3.x (content có thể là list)."""
    c = msg.content
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return str(c)


def main():
    brief = " ".join(sys.argv[1:]) or (
        "Viết bài 200 từ tiếng Việt giới thiệu LangGraph cho developer Python "
        "chưa từng dùng agent framework."
    )
    app = build_graph()

    print(f"\n▶ Brief: {brief}\n" + "─" * 60)
    # recursion_limit chống loop vô hạn nếu critic-writer cãi nhau mãi.
    final = app.invoke(
        {"messages": [HumanMessage(brief)], "next": ""},
        config={"recursion_limit": 15},
    )

    for msg in final["messages"]:
        text = _text(msg)
        if text.startswith("[") or msg.__class__.__name__ == "HumanMessage":
            prefix = "USER" if msg.__class__.__name__ == "HumanMessage" else ""
            print(f"\n{prefix}{text[:800]}")
            print("─" * 60)


if __name__ == "__main__":
    main()
