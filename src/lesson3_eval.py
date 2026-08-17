"""
Lesson 3 — Tracing + Eval cho multi-agent.

Mục tiêu học:
  1. Bật LangSmith tracing bằng env vars (không cần code riêng).
  2. Eval agent: chạy dataset test, chấm bằng rule + LLM-as-judge.
  3. Aggregate score, phát hiện regression khi đổi prompt/model.

Chạy:
  uv run python -m src.lesson3_eval

Xem trace tại: https://smith.langchain.com/projects (nếu đã set LANGSMITH_*)
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

# Import graph + helper từ Lesson 2 để tái dùng.
from src.lesson2_supervisor import _text, build_graph, llm


# ── Dataset — 3 test case (giữ nhỏ để không hit Gemini free rate limit) ─────

DATASET: list[dict] = [
    {
        "id": "langgraph_intro",
        "brief": "Viết đoạn 100 từ tiếng Việt giới thiệu LangGraph cho developer Python.",
        "target_length": 100,
        "must_mention": ["LangGraph", "agent"],
    },
    {
        "id": "rag_explain",
        "brief": "Viết đoạn 120 từ tiếng Việt giải thích Retrieval-Augmented Generation.",
        "target_length": 120,
        "must_mention": ["RAG", "retriev"],  # match retrieval / retrieve
    },
    {
        "id": "mcp_definition",
        "brief": "Viết đoạn 90 từ tiếng Việt định nghĩa Model Context Protocol (MCP).",
        "target_length": 90,
        "must_mention": ["MCP", "Anthropic"],
    },
]


# ── Evaluators ──────────────────────────────────────────────────────────────

def extract_writer_output(final_state: dict) -> str:
    """Lấy bài viết cuối cùng của Writer từ state."""
    for msg in reversed(final_state["messages"]):
        text = _text(msg)
        if text.startswith("[Writer]"):
            return text.replace("[Writer]\n", "", 1).strip()
    return ""


def extract_critic_score(final_state: dict) -> int | None:
    """Lấy score cuối cùng của Critic (integer 0-10)."""
    for msg in reversed(final_state["messages"]):
        text = _text(msg)
        m = re.search(r"\[Critic\] score=(\d+)/10", text)
        if m:
            return int(m.group(1))
    return None


def eval_length(article: str, target: int) -> tuple[bool, str]:
    """Pass nếu độ dài trong khoảng ±25% target."""
    n = len(article.split())
    lo, hi = int(target * 0.75), int(target * 1.25)
    ok = lo <= n <= hi
    return ok, f"{n} từ (mục tiêu {target}, chấp nhận {lo}-{hi})"


def eval_keywords(article: str, keywords: list[str]) -> tuple[bool, str]:
    """Pass nếu tất cả keyword xuất hiện (case-insensitive)."""
    lower = article.lower()
    missing = [k for k in keywords if k.lower() not in lower]
    return not missing, "đủ keywords" if not missing else f"thiếu: {missing}"


# LLM-as-judge — chấm chất lượng bằng LLM khác

class JudgeScore(BaseModel):
    score: int = Field(ge=0, le=10, description="chấm 0-10")
    reason: str = Field(description="lý do ngắn")


JUDGE_PROMPT = (
    "Bạn là giám khảo. Chấm bài viết dưới đây theo brief. "
    "Tiêu chí: chính xác thông tin, mạch lạc, đúng yêu cầu brief. "
    "Điểm 0-10, kèm 1 câu lý do."
)


def eval_llm_judge(brief: str, article: str) -> tuple[int, str]:
    judge = llm(temp=0.0).with_structured_output(JudgeScore)
    result: JudgeScore = judge.invoke([
        SystemMessage(JUDGE_PROMPT),
        HumanMessage(f"BRIEF:\n{brief}\n\nBÀI VIẾT:\n{article}"),
    ])
    return result.score, result.reason


# ── Runner ──────────────────────────────────────────────────────────────────

def run_case(app, case: dict) -> dict:
    """Chạy 1 case qua graph, extract output, chấm mọi eval."""
    t0 = time.time()
    final = app.invoke(
        {"messages": [HumanMessage(case["brief"])], "next": ""},
        config={"recursion_limit": 15, "metadata": {"case_id": case["id"]}},
    )
    duration = time.time() - t0

    article = extract_writer_output(final)
    critic_score = extract_critic_score(final)

    len_ok, len_msg = eval_length(article, case["target_length"])
    kw_ok, kw_msg = eval_keywords(article, case["must_mention"])
    judge_score, judge_reason = eval_llm_judge(case["brief"], article)

    return {
        "id": case["id"],
        "duration_s": round(duration, 1),
        "n_messages": len(final["messages"]),
        "critic_score": critic_score,
        "judge_score": judge_score,
        "judge_reason": judge_reason,
        "length_check": {"pass": len_ok, "detail": len_msg},
        "keyword_check": {"pass": kw_ok, "detail": kw_msg},
        "article_preview": article[:120] + "..." if len(article) > 120 else article,
    }


def print_report(results: list[dict]) -> None:
    print("\n" + "═" * 70)
    print(" EVAL REPORT ".center(70, "═"))
    print("═" * 70)

    # Per-case table
    print(f"\n{'case':<18} {'time':>6} {'critic':>7} {'judge':>6} {'len':>4} {'kw':>4}")
    print("─" * 70)
    for r in results:
        len_mark = "✓" if r["length_check"]["pass"] else "✗"
        kw_mark = "✓" if r["keyword_check"]["pass"] else "✗"
        print(
            f"{r['id']:<18} {r['duration_s']:>5}s "
            f"{r['critic_score'] or '-':>7} {r['judge_score']:>6} "
            f"{len_mark:>4} {kw_mark:>4}"
        )

    # Aggregate
    n = len(results)
    avg_critic = sum(r["critic_score"] or 0 for r in results) / n
    avg_judge = sum(r["judge_score"] for r in results) / n
    pass_len = sum(r["length_check"]["pass"] for r in results)
    pass_kw = sum(r["keyword_check"]["pass"] for r in results)
    avg_time = sum(r["duration_s"] for r in results) / n

    print("─" * 70)
    print(
        f"{'TỔNG':<18} {avg_time:>5.1f}s "
        f"{avg_critic:>7.1f} {avg_judge:>6.1f} "
        f"{pass_len}/{n:>2} {pass_kw}/{n:>2}"
    )
    print()

    # Chi tiết
    for r in results:
        print(f"─ {r['id']} ─")
        print(f"  length : {r['length_check']['detail']}")
        print(f"  kw     : {r['keyword_check']['detail']}")
        print(f"  judge  : {r['judge_reason']}")
        print(f"  preview: {r['article_preview']}")
        print()


def main():
    if os.getenv("LANGSMITH_TRACING") == "true" and os.getenv("LANGSMITH_API_KEY", "").startswith("lsv"):
        print(f"▶ Tracing: BẬT — xem tại https://smith.langchain.com/ "
              f"(project: {os.getenv('LANGSMITH_PROJECT', 'default')})")
    else:
        print("▶ Tracing: TẮT (thiếu LANGSMITH_TRACING/LANGSMITH_API_KEY trong .env)")

    app = build_graph()
    results = []
    for i, case in enumerate(DATASET, 1):
        print(f"\n[{i}/{len(DATASET)}] chạy case: {case['id']} ...")
        results.append(run_case(app, case))
        if i < len(DATASET):
            # Sleep để tránh Gemini free rate limit (~15 req/phút)
            time.sleep(5)

    print_report(results)

    # Save JSON để track qua thời gian
    out = Path(__file__).parent.parent / "eval_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ Đã lưu chi tiết vào {out}")


if __name__ == "__main__":
    main()
