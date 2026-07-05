from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable


TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


def tokenize(text: object) -> list[str]:
    return [item.lower() for item in TOKEN_RE.findall(str(text or ""))]


def source_label(source: object) -> str:
    if not isinstance(source, dict):
        return ""
    chapter = str(source.get("chapter") or "")
    page_start = source.get("page_start", "")
    page_end = source.get("page_end", "")
    if page_start and page_end:
        pages = f"p.{page_start}" if page_start == page_end else f"p.{page_start}-{page_end}"
    elif page_start:
        pages = f"p.{page_start}"
    else:
        pages = ""
    return " / ".join(part for part in [chapter, pages] if part)


def row_text(row: dict[str, object]) -> str:
    source = row.get("source", {})
    chapter = source.get("chapter", "") if isinstance(source, dict) else ""
    headings = source.get("headings", []) if isinstance(source, dict) else []
    heading_text = " ".join(str(item) for item in headings) if isinstance(headings, list) else str(headings)
    return " ".join(
        str(part or "")
        for part in [
            row.get("instruction", ""),
            row.get("output", ""),
            row.get("question_type", ""),
            chapter,
            heading_text,
        ]
    )


def score_text(query_tokens: list[str], text_tokens: list[str]) -> float:
    if not query_tokens or not text_tokens:
        return 0.0
    query_counts = Counter(query_tokens)
    text_counts = Counter(text_tokens)
    overlap = sum(min(count, text_counts[token]) for token, count in query_counts.items())
    if overlap == 0:
        return 0.0
    coverage = overlap / max(1, len(query_counts))
    density = overlap / math.sqrt(len(text_tokens))
    return coverage + density


def retrieve_contexts(query: str, rows: Iterable[dict[str, object]], top_k: int = 4) -> list[dict[str, object]]:
    query_tokens = tokenize(query)
    scored: list[dict[str, object]] = []
    for row in rows:
        score = score_text(query_tokens, tokenize(row_text(row)))
        if score <= 0:
            continue
        scored.append(
            {
                "id": row.get("id", ""),
                "question": row.get("instruction", ""),
                "answer": row.get("output", ""),
                "question_type": row.get("question_type", ""),
                "source": source_label(row.get("source", {})),
                "score": round(score, 4),
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def build_rag_prompt(question: str, contexts: list[dict[str, object]]) -> str:
    if contexts:
        blocks = []
        for index, item in enumerate(contexts, start=1):
            blocks.append(
                "\n".join(
                    [
                        f"[{index}] 来源：{item.get('source', '未知来源')}；题型：{item.get('question_type', '')}",
                        f"相关问题：{item.get('question', '')}",
                        f"教材依据：{item.get('answer', '')}",
                    ]
                )
            )
        context_text = "\n\n".join(blocks)
    else:
        context_text = "未检索到高相关教材依据。"

    return f"""请基于下面的教材依据回答用户问题。

要求：
1. 优先使用教材依据中的信息，回答要准确、清晰、适合医学学习。
2. 如果教材依据不足，请明确说明“当前检索依据不足”，再给出谨慎的一般性解释。
3. 不要编造教材依据之外的信息。
4. 回答末尾用“参考依据”列出使用到的来源编号。

教材依据：
{context_text}

用户问题：
{question}
"""
