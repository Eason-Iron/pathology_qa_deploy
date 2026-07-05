from __future__ import annotations

import html
import json
import os
import re
import urllib.error
import urllib.request
from typing import Iterable

from pathology_rag import build_rag_prompt, retrieve_contexts

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_CHAT_MODEL = "deepseek-v4-flash"
REALTIME_SYSTEM_PROMPT = (
    "你是病理学教材问答助手。优先依据提供的教材参考依据回答，"
    "使用简洁、清晰、适合医学学习的中文。"
    "如果依据不足，要明确说明当前检索依据不足，不要编造教材中没有的结论。"
    "请尽量用 3 到 5 句完成回答，避免冗长展开。"
    "回答结尾请列出参考依据编号。"
)
MAX_REALTIME_CONTEXTS = 2
MAX_CONTEXT_ANSWER_CHARS = 140
LOW_CONFIDENCE_SCORE = 1.8
GENERIC_QUERY_PATTERNS = [
    "请根据病理学教材概括",
    "请根据教材概括",
    "请根据教材",
    "请解释",
    "请说明",
    "请简述",
    "请问",
    "什么是",
    "是什么",
    "的定义是什么",
    "的定义",
    "的概念是什么",
    "的概念",
    "有哪些",
]
DEFINITION_QUERY_PATTERNS = ["什么是", "的定义", "的概念"]


def load_deepseek_api_key() -> str:
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def configured_chat_model() -> str:
    return os.environ.get("DEEPSEEK_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL


def trim_text(text: object, limit: int) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + "..."


def query_focus(question: str) -> str:
    normalized = re.sub(r"\s+", "", str(question or ""))
    normalized = normalized.strip("，。！？,.!?：:；;（）()“”\"' ")
    for pattern in GENERIC_QUERY_PATTERNS:
        normalized = normalized.replace(pattern, "")
    normalized = normalized.strip("的")
    return normalized


def is_definition_query(question: str) -> bool:
    text = str(question or "")
    return any(pattern in text for pattern in DEFINITION_QUERY_PATTERNS)


def context_text(item: dict[str, object]) -> str:
    return " ".join(
        [
            str(item.get("question", "")),
            str(item.get("answer", "")),
            str(item.get("question_type", "")),
            str(item.get("source", "")),
        ]
    )


def context_bonus(focus: str, item: dict[str, object]) -> float:
    if not focus:
        return 0.0
    bonus = 0.0
    question = str(item.get("question", ""))
    answer = str(item.get("answer", ""))
    source = str(item.get("source", ""))
    combined = context_text(item)
    if focus in combined:
        bonus += 1.0
    if focus in question:
        bonus += 1.5
    if focus in source:
        bonus += 2.0
    if focus in answer:
        bonus += 0.5
    return bonus


def compact_context(item: dict[str, object]) -> dict[str, object]:
    compacted = dict(item)
    compacted["answer"] = trim_text(item.get("answer", ""), MAX_CONTEXT_ANSWER_CHARS)
    return compacted


def exact_focus_match(focus: str, item: dict[str, object]) -> bool:
    if not focus:
        return False
    question = str(item.get("question", ""))
    source = str(item.get("source", ""))
    patterns = [
        f"什么是{focus}",
        f"{focus}是什么",
        f"{focus}的定义",
        f"{focus}的概念",
    ]
    return any(pattern in question for pattern in patterns) or source.endswith(focus)


def select_realtime_contexts(question: str, rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    raw_contexts = retrieve_contexts(question, rows, top_k=8)
    focus = query_focus(question)
    ranked: list[tuple[float, dict[str, object]]] = []
    for item in raw_contexts:
        score = float(item.get("score", 0.0) or 0.0)
        ranked.append((score + context_bonus(focus, item), item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    if is_definition_query(question):
        exact_matches = [compact_context(item) for _, item in ranked if exact_focus_match(focus, item)]
        if exact_matches:
            return exact_matches[:MAX_REALTIME_CONTEXTS]
        if len(focus) <= 2:
            return []
    selected = [compact_context(item) for _, item in ranked[:MAX_REALTIME_CONTEXTS]]
    if not selected:
        return []
    top_score = float(selected[0].get("score", 0.0) or 0.0)
    if focus and context_bonus(focus, selected[0]) <= 0 and top_score < LOW_CONFIDENCE_SCORE:
        return []
    return selected


def contexts_to_reference_html(contexts: list[dict[str, object]]) -> str:
    title = "教材参考依据"
    if not contexts:
        return (
            '<div class="reference-card">'
            f"<h3>{title}</h3>"
            "<p>当前检索依据不足。</p>"
            "</div>"
        )

    items = []
    for index, item in enumerate(contexts, start=1):
        source = html.escape(str(item.get("source", "")))
        question_type = html.escape(str(item.get("question_type", "")))
        answer = html.escape(str(item.get("answer", "")))
        items.append(
            "<li>"
            f"<strong>[{index}]</strong> {source} | {question_type}<br>"
            f"{answer}"
            "</li>"
        )
    return (
        '<div class="reference-card">'
        f"<h3>{title}</h3>"
        "<ol>"
        + "".join(items)
        + "</ol>"
        "</div>"
    )


def build_chat_messages(question: str, contexts: list[dict[str, object]]) -> list[dict[str, str]]:
    prompt = build_rag_prompt(question, contexts).replace("教材依据：", "教材参考依据：", 1)
    return [
        {"role": "system", "content": REALTIME_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def prepare_realtime_question(question: str, rows: Iterable[dict[str, object]]) -> dict[str, object]:
    normalized_question = str(question or "").strip()
    if not normalized_question:
        raise ValueError("请输入问题后再提交。")

    contexts = select_realtime_contexts(normalized_question, rows)
    prompt = build_rag_prompt(normalized_question, contexts)
    return {
        "question": normalized_question,
        "contexts": contexts,
        "references_html": contexts_to_reference_html(contexts),
        "prompt": prompt,
    }


def missing_api_key_message() -> str:
    return "服务器未配置 DEEPSEEK_API_KEY，暂时无法使用实时问答。"


def extract_stream_delta(line: str) -> str:
    if not str(line).startswith("data: "):
        return ""

    payload = line[6:].strip()
    if payload == "[DONE]":
        return ""

    data = json.loads(payload)
    return str(data["choices"][0]["delta"].get("content", ""))


def sse_chat_completion(
    question: str,
    contexts: list[dict[str, object]],
    *,
    api_key: str | None = None,
    model: str | None = None,
):
    resolved_key = (api_key or load_deepseek_api_key()).strip()
    if not resolved_key:
        raise RuntimeError(missing_api_key_message())

    payload = json.dumps(
        {
            "model": model or configured_chat_model(),
            "messages": build_chat_messages(question, contexts),
            "stream": True,
            "thinking": {"type": "disabled"},
            "temperature": 0.2,
            "max_tokens": 320,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                delta = extract_stream_delta(line)
                if delta:
                    yield delta
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore").strip()
        if detail:
            raise RuntimeError(f"DeepSeek API 请求失败：{exc.code} {detail}") from exc
        raise RuntimeError(f"DeepSeek API 请求失败：{exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"DeepSeek API 连接失败：{exc.reason}") from exc
