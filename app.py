from __future__ import annotations

import html
import json
import os
import random
from pathlib import Path

import gradio as gr
import pandas as pd

from realtime_qa import prepare_realtime_question, sse_chat_completion


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data_processed"
FINAL_DIR = DATA_DIR / "qa_dataset_final"
EVAL_DIR = ROOT / "outputs" / "eval"
CONFIG_DIR = ROOT / "configs"


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


GRADIO_SERVER_NAME = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1").strip() or "127.0.0.1"
GRADIO_SERVER_PORT = env_int("GRADIO_SERVER_PORT", 7860)
GRADIO_ROOT_PATH = os.environ.get("GRADIO_ROOT_PATH", "").strip()
GRADIO_SHARE = env_bool("GRADIO_SHARE", default=False)


def read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


qa_rows = read_jsonl(FINAL_DIR / "pathology_qa_final.jsonl")
quality_report = read_json(FINAL_DIR / "final_quality_report.json", {})
eval_summary = read_json(EVAL_DIR / "eval_summary.json", [])
qwen_predictions = read_jsonl(EVAL_DIR / "qwen_lora_predictions.jsonl")
deepseek_predictions = read_jsonl(EVAL_DIR / "deepseek_lora_predictions.jsonl")
eval_report_md = (EVAL_DIR / "model_comparison_report.md").read_text(encoding="utf-8") if (EVAL_DIR / "model_comparison_report.md").exists() else ""
qwen_config = read_json(CONFIG_DIR / "qwen_1_5b_lora.json", {})
deepseek_config = read_json(CONFIG_DIR / "deepseek_r1_distill_qwen_1_5b_lora.json", {})


def source_text(row: dict) -> str:
    source = row.get("source", {})
    chapter = source.get("chapter", "") if isinstance(source, dict) else ""
    page_start = source.get("page_start", "") if isinstance(source, dict) else ""
    page_end = source.get("page_end", "") if isinstance(source, dict) else ""
    if page_start == page_end:
        pages = f"p.{page_start}"
    else:
        pages = f"p.{page_start}-{page_end}"
    return f"{chapter} / {pages}".strip(" /")


qa_df = pd.DataFrame(
    [
        {
            "id": row.get("id", ""),
            "问题": row.get("instruction", ""),
            "答案": row.get("output", ""),
            "题型": row.get("question_type", ""),
            "来源": source_text(row),
            "AI辅助": "是" if row.get("ai_assisted_answer_generation") else "否",
        }
        for row in qa_rows
    ]
)

qwen_by_index = {row.get("index"): row for row in qwen_predictions}
deepseek_by_index = {row.get("index"): row for row in deepseek_predictions}
comparison_rows = []
for index in sorted(set(qwen_by_index) & set(deepseek_by_index)):
    qrow = qwen_by_index[index]
    drow = deepseek_by_index[index]
    comparison_rows.append(
        {
            "index": index,
            "question": qrow.get("question", ""),
            "reference": qrow.get("reference", ""),
            "qwen": qrow.get("prediction", ""),
            "deepseek": drow.get("prediction", ""),
        }
    )


def metric_table() -> pd.DataFrame:
    rows = []
    for item in eval_summary:
        model_name = "Qwen2.5-1.5B-LoRA" if "qwen" in item.get("file", "").lower() else "DeepSeek-R1-Distill-Qwen-1.5B-LoRA"
        rows.append(
            {
                "模型": model_name,
                "测试样本": item.get("count", 0),
                "Char-F1": item.get("avg_char_f1", 0),
                "Jaccard": item.get("avg_jaccard", 0),
                "回答长度比例": item.get("avg_length_ratio", 0),
                "异常输出": item.get("bad_outputs", 0),
            }
        )
    return pd.DataFrame(rows)


def config_table(config: dict) -> pd.DataFrame:
    keys = [
        "model_name_or_path",
        "output_dir",
        "max_seq_length",
        "num_train_epochs",
        "learning_rate",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "use_4bit",
    ]
    return pd.DataFrame([{"参数": key, "值": json.dumps(config.get(key, ""), ensure_ascii=False)} for key in keys])


def dataset_stats() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"指标": "最终问答总数", "值": quality_report.get("total", len(qa_rows))},
            {"指标": "训练集", "值": quality_report.get("train", 0)},
            {"指标": "验证集", "值": quality_report.get("val", 0)},
            {"指标": "测试集", "值": quality_report.get("test", 0)},
            {"指标": "重复问题", "值": quality_report.get("duplicate_questions", 0)},
            {"指标": "PDF 残片答案", "值": quality_report.get("pdf_residue_answers", 0)},
            {"指标": "医学一致性问题", "值": quality_report.get("medical_consistent_false", 0)},
            {"指标": "AI 辅助答案生成", "值": quality_report.get("ai_assisted_answer_generation", 0)},
        ]
    )


def truncate_text(value: object, limit: int = 260) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def dataframe_to_html_table(df: pd.DataFrame, max_rows: int | None = None, note: str = "") -> str:
    rows = df.head(max_rows) if max_rows else df
    header_cells = "".join(f"<th>{html.escape(str(column))}</th>" for column in rows.columns)
    body_rows = []
    for _, row in rows.iterrows():
        cells = "".join(f"<td>{html.escape(truncate_text(row[column]))}</td>" for column in rows.columns)
        body_rows.append(f"<tr>{cells}</tr>")
    body = "\n".join(body_rows) if body_rows else f"<tr><td colspan=\"{len(rows.columns) or 1}\">暂无数据</td></tr>"
    note_html = f"<div class=\"table-note\">{html.escape(note)}</div>" if note else ""
    return f"""
    <div class="data-table-wrap">
      {note_html}
      <table class="data-table">
        <thead><tr>{header_cells}</tr></thead>
        <tbody>{body}</tbody>
      </table>
    </div>
    """


def status_message(text: str) -> str:
    return f'<div class="status-message">{html.escape(text)}</div>'


def empty_realtime_reference() -> str:
    return """
    <div class="reference-card">
      <h3>教材参考依据</h3>
      <p>提交问题后，这里会展示本次回答使用到的教材参考依据。</p>
    </div>
    """


def normalize_chat_history(history: list[list[str | None]] | None) -> list[list[str]]:
    normalized: list[list[str]] = []
    for item in history or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            normalized.append([str(item[0] or ""), str(item[1] or "")])
    return normalized


def chatbot_history(history: list[list[str]]) -> list[tuple[str, str]]:
    return [(item[0], item[1]) for item in history]


def realtime_question_update(value: str = "", interactive: bool = True):
    return gr.update(value=value, interactive=interactive)


def empty_realtime_payload() -> dict[str, object]:
    return {"ready": False}


def clear_realtime_chat():
    return [], realtime_question_update("", interactive=True), status_message("实时问答已清空。"), empty_realtime_reference(), empty_realtime_payload()


def prepare_realtime_turn(question: str, history: list[list[str | None]] | None):
    chat_history = normalize_chat_history(history)
    question_text = str(question or "").strip()
    reference_html = empty_realtime_reference()

    try:
        payload = prepare_realtime_question(question_text, qa_rows)
    except ValueError as exc:
        error_text = str(exc)
        if question_text:
            chat_history.append([question_text, error_text])
        return (
            chatbot_history(chat_history),
            status_message(error_text),
            reference_html,
            empty_realtime_payload(),
        )

    user_question = str(payload.get("question", question_text))
    contexts = payload.get("contexts", [])
    reference_html = str(payload.get("references_html") or reference_html)
    has_contexts = bool(contexts)
    initial_status = "已检索到教材参考依据，正在生成回答..." if has_contexts else "当前未检索到高相关教材依据，正在给出谨慎回答..."
    chat_history.append([user_question, ""])
    payload_state = {
        "ready": True,
        "question": user_question,
        "contexts": contexts,
        "references_html": reference_html,
        "has_contexts": has_contexts,
    }
    return (
        chatbot_history(chat_history),
        status_message(initial_status),
        reference_html,
        payload_state,
    )


def stream_rag_message(
    payload: dict[str, object] | None,
    history: list[list[str | None]] | None,
    current_status: str,
    current_reference: str,
):
    chat_history = normalize_chat_history(history)
    payload = payload or empty_realtime_payload()
    if not payload.get("ready"):
        yield chatbot_history(chat_history), current_status, current_reference
        return

    user_question = str(payload.get("question", ""))
    contexts = payload.get("contexts", [])
    reference_html = str(payload.get("references_html") or current_reference or empty_realtime_reference())
    has_contexts = bool(payload.get("has_contexts", bool(contexts)))
    streaming_status = "正在根据教材参考依据生成回答..." if has_contexts else "当前未检索到高相关教材依据，正在给出谨慎回答..."

    answer_parts: list[str] = []
    try:
        for delta in sse_chat_completion(user_question, contexts):
            answer_parts.append(str(delta))
            chat_history[-1][1] = "".join(answer_parts)
            yield chatbot_history(chat_history), status_message(streaming_status), reference_html
    except RuntimeError as exc:
        error_text = str(exc)
        chat_history[-1][1] = error_text
        yield chatbot_history(chat_history), status_message(error_text), reference_html
        return
    except Exception as exc:
        error_text = f"实时问答暂时不可用：{exc}"
        chat_history[-1][1] = error_text
        yield chatbot_history(chat_history), status_message(error_text), reference_html
        return

    if not answer_parts:
        empty_answer_message = "模型暂未返回有效回答，请稍后重试。"
        chat_history[-1][1] = empty_answer_message
        yield chatbot_history(chat_history), status_message(empty_answer_message), reference_html
        return

    yield chatbot_history(chat_history), status_message("实时问答完成。"), reference_html


def filter_dataset(chapter: str, qtype: str, keyword: str) -> pd.DataFrame:
    df = qa_df.copy()
    if chapter and chapter != "全部":
        df = df[df["来源"].str.contains(chapter, regex=False)]
    if qtype and qtype != "全部":
        df = df[df["题型"] == qtype]
    if keyword:
        df = df[df["问题"].str.contains(keyword, regex=False) | df["答案"].str.contains(keyword, regex=False)]
    return df[["id", "问题", "答案", "题型", "来源", "AI辅助"]].head(80)


def filter_dataset_html(chapter: str, qtype: str, keyword: str) -> str:
    df = filter_dataset(chapter, qtype, keyword)
    return dataframe_to_html_table(df, note=f"当前展示前 {len(df)} 条匹配结果。可通过章节、题型或关键词缩小范围。")


def get_qa_by_id(item_id: str) -> dict | None:
    for row in qa_rows:
        if row.get("id") == item_id:
            return row
    return None


def add_favorite_from_id(item_id: str, favorites: list[dict] | None):
    favorites = favorites or []
    row = get_qa_by_id(item_id)
    if not row:
        return favorites, status_message("没有找到该条目。"), favorites_table(favorites), favorites_markdown(favorites)
    if any(item.get("id") == row.get("id") for item in favorites):
        return favorites, status_message("这条已经在收藏集中。"), favorites_table(favorites), favorites_markdown(favorites)
    item = {
        "id": row.get("id", ""),
        "问题": row.get("instruction", ""),
        "答案": row.get("output", ""),
        "题型": row.get("question_type", ""),
        "来源": source_text(row),
    }
    favorites.append(item)
    return favorites, status_message(f"已加入收藏：{item['问题']}"), favorites_table(favorites), favorites_markdown(favorites)


def remove_favorite(item_id: str, favorites: list[dict] | None):
    favorites = favorites or []
    favorites = [item for item in favorites if item.get("id") != item_id]
    return favorites, status_message(f"已移除：{item_id}"), favorites_table(favorites), favorites_markdown(favorites)


def clear_favorites():
    favorites: list[dict] = []
    return favorites, status_message("收藏集已清空。"), favorites_table(favorites), favorites_markdown(favorites)


def favorites_table(favorites: list[dict] | None) -> str:
    favorites = favorites or []
    if not favorites:
        return '<div class="empty-state">暂无收藏。可以在问答对比或数据集浏览中输入条目 id 后加入收藏。</div>'
    df = pd.DataFrame([{k: item.get(k, "") for k in ["id", "问题", "题型", "来源"]} for item in favorites])
    return dataframe_to_html_table(df)


def favorites_markdown(favorites: list[dict] | None) -> str:
    favorites = favorites or []
    if not favorites:
        return "暂无收藏。可以在问答对比或数据集浏览中输入条目 id 后加入收藏。"
    lines = []
    for idx, item in enumerate(favorites, start=1):
        lines.append(f"### {idx}. {item.get('问题', '')}")
        lines.append(f"**来源：** {item.get('来源', '')}  \n**题型：** {item.get('题型', '')}")
        lines.append(f"\n{item.get('答案', '')}\n")
    return "\n".join(lines)


def comparison_choices() -> list[str]:
    return [f"{row['index']} | {row['question']}" for row in comparison_rows]


def comparison_detail_html(row: dict | None = None) -> str:
    if not row:
        return '<div class="empty-state">请选择一个测试集问题，查看标准答案与两个模型回答。</div>'
    items = [
        ("问题", row.get("question", "")),
        ("标准答案", row.get("reference", "")),
        ("Qwen-LoRA 回答", row.get("qwen", "")),
        ("DeepSeek-LoRA 回答", row.get("deepseek", "")),
    ]
    blocks = []
    for title, content in items:
        blocks.append(
            f"""
            <section class="comparison-section">
              <h3>{html.escape(title)}</h3>
              <p>{html.escape(str(content or ""))}</p>
            </section>
            """
        )
    return f'<div class="comparison-card">{"".join(blocks)}</div>'


def show_comparison(choice: str):
    if not choice:
        return comparison_detail_html(), ""
    index = int(choice.split("|", 1)[0].strip())
    row = next(item for item in comparison_rows if item["index"] == index)
    return comparison_detail_html(row), str(index)


def add_favorite_from_comparison(index_text: str, favorites: list[dict] | None):
    if not index_text:
        return favorites or [], status_message("请先选择一个测试问题。"), favorites_table(favorites), favorites_markdown(favorites)
    index = int(index_text)
    row = next((item for item in comparison_rows if item["index"] == index), None)
    if not row:
        return favorites or [], status_message("没有找到该测试样例。"), favorites_table(favorites), favorites_markdown(favorites)
    favorites = favorites or []
    item_id = f"eval_{index}"
    if any(item.get("id") == item_id for item in favorites):
        return favorites, status_message("这条已经在收藏集中。"), favorites_table(favorites), favorites_markdown(favorites)
    item = {
        "id": item_id,
        "问题": row["question"],
        "答案": f"参考答案：{row['reference']}\n\nQwen-LoRA：{row['qwen']}\n\nDeepSeek-LoRA：{row['deepseek']}",
        "题型": "模型对比",
        "来源": "测试集评估",
    }
    favorites.append(item)
    return favorites, status_message(f"已加入收藏：{row['question']}"), favorites_table(favorites), favorites_markdown(favorites)


chapters = ["全部"] + sorted({str(row.get("source", {}).get("chapter", "")) for row in qa_rows if isinstance(row.get("source"), dict)})
qtypes = ["全部"] + sorted({str(row.get("question_type", "")) for row in qa_rows})


CSS = """
:root {
  --medical-primary: #2563eb;
  --medical-blue: #1e40af;
  --ink: #102027;
  --muted: #5b6b73;
  --background-fill-primary: #ffffff;
  --background-fill-secondary: #f8fbff;
  --body-text-color: #0f172a;
  --body-text-color-subdued: #334155;
  --border-color-primary: #dbeafe;
  --border-color-accent: #bfdbfe;
  --input-background-fill: #ffffff;
  --input-border-color: #cbd5e1;
  --slider-color: #2563eb;
}
body, .gradio-container {
  background: #f5f9ff;
  color: var(--ink);
}
.gradio-container {
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f8fbff !important;
  --body-background-fill: #f5f9ff !important;
  --body-text-color: #0f172a !important;
  --body-text-color-subdued: #334155 !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #dbeafe !important;
  --block-info-text-color: #334155 !important;
  --block-label-background-fill: #eff6ff !important;
  --block-label-text-color: #0f172a !important;
  --border-color-primary: #dbeafe !important;
  --border-color-accent: #bfdbfe !important;
  --border-color-secondary: #e2e8f0 !important;
  --color-accent: #2563eb !important;
  --color-accent-soft: #eff6ff !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #cbd5e1 !important;
  --input-border-color-focus: #2563eb !important;
  --input-placeholder-color: #64748b !important;
  --input-shadow: 0 0 0 1px #dbeafe !important;
  --input-shadow-focus: 0 0 0 3px rgba(37, 99, 235, 0.18) !important;
  --neutral-50: #f8fbff !important;
  --neutral-200: #dbeafe !important;
  --slider-color: #2563eb !important;
  --table-border-color: #dbeafe !important;
}
.app-header {
  padding: 22px 26px;
  border-left: 6px solid var(--medical-primary);
  background: linear-gradient(90deg, #eff6ff 0%, #f8fbff 100%);
  border-radius: 8px;
  margin-bottom: 14px;
}
.app-header h1 {
  margin: 0 0 8px;
  font-size: 30px;
  color: #1e40af;
}
.app-header p {
  margin: 0;
  color: var(--muted);
  font-size: 15px;
}
.metric-card {
  background: #ffffff;
  border: 1px solid #dbeafe;
  border-radius: 8px;
  padding: 14px 16px;
}
.section-note {
  color: #475569;
  font-size: 14px;
}
button.primary {
  background: var(--medical-primary) !important;
  border: 1px solid var(--medical-primary) !important;
  color: #ffffff !important;
}
button.primary * {
  color: #ffffff !important;
  opacity: 1 !important;
}
.tab-nav {
  background: #eef6ff !important;
  border-bottom: 1px solid #bfdbfe !important;
  gap: 2px;
}
.tab-nav button,
.tabs .tab-nav button {
  background: #ffffff !important;
  border: 1px solid #bfdbfe !important;
  color: #0f172a !important;
  font-weight: 600 !important;
  opacity: 1 !important;
}
.tab-nav button:hover,
.tabs .tab-nav button:hover {
  background: #dbeafe !important;
  color: #1e40af !important;
}
.tab-nav button.selected,
.tabs .tab-nav button.selected,
.tab-nav button[aria-selected="true"],
.tabs .tab-nav button[aria-selected="true"] {
  background: #1e40af !important;
  border-color: #1e40af !important;
  color: #ffffff !important;
  box-shadow: inset 0 -3px 0 rgba(255, 255, 255, 0.42) !important;
}
.tab-nav button.selected *,
.tabs .tab-nav button.selected *,
.tab-nav button[aria-selected="true"] *,
.tabs .tab-nav button[aria-selected="true"] * {
  color: #ffffff !important;
}
.gradio-container label,
.gradio-container .label,
.gradio-container .block-info,
.gradio-container .prose,
.gradio-container .markdown,
.gradio-container textarea,
.gradio-container input,
.gradio-container select {
  color: #0f172a !important;
  opacity: 1 !important;
}
.gradio-container textarea,
.gradio-container input,
.light-control textarea,
.light-control input {
  background: #ffffff !important;
  border-color: #cbd5e1 !important;
}
.gradio-container button.secondary,
.gradio-container button:not(.primary) {
  background: #ffffff !important;
  color: #1e293b !important;
  border: 1px solid #cbd5e1 !important;
}
.form-panel,
.form-panel > div,
.form-panel .block,
.form-panel .wrap,
.form-panel .contain,
.form-panel .panel,
.form-panel .form,
.form-panel .input-container,
.light-control,
.light-control > div,
.light-control .wrap,
.light-control .block,
.light-control .contain,
.light-control .panel,
.light-control .input-container {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #dbeafe !important;
  box-shadow: none !important;
}
.form-panel *,
.light-control * {
  color: #0f172a !important;
  opacity: 1 !important;
}
.form-panel label,
.light-control label {
  color: #0f172a !important;
  opacity: 1 !important;
}
.filter-select,
.filter-select > div,
.filter-select .wrap,
.filter-select [class*="wrap"],
.filter-select .wrap-inner,
.filter-select [class*="wrap-inner"],
.filter-select .secondary-wrap,
.filter-select [class*="secondary-wrap"],
.filter-select .input-container {
  background: #ffffff !important;
  border-color: #bfdbfe !important;
  box-shadow: none !important;
}
.filter-select .wrap,
.filter-select [class*="wrap"] {
  border: 1px solid #bfdbfe !important;
  border-radius: 8px !important;
  margin-top: 8px !important;
  min-height: 58px !important;
}
.filter-select .wrap:focus-within,
.filter-select [class*="wrap"]:focus-within {
  border-color: #2563eb !important;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
}
.filter-select .wrap-inner,
.filter-select [class*="wrap-inner"],
.filter-select .secondary-wrap,
.filter-select [class*="secondary-wrap"] {
  min-height: 58px !important;
}
.filter-select input,
.filter-select input[readonly] {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  color: #0f172a !important;
  cursor: pointer !important;
  font-size: 15px !important;
  height: 44px !important;
  min-height: 44px !important;
  opacity: 1 !important;
  padding: 10px 12px !important;
}
.filter-select .icon-wrap,
.filter-select [class*="icon-wrap"] {
  color: #2563eb !important;
  opacity: 1 !important;
}
.filter-textbox,
.filter-textbox > div,
.filter-textbox .wrap,
.filter-textbox .input-container {
  background: #ffffff !important;
  border-color: #bfdbfe !important;
  box-shadow: none !important;
}
.filter-textbox .wrap,
.filter-textbox .input-container {
  border: 1px solid #bfdbfe !important;
  border-radius: 8px !important;
  min-height: 58px !important;
}
.filter-textbox .wrap:focus-within,
.filter-textbox .input-container:focus-within {
  border-color: #2563eb !important;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
}
.filter-textbox textarea,
.filter-textbox input {
  background: #ffffff !important;
  border: 0 !important;
  box-shadow: none !important;
  color: #0f172a !important;
  font-size: 15px !important;
  min-height: 42px !important;
  opacity: 1 !important;
  padding: 10px 12px !important;
}
#realtime-question-input,
#realtime-question-input > div,
#realtime-question-input .wrap,
#realtime-question-input .input-container,
.realtime-question-box,
.realtime-question-box > div,
.realtime-question-box .wrap,
.realtime-question-box .input-container {
  background: #ffffff !important;
  border-color: #bfdbfe !important;
  box-shadow: none !important;
}
#realtime-question-input .wrap,
#realtime-question-input .input-container,
.realtime-question-box .wrap,
.realtime-question-box .input-container {
  border: 1px solid #bfdbfe !important;
  border-radius: 8px !important;
  min-height: 58px !important;
}
#realtime-question-input .wrap:focus-within,
#realtime-question-input .input-container:focus-within,
.realtime-question-box .wrap:focus-within,
.realtime-question-box .input-container:focus-within {
  border-color: #2563eb !important;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
}
#realtime-question-input,
#realtime-question-input *,
.realtime-question-box,
.realtime-question-box * {
  color: #0f172a !important;
}
.gradio-container #realtime-question-input textarea,
.gradio-container #realtime-question-input input,
.gradio-container #realtime-question-input .scroll-hide,
.gradio-container #realtime-question-input [contenteditable="true"],
.gradio-container #realtime-question-input textarea:focus,
.gradio-container #realtime-question-input input:focus,
.gradio-container #realtime-question-input .scroll-hide:focus,
.gradio-container #realtime-question-input [contenteditable="true"]:focus,
#realtime-question-input textarea,
#realtime-question-input input,
#realtime-question-input .scroll-hide,
#realtime-question-input [contenteditable="true"],
#realtime-question-input textarea:focus,
#realtime-question-input input:focus,
#realtime-question-input .scroll-hide:focus,
#realtime-question-input [contenteditable="true"]:focus,
.realtime-question-box textarea,
.realtime-question-box input,
.realtime-question-box .scroll-hide,
.realtime-question-box [contenteditable="true"],
.realtime-question-box textarea:focus,
.realtime-question-box input:focus,
.realtime-question-box .scroll-hide:focus,
.realtime-question-box [contenteditable="true"]:focus {
  background: #ffffff !important;
  color: #0f172a !important;
  -webkit-text-fill-color: #0f172a !important;
  caret-color: #0f172a !important;
  text-shadow: 0 0 0 #0f172a !important;
  opacity: 1 !important;
}
.gradio-container #realtime-question-input textarea::placeholder,
.gradio-container #realtime-question-input input::placeholder,
#realtime-question-input textarea::placeholder,
#realtime-question-input input::placeholder,
.realtime-question-box textarea::placeholder,
.realtime-question-box input::placeholder {
  color: #64748b !important;
  -webkit-text-fill-color: #64748b !important;
}
.gradio-container #realtime-question-input textarea:disabled,
.gradio-container #realtime-question-input input:disabled,
#realtime-question-input textarea:disabled,
#realtime-question-input input:disabled,
.realtime-question-box textarea:disabled,
.realtime-question-box input:disabled {
  color: #475569 !important;
  -webkit-text-fill-color: #475569 !important;
  opacity: 1 !important;
}
.gradio-container ul.options,
.gradio-container .options,
body ul.options,
body .options,
.options.svelte-y6qw75 {
  background: #ffffff !important;
  border: 1px solid #bfdbfe !important;
  border-radius: 8px !important;
  box-shadow: 0 16px 38px rgba(15, 23, 42, 0.14) !important;
  color: #0f172a !important;
  opacity: 1 !important;
}
.gradio-container .options .item,
.gradio-container .options li,
.gradio-container .options [role="option"],
body .options .item,
body .options li,
body .options [role="option"],
.options .item,
.options [role="option"],
.item.svelte-y6qw75 {
  background: #ffffff !important;
  color: #0f172a !important;
  opacity: 1 !important;
}
.gradio-container .options .item:hover,
.gradio-container .options .active,
.gradio-container .options [aria-selected="true"],
body .options .item:hover,
body .options .active,
body .options [aria-selected="true"],
.options .item:hover,
.options .active,
.item.svelte-y6qw75:hover,
.active.svelte-y6qw75 {
  background: #eff6ff !important;
  color: #1e40af !important;
}
.options .inner-item,
.inner-item.svelte-y6qw75,
.options svg,
.options path {
  color: #0f172a !important;
  opacity: 1 !important;
}
.dark .options,
.dark .options .item,
.dark .options li,
.dark .options [role="option"] {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #bfdbfe !important;
}
.light-control input[type="range"],
.gradio-container input[type="range"] {
  -webkit-appearance: none !important;
  appearance: none !important;
  accent-color: #2563eb !important;
  background: #dbeafe !important;
  border: 0 !important;
  border-radius: 999px !important;
  box-shadow: inset 0 0 0 1px #bfdbfe !important;
  cursor: pointer !important;
  height: 6px !important;
  min-height: 6px !important;
  pointer-events: auto !important;
}
.light-control input[type="range"]::-webkit-slider-thumb,
.gradio-container input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none !important;
  appearance: none !important;
  background: #2563eb !important;
  border: 3px solid #ffffff !important;
  border-radius: 999px !important;
  box-shadow: 0 1px 5px rgba(37, 99, 235, 0.35) !important;
  cursor: pointer !important;
  height: 20px !important;
  width: 20px !important;
}
.light-control input[type="range"]::-moz-range-thumb,
.gradio-container input[type="range"]::-moz-range-thumb {
  background: #2563eb !important;
  border: 3px solid #ffffff !important;
  border-radius: 999px !important;
  box-shadow: 0 1px 5px rgba(37, 99, 235, 0.35) !important;
  cursor: pointer !important;
  height: 20px !important;
  width: 20px !important;
}
.light-control input[type="range"]::-webkit-slider-runnable-track,
.gradio-container input[type="range"]::-webkit-slider-runnable-track {
  background: transparent !important;
  border: 0 !important;
  height: 12px !important;
}
.light-control .head {
  align-items: center !important;
  gap: 12px !important;
  min-height: 34px !important;
}
.light-control .head label {
  color: #0f172a !important;
  font-weight: 600 !important;
}
.light-control input[type="number"],
.gradio-container input[type="number"] {
  background: #ffffff !important;
  border: 1px solid #bfdbfe !important;
  border-radius: 6px !important;
  box-shadow: none !important;
  color: #0f172a !important;
  min-height: 30px !important;
  opacity: 1 !important;
  pointer-events: auto !important;
}
.light-control input[type="number"]:focus,
.gradio-container input[type="number"]:focus {
  border-color: #2563eb !important;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
}
.status-message {
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 8px;
  color: #1e3a8a;
  padding: 12px 14px;
  font-weight: 600;
}
.comparison-card {
  background: #ffffff;
  border: 1px solid #dbeafe;
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.comparison-card * {
  color: #0f172a !important;
  opacity: 1 !important;
}
.comparison-shell,
.comparison-shell > div,
.comparison-shell .block,
.comparison-shell .wrap,
.comparison-shell .contain,
.comparison-shell .panel,
.comparison-shell .html-container {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #dbeafe !important;
  box-shadow: none !important;
}
.comparison-section {
  border-bottom: 1px solid #e2e8f0;
  padding: 16px 18px;
}
.comparison-section:last-child {
  border-bottom: none;
}
.comparison-section h3 {
  color: #1e40af;
  font-size: 17px;
  margin: 0 0 10px;
}
.comparison-section p {
  color: #0f172a;
  font-size: 15px;
  line-height: 1.7;
  margin: 0;
  white-space: pre-wrap;
}
.data-table-wrap {
  background: #ffffff;
  border: 1px solid #dbeafe;
  border-radius: 8px;
  overflow: auto;
  max-height: min(68vh, 620px);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  scrollbar-color: #93c5fd #eff6ff;
}
.table-shell,
.table-shell > div,
.table-shell .block,
.table-shell .wrap,
.table-shell .contain,
.table-shell .panel,
.table-shell .html-container {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #dbeafe !important;
  box-shadow: none !important;
}
.table-shell {
  border: 1px solid #dbeafe !important;
  border-radius: 8px !important;
  overflow: hidden;
}
.table-shell .data-table-wrap {
  border: 0 !important;
  border-radius: 0 !important;
  box-shadow: none !important;
}
.table-note {
  color: #475569;
  font-size: 14px;
  padding: 12px 16px 0;
}
.data-table {
  width: 100%;
  min-width: 980px;
  border-collapse: collapse;
  background: #ffffff;
  color: #0f172a;
  font-size: 15px;
  line-height: 1.55;
  border: 0 !important;
}
.data-table th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: #eff6ff;
  color: #0f172a;
  border-bottom: 1px solid #bfdbfe;
  border-right: 1px solid #dbeafe;
  padding: 12px 14px;
  text-align: left;
  font-weight: 700;
  white-space: nowrap;
}
.data-table td {
  background: #ffffff;
  color: #0f172a;
  border-bottom: 1px solid #e2e8f0;
  border-right: 1px solid #dbeafe;
  padding: 12px 14px;
  vertical-align: top;
  word-break: break-word;
}
.data-table th:last-child,
.data-table td:last-child {
  border-right: 0;
}
.data-table tr:last-child td {
  border-bottom: 0;
}
.data-table tr:nth-child(even) td {
  background: #f8fbff;
}
.data-table tr:hover td {
  background: #eaf2ff;
}
.empty-state {
  background: #ffffff;
  border: 1px dashed #cbd5e1;
  border-radius: 8px;
  color: #475569;
  padding: 18px;
}
.light-control {
  background: #f8fbff !important;
  border: 1px solid #dbeafe !important;
  border-radius: 8px !important;
}
.readable-panel {
  background: #ffffff;
  border: 1px solid #dbeafe;
  border-radius: 8px;
  color: #102027 !important;
  padding: 16px 18px;
}
.readable-panel,
.readable-panel p,
.readable-panel li,
.readable-panel td,
.readable-panel th,
.readable-panel span,
.readable-panel div {
  color: #102027 !important;
  opacity: 1 !important;
}
.readable-panel h1,
.readable-panel h2,
.readable-panel h3,
.readable-panel h4 {
  color: #1e40af !important;
  font-weight: 700;
}
.readable-panel a {
  color: #2563eb !important;
}
.readable-panel table {
  background: #ffffff !important;
  color: #102027 !important;
}
.readable-panel th {
  background: #eff6ff !important;
}
.readable-panel code,
.readable-panel pre {
  background: #eef6ff !important;
  color: #0f172a !important;
}
.readable-panel *,
.readable-panel .markdown,
.readable-panel .prose,
.readable-panel strong,
.readable-panel em {
  color: #0f172a !important;
  opacity: 1 !important;
}
.realtime-chat-shell,
.realtime-chat-shell > div,
.realtime-chat-shell .wrap,
.realtime-chat-shell .panel,
.realtime-chat-shell .bubble-wrap,
.realtime-chat-shell .message-wrap,
.realtime-chat-shell .message,
.realtime-reference-shell,
.realtime-reference-shell > div,
.realtime-reference-shell .block,
.realtime-reference-shell .wrap,
.realtime-reference-shell .contain,
.realtime-reference-shell .panel,
.realtime-reference-shell .html-container {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #dbeafe !important;
  box-shadow: none !important;
}
.realtime-chat-shell,
.realtime-reference-shell {
  border: 1px solid #dbeafe !important;
  border-radius: 8px !important;
  overflow: hidden !important;
}
.realtime-chat-shell .message,
.realtime-chat-shell .message *,
.realtime-chat-shell .message-wrap,
.realtime-chat-shell .message-wrap * {
  color: #0f172a !important;
  opacity: 1 !important;
}
.reference-card {
  background: #ffffff;
  color: #0f172a;
  padding: 16px 18px;
}
.reference-card h3 {
  color: #1e40af;
  font-size: 17px;
  margin: 0 0 12px;
}
.reference-card p,
.reference-card ol,
.reference-card li {
  color: #0f172a;
  font-size: 14px;
  line-height: 1.7;
}
.reference-card ol {
  margin: 0;
  padding-left: 22px;
}
.reference-card li + li {
  margin-top: 10px;
}
"""


with gr.Blocks(css=CSS, title="病理学问答模型展示系统") as demo:
    favorites_state = gr.State([])
    gr.HTML(
        """
        <div class="app-header">
          <h1>病理学教材问答模型展示系统</h1>
          <p>基于《病理学》第10版教材构建问答数据集，使用 LoRA 微调 Qwen 与 DeepSeek 模型，并展示数据、训练与评估结果。</p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("实时病理问答"):
            gr.Markdown("输入病理学问题后，系统会先检索教材参考依据，再实时生成中文回答。")
            realtime_payload_state = gr.State(empty_realtime_payload())
            realtime_status = gr.HTML(value=status_message("请输入问题并点击“开始问答”。"))
            with gr.Row():
                realtime_chatbot = gr.Chatbot(
                    type="tuples",
                    label="问答记录",
                    height=460,
                    elem_classes="realtime-chat-shell",
                    show_copy_button=True,
                    bubble_full_width=False,
                )
                realtime_reference = gr.HTML(
                    value=empty_realtime_reference(),
                    elem_classes="realtime-reference-shell",
                )
            with gr.Group(elem_classes="form-panel"):
                realtime_question = gr.Textbox(
                    elem_id="realtime-question-input",
                    label="问题输入",
                    placeholder="例如：肉芽肿性炎的主要病理特点是什么？",
                    lines=3,
                    interactive=True,
                    elem_classes=["realtime-question-box"],
                )
                with gr.Row():
                    realtime_submit_btn = gr.Button("开始问答", variant="primary")
                    realtime_clear_btn = gr.Button("清空")

        with gr.Tab("问答对比"):
            gr.Markdown("选择测试集问题，查看标准答案、Qwen-LoRA 回答和 DeepSeek-LoRA 回答。")
            with gr.Group(elem_classes="form-panel"):
                choice = gr.Dropdown(choices=comparison_choices(), label="测试集问题", interactive=True, elem_classes="light-control")
            with gr.Row():
                add_eval_btn = gr.Button("加入收藏复习集", variant="primary")
                eval_status = gr.HTML(value=status_message("选择问题后可加入收藏复习集。"))
            hidden_index = gr.Textbox(visible=False)
            comparison_detail = gr.HTML(value=comparison_detail_html(), elem_classes="comparison-shell")
            choice.change(show_comparison, inputs=choice, outputs=[comparison_detail, hidden_index])

        with gr.Tab("数据集浏览"):
            gr.Markdown("浏览最终高质量问答数据集，可按章节、题型和关键词筛选。")
            with gr.Group(elem_classes="form-panel"):
                with gr.Row():
                    chapter_filter = gr.Dropdown(
                        choices=chapters,
                        value="全部",
                        label="章节",
                        interactive=True,
                        filterable=True,
                        allow_custom_value=True,
                        elem_classes=["light-control", "filter-select"],
                    )
                    qtype_filter = gr.Dropdown(
                        choices=qtypes,
                        value="全部",
                        label="题型",
                        interactive=True,
                        filterable=True,
                        allow_custom_value=True,
                        elem_classes=["light-control", "filter-select"],
                    )
                    keyword_filter = gr.Textbox(label="关键词", lines=2, elem_classes=["light-control", "filter-textbox"])
                filter_btn = gr.Button("筛选", variant="primary")
            dataset_table = gr.HTML(value=filter_dataset_html("全部", "全部", ""), elem_classes="table-shell")
            with gr.Row():
                fav_id = gr.Textbox(label="输入要收藏的条目 id", elem_classes="light-control")
                add_id_btn = gr.Button("加入收藏", variant="primary")
                add_id_status = gr.HTML(value=status_message("输入条目 id 后可加入收藏。"))
            filter_btn.click(filter_dataset_html, inputs=[chapter_filter, qtype_filter, keyword_filter], outputs=dataset_table)

        with gr.Tab("收藏复习集"):
            gr.Markdown("把不熟悉的问题加入收藏，集中复习。收藏保存在当前会话中。")
            favorite_table = gr.HTML(value=favorites_table([]), elem_classes="table-shell")
            favorite_md = gr.Markdown(value=favorites_markdown([]), elem_classes="readable-panel")
            with gr.Row():
                remove_id = gr.Textbox(label="输入要移除的收藏 id", elem_classes="light-control")
                remove_btn = gr.Button("移除")
                clear_btn = gr.Button("清空收藏")
            favorite_status = gr.HTML(value=status_message("收藏操作状态会显示在这里。"))

        with gr.Tab("训练配置"):
            gr.Markdown("展示两个模型的 LoRA 微调配置。")
            with gr.Row():
                gr.HTML(value=dataframe_to_html_table(config_table(qwen_config), note="Qwen2.5-1.5B-LoRA 配置"), elem_classes="table-shell")
                gr.HTML(value=dataframe_to_html_table(config_table(deepseek_config), note="DeepSeek-R1-Distill-Qwen-1.5B-LoRA 配置"), elem_classes="table-shell")
            gr.HTML(value=dataframe_to_html_table(dataset_stats(), note="数据集质量统计"), elem_classes="table-shell")

        with gr.Tab("模型评估"):
            gr.Markdown("自动评估结果。Qwen-LoRA 在参考答案贴合度和回答长度稳定性上表现更好。", elem_classes="readable-panel")
            gr.HTML(value=dataframe_to_html_table(metric_table(), note="模型对比指标"), elem_classes="table-shell")
            gr.Markdown(eval_report_md, elem_classes="readable-panel")

        with gr.Tab("项目说明"):
            gr.Markdown(
                """
                ## 项目流程
                1. 解析《病理学》第10版 PDF，按章节和知识点清洗文本。
                2. 构建病理学问答数据集，并使用 DeepSeek 对问题和答案进行精修。
                3. 使用 LoRA 分别微调 Qwen2.5-1.5B-Instruct 与 DeepSeek-R1-Distill-Qwen-1.5B。
                4. 在测试集上生成模型回答并计算自动评估指标。
                5. 使用本页面展示数据集、训练配置、评估结果和模型回答对比。

                ## 当前版本说明
                当前版本新增“实时病理问答”页签，可基于教材参考依据进行流式问答；
                其余页面继续展示已保存的数据集、训练配置与评估结果。
                """,
                elem_classes="readable-panel",
            )

    realtime_submit_event = realtime_submit_btn.click(
        prepare_realtime_turn,
        inputs=[realtime_question, realtime_chatbot],
        outputs=[realtime_chatbot, realtime_status, realtime_reference, realtime_payload_state],
        queue=False,
    )
    realtime_submit_event.then(
        stream_rag_message,
        inputs=[realtime_payload_state, realtime_chatbot, realtime_status, realtime_reference],
        outputs=[realtime_chatbot, realtime_status, realtime_reference],
    )
    realtime_question_submit_event = realtime_question.submit(
        prepare_realtime_turn,
        inputs=[realtime_question, realtime_chatbot],
        outputs=[realtime_chatbot, realtime_status, realtime_reference, realtime_payload_state],
        queue=False,
    )
    realtime_question_submit_event.then(
        stream_rag_message,
        inputs=[realtime_payload_state, realtime_chatbot, realtime_status, realtime_reference],
        outputs=[realtime_chatbot, realtime_status, realtime_reference],
    )
    realtime_clear_btn.click(
        clear_realtime_chat,
        inputs=[],
        outputs=[realtime_chatbot, realtime_question, realtime_status, realtime_reference, realtime_payload_state],
    )
    add_eval_btn.click(
        add_favorite_from_comparison,
        inputs=[hidden_index, favorites_state],
        outputs=[favorites_state, eval_status, favorite_table, favorite_md],
    )
    add_id_btn.click(
        add_favorite_from_id,
        inputs=[fav_id, favorites_state],
        outputs=[favorites_state, add_id_status, favorite_table, favorite_md],
    )
    remove_btn.click(
        remove_favorite,
        inputs=[remove_id, favorites_state],
        outputs=[favorites_state, favorite_status, favorite_table, favorite_md],
    )
    clear_btn.click(
        clear_favorites,
        inputs=[],
        outputs=[favorites_state, favorite_status, favorite_table, favorite_md],
    )


if __name__ == "__main__":
    demo.launch(
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
        root_path=GRADIO_ROOT_PATH,
        share=GRADIO_SHARE,
    )
