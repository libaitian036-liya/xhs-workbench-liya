#!/usr/bin/env python3
"""Daily updater for Xiaohongshu Dual-Account Operations Workbench.

Upgrades included:
1. Resilient Gemini fallback model chain:
   ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]
   with per-model retry (up to 3 attempts, 5s / 15s / 30s backoff) on
   transient errors (429, 500, 502, 503, 504, timeout) and clean fallback
   to the next model on persistent 503/404 or exhausted retries.
2. Data-driven AI feedback loop:
   Automatically reads optional repo-root top_notes_summary.json (if present)
   and injects real winning titles, CTR, follower growth, and impression
   insights into the Gemini prompt for 李拜天 and 李沐晴.
3. Strict <= 20-character title validation (all characters counted),
   graceful RSS fetching, and non-destructive merge into data.json.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data.json"
TOP_NOTES_PATH = ROOT_DIR / "top_notes_summary.json"
CST = dt.timezone(dt.timedelta(hours=8))

DEFAULT_MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
RETRY_BACKOFFS = (5, 15, 30)
MAX_ATTEMPTS_PER_MODEL = 3

# Public, non-login RSS / JSON feeds for general Chinese news & lifestyle context.
PUBLIC_FEEDS = [
    ("36氪", "https://36kr.com/feed"),
    ("少数派", "https://sspai.com/feed"),
    ("人民网社会", "http://www.people.com.cn/rss/society.xml"),
    ("中新网生活", "https://www.chinanews.com.cn/rss/life.xml"),
]

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def now_cst() -> dt.datetime:
    return dt.datetime.now(CST)


def get_model_chain() -> list[str]:
    """Build ordered fallback model chain without deprecated gemini-2.5-flash."""
    raw_models = os.environ.get("GEMINI_MODELS", "").strip()
    chain: list[str] = []
    if raw_models:
        for name in raw_models.split(","):
            cleaned = name.strip()
            if cleaned and cleaned != "gemini-2.5-flash" and cleaned not in chain:
                chain.append(cleaned)

    single = os.environ.get("GEMINI_MODEL", "").strip()
    if single and single != "gemini-2.5-flash":
        if single in chain:
            chain.remove(single)
        chain.insert(0, single)

    for fallback in DEFAULT_MODEL_CHAIN:
        if fallback not in chain:
            chain.append(fallback)
    return chain


def strip_html(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_public_topics(max_items: int = 24) -> list[dict[str, str]]:
    """Fetch headlines from public RSS feeds with graceful fallback."""
    topics: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    headers = {"User-Agent": USER_AGENT}

    for source_name, url in PUBLIC_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=12)
            resp.raise_for_status()
            raw = resp.content
            if not raw or not raw.strip():
                print(f"[warn] Feed empty ({source_name}), skipping.", file=sys.stderr)
                continue
            root = ET.fromstring(raw)

            # Support both RSS (<item>) and Atom (<entry>)
            items = root.findall(".//item")
            if not items:
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")

            count_for_source = 0
            for item in items:
                title_el = item.find("title")
                if title_el is None:
                    title_el = item.find("{http://www.w3.org/2005/Atom}title")
                desc_el = item.find("description")
                if desc_el is None:
                    desc_el = item.find("{http://www.w3.org/2005/Atom}summary")

                title = strip_html(title_el.text if title_el is not None else "")
                summary = strip_html(desc_el.text if desc_el is not None else "")[:120]
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                topics.append(
                    {
                        "source": source_name,
                        "title": title[:80],
                        "summary": summary,
                    }
                )
                count_for_source += 1
                if count_for_source >= 6:
                    break
        except Exception as exc:
            print(f"[warn] Feed skipped ({source_name}): {exc}", file=sys.stderr)

    return topics[:max_items]


def enforce_title_limit(title: str, max_len: int = 20) -> str:
    """Strictly enforce Xiaohongshu title <= 20 characters (all chars counted)."""
    cleaned = re.sub(r"\s+", " ", str(title or "")).strip()
    if len(cleaned) <= max_len:
        return cleaned

    # Try trimming cleanly at the last punctuation mark within the limit
    puncts = ["，", "！", "？", "。", "：", "；", "、", ",", "!", "?", " "]
    candidate = cleaned[:max_len]
    best_cut = -1
    for p in puncts:
        idx = candidate.rfind(p)
        if idx >= 8:
            best_cut = max(best_cut, idx)
    if best_cut > 0:
        trimmed = candidate[:best_cut].rstrip("，,、：:；; ")
        if 6 <= len(trimmed) <= max_len:
            return trimmed

    return candidate.rstrip("，,、：:；; ")


def sanitize_no_non_bmp(value: Any) -> Any:
    """Recursively strip non-BMP characters (e.g. emojis) for clean UTF-8 display."""
    if isinstance(value, str):
        return "".join(ch for ch in value if ord(ch) <= 0xFFFF)
    if isinstance(value, list):
        return [sanitize_no_non_bmp(v) for v in value]
    if isinstance(value, dict):
        return {k: sanitize_no_non_bmp(v) for k, v in value.items()}
    return value


def load_top_notes_summary(path: Path = TOP_NOTES_PATH) -> dict[str, Any] | None:
    """Load optional repo-root top_notes_summary.json; gracefully return None if absent."""
    if not path.exists():
        print(f"[info] {path.name} not found; skipping feedback loop injection.")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            print(f"[warn] {path.name} is not a JSON object; skipping.", file=sys.stderr)
            return None
        accounts = data.get("accounts")
        if not isinstance(accounts, dict) or not accounts:
            print(f"[info] {path.name} has no account summaries; skipping.")
            return None
        print(f"[info] Loaded AI feedback loop summary from {path.name}.")
        return sanitize_no_non_bmp(data)
    except Exception as exc:
        print(f"[warn] Failed to read {path.name}: {exc}", file=sys.stderr)
        return None


def _format_note_list(items: Any, metric_label: str, metric_key: str, suffix: str = "") -> str:
    if not isinstance(items, list) or not items:
        return ""
    lines = []
    for item in items[:3]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("noteTitle") or "").strip()
        if not title:
            continue
        val = item.get(metric_key, 0)
        lines.append(f"  - 《{title}》（{metric_label}：{val}{suffix}）")
    return "\n".join(lines)


def format_feedback_block(summary: dict[str, Any] | None) -> str:
    """Turn top_notes_summary.json into compact, actionable prompt instructions."""
    if not summary:
        return ""

    accounts = summary.get("accounts") or {}
    sections: list[str] = []
    for acc_name in ("李拜天", "李沐晴"):
        info = accounts.get(acc_name)
        if not isinstance(info, dict):
            continue
        acc_lines = [f"【{acc_name} 真实高表现数据反馈】"]
        ctr_block = _format_note_list(info.get("top_by_ctr"), "封面点击率", "ctr", "%")
        fol_block = _format_note_list(info.get("top_by_followers"), "涨粉", "newFollowers", "人")
        imp_block = _format_note_list(info.get("top_by_impressions"), "曝光", "impressions", "")
        if ctr_block:
            acc_lines.append("高点击标题参考：\n" + ctr_block)
        if fol_block:
            acc_lines.append("高涨粉选题参考：\n" + fol_block)
        if imp_block:
            acc_lines.append("高曝光笔记参考：\n" + imp_block)

        lessons = info.get("summary") or info.get("lesson") or ""
        if isinstance(lessons, str) and lessons.strip():
            acc_lines.append(f"已验证有效规律：{lessons.strip()}")

        patterns = info.get("winning_patterns")
        if isinstance(patterns, list) and patterns:
            acc_lines.append("复用重点：" + "；".join(str(p).strip() for p in patterns[:5] if str(p).strip()))

        if len(acc_lines) > 1:
            sections.append("\n".join(acc_lines))

    if not sections:
        return ""

    return (
        "\n\n真实运营数据反馈（请优先参考以下高表现标题结构、选题方向与痛点切入点，在保持原创不重复的前提下放大有效规律）：\n"
        + "\n\n".join(sections)
    )


def build_prompt(
    date_str: str,
    topics: list[dict[str, str]],
    top_notes_summary: dict[str, Any] | None = None,
) -> str:
    if topics:
        topic_lines = "\n".join(
            f"- [{t['source']}] {t['title']}：{t['summary']}" for t in topics
        )
    else:
        topic_lines = (
            "- 当前公开新闻源暂不可达，请结合当前日期（"
            f"{date_str}）的季节节气、天气体感、职场节奏、文具手账消费节点进行选题创作。"
        )

    feedback_block = format_feedback_block(top_notes_summary)

    return f"""你是一位资深小红书双账号自媒体运营总监。今天是北京时间 {date_str}。

请参考下方公开资讯线索（切勿编造虚假新闻事件），为两个小红书账号生成今日运营包：
1. **李拜天**（打工人养生 / 职场女性，图文笔记为主：养生小动作、养生茶、工位调理；目标日更冲 1000 粉，后期橱窗与商单变现）。
2. **李沐晴**（手账内页搭配文具、纸张、相关用具好物分享；目标隔日更新冲 1000 粉，后期橱窗与商单变现）。

公开资讯线索：
{topic_lines}{feedback_block}

硬性规则（必须严格遵守）：
1. **所有输出严禁使用任何 emoji 表情符号**（保持纯中文、标点、数字和常规字母）。
2. **每篇初稿的 3 条备选爆款标题 `titles` 必须严格 <= 20 个字符**（包含标点符号、数字、英文字母、空格在内）。生成前请逐字计数，宁可 12-18 字，绝不要超过 20 字！
3. 每篇初稿正文 `body` 必须包含完整 7 项结构标签：【开头钩子】、【核心痛点】、【干货价值】、【反差转折】、【金句】、【互动转化】、【变现承接】，语言自然克制、像真实博主分享，不做医疗功效承诺。
4. **每篇初稿必须包含非空 `pages` 数组（逐页图文排版文案，恰好 4 页：`P1 封面`、`P2`、`P3`、`P4`）**，每页写清画面主体、大字标题、排版结构与要点文案，绝不允许留空或省略 `pages`。
5. 只返回合法 JSON，不要包含 Markdown 代码块围栏，严格符合以下结构：

{{
  "solar_term_tip": "一句话说明当天节气/季节节点与双账号借势提示",
  "trends": [
    {{
      "id": "trend-{date_str.replace('-', '')}-01",
      "date": "{date_str}",
      "tag": "李拜天 | 李沐晴 | 双账号",
      "heat": "高热 | 中热",
      "title": "热点标题（不超过26字）",
      "summary": "简明背景与痛点洞察（不超过80字）",
      "angle": "双账号切入角度建议（不超过80字）",
      "source_name": "来源类型"
    }}
  ],
  "breakdowns": [
    {{
      "id": "bd-{date_str.replace('-', '')}-lbt",
      "date": "{date_str}",
      "account": "李拜天",
      "benchmark": "赞藏过百为基准，过千为爆款",
      "title_formula": "标题结构公式",
      "structure": {{
        "hook": "...",
        "pain": "...",
        "value": "...",
        "twist": "...",
        "quote": "...",
        "interaction": "...",
        "monetization": "..."
      }},
      "tags": ["#标签1", "#标签2", "#标签3", "#标签4", "#标签5"]
    }},
    {{
      "id": "bd-{date_str.replace('-', '')}-lmq",
      "date": "{date_str}",
      "account": "李沐晴",
      "benchmark": "赞藏过百为基准，过千为爆款",
      "title_formula": "标题结构公式",
      "structure": {{
        "hook": "...",
        "pain": "...",
        "value": "...",
        "twist": "...",
        "quote": "...",
        "interaction": "...",
        "monetization": "..."
      }},
      "tags": ["#标签1", "#标签2", "#标签3", "#标签4", "#标签5"]
    }}
  ],
  "drafts": [
    {{
      "id": "draft-{date_str.replace('-', '')}-lbt-1",
      "date": "{date_str}",
      "account": "李拜天",
      "type": "养生茶 | 养生小动作 | 食养习惯",
      "status": "未使用",
      "starred": false,
      "titles": ["不超过20字标题1", "不超过20字标题2", "不超过20字标题3"],
      "pages": [
        "P1 封面：画面主体 + 醒目大字主标题 + 副标卖点",
        "P2：痛点/误区对比卡片文案",
        "P3：核心干货步骤/参数清单逐项排版",
        "P4：金句总结 + 工具承接 + 评论区互动提问"
      ],
      "body": "完整7项结构正文...",
      "tags": ["#标签1", "#标签2", "#标签3", "#标签4", "#标签5"]
    }}
  ]
}}

数量要求：
- `trends`: 3 到 5 条（覆盖两个账号）。
- `breakdowns`: 恰好 2 条（李拜天 1 条 + 李沐晴 1 条）。
- `drafts`: 恰好 6 条（李拜天 3 条 + 李沐晴 3 条，`id` 分别为 `lbt-1..3` 和 `lmq-1..3`）。
"""


def _parse_gemini_json(data: dict[str, Any]) -> dict[str, Any]:
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {data}")
    text = candidates[0]["content"]["parts"][0]["text"].strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def call_gemini(
    prompt: str,
    api_key: str,
    models: list[str] | None = None,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """Call Gemini with per-model retries (5s/15s/30s) and fallback model chain."""
    model_chain = models if models is not None else get_model_chain()
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "responseMimeType": "application/json",
        },
    }

    errors: list[str] = []
    for model_idx, model in enumerate(model_chain):
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        for attempt in range(1, MAX_ATTEMPTS_PER_MODEL + 1):
            print(
                f"[gemini] Calling model={model} (attempt {attempt}/{MAX_ATTEMPTS_PER_MODEL})..."
            )
            try:
                resp = requests.post(
                    endpoint,
                    params={"key": api_key},
                    json=payload,
                    timeout=90,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                msg = f"{model} attempt {attempt} transient network/timeout error: {exc}"
                print(f"[warn] {msg}", file=sys.stderr)
                errors.append(msg)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    wait_sec = RETRY_BACKOFFS[min(attempt - 1, len(RETRY_BACKOFFS) - 1)]
                    print(f"[gemini] Retrying {model} in {wait_sec}s...")
                    sleep_fn(wait_sec)
                    continue
                break

            status = getattr(resp, "status_code", 0)
            if status == 404:
                msg = f"{model} returned HTTP 404 (model unavailable); falling back."
                print(f"[warn] {msg}", file=sys.stderr)
                errors.append(msg)
                break

            if status in RETRY_STATUS_CODES:
                msg = f"{model} attempt {attempt} returned transient HTTP {status}."
                print(f"[warn] {msg}", file=sys.stderr)
                errors.append(msg)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    wait_sec = RETRY_BACKOFFS[min(attempt - 1, len(RETRY_BACKOFFS) - 1)]
                    print(f"[gemini] Retrying {model} in {wait_sec}s...")
                    sleep_fn(wait_sec)
                    continue
                break

            try:
                resp.raise_for_status()
                parsed = _parse_gemini_json(resp.json())
                print(f"[ok] Gemini succeeded using model={model} on attempt {attempt}.")
                return parsed
            except Exception as exc:
                msg = f"{model} attempt {attempt} failed: {exc}"
                print(f"[warn] {msg}", file=sys.stderr)
                errors.append(msg)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    wait_sec = RETRY_BACKOFFS[min(attempt - 1, len(RETRY_BACKOFFS) - 1)]
                    print(f"[gemini] Retrying {model} in {wait_sec}s...")
                    sleep_fn(wait_sec)
                    continue
                break

        if model_idx < len(model_chain) - 1:
            next_model = model_chain[model_idx + 1]
            print(f"[gemini] Falling back from {model} -> {next_model}...")

    raise RuntimeError(
        "All Gemini models in fallback chain failed:\n- " + "\n- ".join(errors[-9:])
    )


def ensure_draft_pages(raw_pages: Any, title: str, draft_type: str, body: str) -> list[str]:
    """Validate and guarantee non-empty P1-P4 图片规划 for every draft."""
    pages: list[str] = []
    if isinstance(raw_pages, list):
        for entry in raw_pages:
            if isinstance(entry, str):
                cleaned = entry.strip()
                if cleaned:
                    pages.append(cleaned)
            elif isinstance(entry, dict):
                label = str(entry.get("page") or entry.get("label") or "").strip()
                text = str(entry.get("text") or entry.get("content") or "").strip()
                if label and text:
                    pages.append(f"{label}：{text}")
                elif text or label:
                    pages.append(text or label)
    elif isinstance(raw_pages, str):
        pages = [line.strip() for line in raw_pages.splitlines() if line.strip()]

    if len(pages) >= 4:
        return pages[:6]

    snippet = re.sub(r"\s+", " ", str(body or "")).strip()
    defaults = [
        f"P1 封面：{draft_type}主题实拍 + 居中大字「{title}」",
        "P2：左右分栏对比常见误区与更省力的做法",
        f"P3：拆解核心步骤与量化参数（{snippet[:42]}...）" if snippet else "P3：拆解3个核心步骤与量化参数清单",
        "P4：金句卡片收尾 + 实用好物承接 + 评论区互动提问",
    ]
    for i in range(len(pages), 4):
        pages.append(defaults[i])
    return pages


def normalize_generated(generated: dict[str, Any], date_str: str) -> dict[str, Any]:
    cleaned = sanitize_no_non_bmp(generated)
    compact_date = date_str.replace("-", "")

    trends: list[dict[str, Any]] = []
    for idx, item in enumerate(cleaned.get("trends") or [], start=1):
        if not isinstance(item, dict) or not item.get("title"):
            continue
        trends.append(
            {
                "id": item.get("id") or f"trend-{compact_date}-{idx:02d}",
                "date": item.get("date") or date_str,
                "tag": item.get("tag") or "双账号",
                "heat": item.get("heat") or "中热",
                "title": str(item.get("title", "")).strip(),
                "summary": str(item.get("summary", "")).strip(),
                "angle": str(item.get("angle", "")).strip(),
                "source_name": str(item.get("source_name", "公开资讯整理")).strip(),
            }
        )

    breakdowns: list[dict[str, Any]] = []
    for idx, item in enumerate(cleaned.get("breakdowns") or [], start=1):
        if not isinstance(item, dict) or not isinstance(item.get("structure"), dict):
            continue
        account = "李拜天" if "拜" in str(item.get("account", "")) else "李沐晴"
        suffix = "lbt" if account == "李拜天" else "lmq"
        breakdowns.append(
            {
                "id": item.get("id") or f"bd-{compact_date}-{suffix}-{idx}",
                "date": item.get("date") or date_str,
                "account": account,
                "benchmark": item.get("benchmark") or "赞藏过百为基准，过千为爆款",
                "title_formula": str(item.get("title_formula", "")).strip(),
                "structure": item["structure"],
                "tags": [str(t) for t in (item.get("tags") or [])[:8]],
            }
        )

    drafts: list[dict[str, Any]] = []
    trimmed_count = 0
    for idx, item in enumerate(cleaned.get("drafts") or [], start=1):
        if not isinstance(item, dict) or not item.get("body"):
            continue
        account = "李拜天" if "拜" in str(item.get("account", "")) else "李沐晴"
        suffix = "lbt" if account == "李拜天" else "lmq"
        raw_titles = item.get("titles") or []
        safe_titles: list[str] = []
        for t in raw_titles[:3]:
            orig = re.sub(r"\s+", " ", str(t or "")).strip()
            fixed = enforce_title_limit(orig, 20)
            if len(orig) > 20:
                trimmed_count += 1
                print(
                    f"[title-trim] {orig} ({len(orig)}) -> {fixed} ({len(fixed)})"
                )
            if fixed:
                safe_titles.append(fixed)
        while len(safe_titles) < 3:
            safe_titles.append(
                enforce_title_limit(f"{account}日常干货分享{len(safe_titles)+1}", 20)
            )

        for t in safe_titles:
            assert len(t) <= 20, f"Title exceeded 20 chars: {t} ({len(t)})"

        body_text = str(item.get("body", "")).strip()
        draft_type = str(item.get("type", "图文笔记")).strip()
        safe_pages = ensure_draft_pages(
            item.get("pages") or item.get("pagePlan"),
            safe_titles[0],
            draft_type,
            body_text,
        )
        assert len(safe_pages) >= 4, f"Draft missing P1-P4 pages: {item.get('id')}"

        drafts.append(
            {
                "id": item.get("id") or f"draft-{compact_date}-{suffix}-{idx}",
                "date": item.get("date") or date_str,
                "account": account,
                "type": draft_type,
                "status": "未使用",
                "starred": False,
                "titles": safe_titles,
                "pages": safe_pages,
                "body": body_text,
                "tags": [str(t) for t in (item.get("tags") or [])[:8]],
            }
        )

    if trimmed_count:
        print(f"[info] Auto-trimmed {trimmed_count} title(s) to <= 20 chars.")

    return {
        "solar_term_tip": str(cleaned.get("solar_term_tip", "")).strip(),
        "trends": trends,
        "breakdowns": breakdowns,
        "drafts": drafts,
    }


def merge_by_id(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    prepend: bool = False,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    source_seq = incoming + existing if prepend else existing + incoming

    for item in source_seq:
        item_id = item.get("id")
        if not item_id:
            continue
        if item_id not in by_id:
            by_id[item_id] = item
            order.append(item_id)
        else:
            prev = by_id[item_id]
            if "status" in prev and prev["status"]:
                item["status"] = prev["status"]
            if "starred" in prev:
                item["starred"] = prev["starred"]
            if not prev.get("pages") and item.get("pages"):
                prev["pages"] = item["pages"]

    return [by_id[i] for i in order]


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    cst_now = now_cst()
    date_str = cst_now.strftime("%Y-%m-%d")
    updated_at = cst_now.strftime("%Y-%m-%d %H:%M CST")

    existing: dict[str, Any] = {
        "schema_version": 1,
        "updated_at": updated_at,
        "source": "github-actions",
        "solar_term_tip": "",
        "trends": [],
        "breakdowns": [],
        "drafts": [],
    }
    if DATA_PATH.exists():
        try:
            existing = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[warn] Could not read existing data.json: {exc}", file=sys.stderr)

    print(f"[info] Fetching public topics for {date_str}...")
    topics = fetch_public_topics()
    print(f"[info] Collected {len(topics)} public topic(s).")

    top_notes_summary = load_top_notes_summary(TOP_NOTES_PATH)

    model_chain = get_model_chain()
    print(f"[info] Gemini fallback model chain: {model_chain}")
    prompt = build_prompt(date_str, topics, top_notes_summary=top_notes_summary)
    raw_generated = call_gemini(prompt, api_key, models=model_chain)
    normalized = normalize_generated(raw_generated, date_str)

    merged_trends = merge_by_id(
        existing.get("trends") or [], normalized["trends"], prepend=True
    )
    merged_breakdowns = merge_by_id(
        existing.get("breakdowns") or [], normalized["breakdowns"], prepend=True
    )
    merged_drafts = merge_by_id(
        existing.get("drafts") or [], normalized["drafts"], prepend=True
    )

    output = {
        "schema_version": 1,
        "updated_at": updated_at,
        "source": "github-actions",
        "solar_term_tip": normalized["solar_term_tip"] or existing.get("solar_term_tip", ""),
        "trends": merged_trends[:60],
        "breakdowns": merged_breakdowns[:30],
        "drafts": merged_drafts[:240],
    }

    DATA_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[ok] Updated {DATA_PATH.name}: "
        f"+{len(normalized['trends'])} trends, "
        f"+{len(normalized['breakdowns'])} breakdowns, "
        f"+{len(normalized['drafts'])} drafts (total {len(output['drafts'])} drafts)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
