#!/usr/bin/env python3
"""Daily updater (v6) for Xiaohongshu Dual-Account Operations Workbench.

Upgrades included:
1. Double-layer automatic 3-day topic deduplication:
   - Collects trends and draft titles from the past 3 days in data.json.
   - Pre-filters RSS candidates using character bigram Jaccard, SequenceMatcher,
     and shared core Chinese phrase overlap so near-duplicates are dropped early.
   - Injects explicit past-3-day `exclude_titles` into the Gemini prompt.
   - Post-filters Gemini's returned trends against past-3-day entries and
     intra-day duplicates before saving to data.json.
2. Expanded & diversified public RSS sources (with per-source cap = 2):
   - Existing outlets: 36氪, 少数派, 人民网社会, 中新网生活.
   - Additional outlets: 爱范儿, 知乎每日精选, 虎嗅, 界面新闻.
   - Google News China RSS searches (when:2d, zh-CN) targeting:
     (a) 小红书 OR 抖音 热门 养生 OR 跨年
     (b) 职场女性 养生 茶饮 肩颈
     (c) 手账 OR 文具 OR 日程本 新品
3. All v5 safeguards preserved:
   - Mandatory non-empty P1-P4 `pages` on every draft (with fallback builder).
   - Strict <= 20-character validation/trimming on all 3 candidate titles.
   - 7-element body copy structure.
   - Resilient Gemini fallback chain:
     ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"].
   - Optional AI feedback loop from repo-root top_notes_summary.json.
   - Clean UTF-8, zero BOM, zero emoji/non-BMP characters.
"""

from __future__ import annotations

import datetime as dt
import difflib
import html
import json
import os
import re
import sys
import time
import urllib.parse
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

DEDUP_LOOKBACK_DAYS = 3
DEDUP_SIM_THRESHOLD = 0.45
DEDUP_BIGRAM_THRESHOLD = 0.30
MAX_ITEMS_PER_SOURCE = 2
MAX_PUBLIC_TOPICS = 24
FEED_TIMEOUT_SEC = 10


def _gnews_rss(query: str) -> str:
    encoded = urllib.parse.quote(f"{query} when:2d")
    return (
        f"https://news.google.com/rss/search?q={encoded}"
        "&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
    )


# Diverse, public, non-login RSS feeds (gracefully skipped on timeout/error).
PUBLIC_FEEDS: list[tuple[str, str]] = [
    ("中新网生活", "https://www.chinanews.com.cn/rss/life.xml"),
    ("少数派", "https://sspai.com/feed"),
    ("36氪", "https://36kr.com/feed"),
    ("人民网社会", "http://www.people.com.cn/rss/society.xml"),
    ("爱范儿", "https://www.ifanr.com/feed"),
    ("虎嗅", "https://www.huxiu.com/rss/0.xml"),
    ("知乎每日精选", "https://www.zhihu.com/rss"),
    ("界面新闻", "https://a.jiemian.com/index.php?m=article&a=rss"),
    ("GoogleNews·热门养生跨年", _gnews_rss("小红书 OR 抖音 热门 养生 OR 跨年")),
    ("GoogleNews·职场茶饮肩颈", _gnews_rss("职场女性 养生 茶饮 肩颈")),
    ("GoogleNews·手账文具新品", _gnews_rss("手账 OR 文具 OR 日程本 新品")),
]

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# Common filler/stop fragments excluded from core Chinese keyword overlap checks.
STOP_WORDS = {
    "引发", "关注", "话题", "热议", "问题", "凸显", "持续", "升温", "进入",
    "高峰", "分享", "指南", "攻略", "推荐", "盘点", "清单", "解析", "观察",
    "动态", "资讯", "健康", "生活", "日常", "怎么", "如何", "什么", "为什么",
    "一个", "三个", "方法", "技巧", "习惯", "反思", "趋势", "走红", "最新",
    "今日", "今天", "冬天", "冬季", "年底", "职场", "打工人", "年轻", "人群",
}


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


def normalize_for_similarity(text: str) -> str:
    """Lowercase and strip punctuation/spaces for robust Chinese similarity checks."""
    cleaned = str(text or "").lower()
    cleaned = re.sub(r"[\s\W_]+", "", cleaned, flags=re.UNICODE)
    return cleaned


def char_bigrams(norm_text: str) -> set[str]:
    if len(norm_text) < 2:
        return {norm_text} if norm_text else set()
    return {norm_text[i : i + 2] for i in range(len(norm_text) - 1)}


def extract_core_phrases(text: str) -> set[str]:
    """Extract meaningful 2-to-4 char Chinese segments excluding generic stop words."""
    chunks = re.findall(r"[\u4e00-\u9fff]{2,}", str(text or ""))
    phrases: set[str] = set()
    for chunk in chunks:
        if 2 <= len(chunk) <= 4 and chunk not in STOP_WORDS:
            phrases.add(chunk)
        for size in (4, 3, 2):
            if len(chunk) < size:
                continue
            for i in range(len(chunk) - size + 1):
                seg = chunk[i : i + size]
                if seg in STOP_WORDS:
                    continue
                if size == 2 and any(sw in seg for sw in ("与", "和", "及", "的", "了", "在", "被", "对")):
                    continue
                if size == 4 or (size == 3 and seg not in STOP_WORDS):
                    phrases.add(seg)
    return phrases


def compute_similarity(text_a: str, text_b: str) -> tuple[float, float, set[str]]:
    """Return (sequence_ratio, bigram_jaccard, shared_core_phrases)."""
    na = normalize_for_similarity(text_a)
    nb = normalize_for_similarity(text_b)
    if not na or not nb:
        return 0.0, 0.0, set()
    seq_ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    ba = char_bigrams(na)
    bb = char_bigrams(nb)
    union = ba | bb
    jaccard = (len(ba & bb) / len(union)) if union else 0.0
    shared = extract_core_phrases(text_a) & extract_core_phrases(text_b)
    return seq_ratio, jaccard, shared


def is_duplicate_topic(
    candidate_title: str,
    recent_titles: list[str],
    candidate_summary: str = "",
    seq_threshold: float = DEDUP_SIM_THRESHOLD,
    bigram_threshold: float = DEDUP_BIGRAM_THRESHOLD,
) -> tuple[bool, str]:
    """Check if a candidate topic duplicates any entry from the past 3 days."""
    cand_norm = normalize_for_similarity(candidate_title)
    if not cand_norm:
        return False, ""
    cand_combined = f"{candidate_title} {candidate_summary}".strip()

    for prev in recent_titles:
        prev_norm = normalize_for_similarity(prev)
        if not prev_norm:
            continue
        if cand_norm == prev_norm:
            return True, f"exact match with '{prev}'"
        if len(cand_norm) >= 6 and (cand_norm in prev_norm or prev_norm in cand_norm):
            return True, f"substring overlap with '{prev}'"

        seq_ratio, jaccard, shared_phrases = compute_similarity(candidate_title, prev)
        if seq_ratio >= seq_threshold:
            return True, f"seq_ratio={seq_ratio:.2f} vs '{prev}'"
        if jaccard >= bigram_threshold:
            return True, f"bigram_jaccard={jaccard:.2f} vs '{prev}'"

        # Strong core 4-char phrase match (e.g. 浑身酸痛, 日照不足) or >=2 distinct core phrases
        strong_4 = {p for p in shared_phrases if len(p) >= 4}
        if len(strong_4) >= 1 and (seq_ratio >= 0.30 or jaccard >= 0.16 or len(shared_phrases) >= 2):
            return True, f"core_phrases={sorted(strong_4)[:3]} vs '{prev}'"
        if len(shared_phrases) >= 2 and jaccard >= 0.20:
            return True, f"shared_phrases={sorted(shared_phrases)[:3]} vs '{prev}'"

        if candidate_summary:
            s_seq, s_jac, _ = compute_similarity(cand_combined, prev)
            if s_seq >= seq_threshold + 0.05 or s_jac >= bigram_threshold + 0.05:
                return True, f"summary_overlap({s_seq:.2f}/{s_jac:.2f}) vs '{prev}'"

    return False, ""


def _parse_iso_date(date_str: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(date_str or "")[:10])
    except ValueError:
        return None


def collect_recent_titles(
    existing: dict[str, Any],
    ref_date_str: str,
    days: int = DEDUP_LOOKBACK_DAYS,
) -> list[str]:
    """Collect trend titles and draft titles from the past `days` days in data.json."""
    ref_date = _parse_iso_date(ref_date_str) or now_cst().date()
    cutoff = ref_date - dt.timedelta(days=days)
    recent: list[str] = []
    seen: set[str] = set()

    for trend in existing.get("trends") or []:
        if not isinstance(trend, dict):
            continue
        t_date = _parse_iso_date(trend.get("date", ""))
        if t_date and t_date < cutoff:
            continue
        title = str(trend.get("title") or "").strip()
        if title and title not in seen:
            seen.add(title)
            recent.append(title)

    # Also include recent draft primary titles so drafts aren't recycled back as trends.
    for draft in existing.get("drafts") or []:
        if not isinstance(draft, dict):
            continue
        d_date = _parse_iso_date(draft.get("date", ""))
        if d_date and d_date < cutoff:
            continue
        titles = draft.get("titles") or []
        if titles:
            first = str(titles[0] or "").strip()
            if first and first not in seen:
                seen.add(first)
                recent.append(first)

    return recent


def filter_duplicate_topics(
    candidates: list[dict[str, str]],
    recent_titles: list[str],
    max_items: int = MAX_PUBLIC_TOPICS,
) -> list[dict[str, str]]:
    """Drop candidate RSS topics matching past-3-day entries or earlier candidates."""
    kept: list[dict[str, str]] = []
    active_seen = list(recent_titles)
    for item in candidates:
        title = str(item.get("title") or "").strip()
        summary = str(item.get("summary") or "").strip()
        if not title:
            continue
        dup, reason = is_duplicate_topic(title, active_seen, candidate_summary=summary)
        if dup:
            print(f"[dedup-rss] Dropped '{title}' ({reason})")
            continue
        kept.append(item)
        active_seen.append(title)
        if len(kept) >= max_items:
            break
    return kept


def prune_expired_trends(
    trends: list[dict[str, Any]],
    ref_date_str: str,
    max_age_days: int = DEDUP_LOOKBACK_DAYS,
) -> list[dict[str, Any]]:
    """Drop hotspots whose CST calendar date is >= max_age_days old."""
    ref_date = _parse_iso_date(ref_date_str) or now_cst().date()
    kept: list[dict[str, Any]] = []
    removed = 0
    for item in trends:
        if not isinstance(item, dict):
            continue
        item_date = _parse_iso_date(item.get("date", ""))
        if item_date is None:
            kept.append(item)
            continue
        if (ref_date - item_date).days >= max_age_days:
            removed += 1
            print(f"[prune-trend] Removed expired ({item_date.isoformat()}): {item.get('title', '')}")
            continue
        kept.append(item)
    if removed:
        print(f"[info] Pruned {removed} expired hotspot(s) (>= {max_age_days} days old).")
    return kept


def filter_duplicate_trends(
    trends: list[dict[str, Any]],
    recent_titles: list[str],
) -> list[dict[str, Any]]:
    """Post-filter Gemini-generated trends against past-3-day titles and intra-day dups."""
    kept: list[dict[str, Any]] = []
    active_seen = list(recent_titles)
    for item in trends:
        title = str(item.get("title") or "").strip()
        summary = str(item.get("summary") or "").strip()
        dup, reason = is_duplicate_topic(title, active_seen, candidate_summary=summary)
        if dup:
            print(f"[dedup-trend] Dropped '{title}' ({reason})")
            continue
        kept.append(item)
        active_seen.append(title)
    return kept


def fetch_public_topics(
    max_items: int = MAX_PUBLIC_TOPICS,
    max_per_source: int = MAX_ITEMS_PER_SOURCE,
    feeds: list[tuple[str, str]] | None = None,
    recent_titles: list[str] | None = None,
) -> list[dict[str, str]]:
    """Fetch diverse headlines from public RSS feeds with strict per-source cap."""
    topics: list[dict[str, str]] = []
    source_counts: dict[str, int] = {}
    seen_titles: set[str] = set()
    headers = {"User-Agent": USER_AGENT}
    feed_list = feeds if feeds is not None else PUBLIC_FEEDS

    for source_name, url in feed_list:
        if source_counts.get(source_name, 0) >= max_per_source:
            continue
        try:
            resp = requests.get(url, headers=headers, timeout=FEED_TIMEOUT_SEC)
            resp.raise_for_status()
            raw = resp.content
            if not raw or not raw.strip():
                print(f"[warn] Feed empty ({source_name}), skipping.", file=sys.stderr)
                continue
            root = ET.fromstring(raw)

            items = root.findall(".//item")
            if not items:
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")

            for item in items:
                if source_counts.get(source_name, 0) >= max_per_source:
                    break
                title_el = item.find("title")
                if title_el is None:
                    title_el = item.find("{http://www.w3.org/2005/Atom}title")
                desc_el = item.find("description")
                if desc_el is None:
                    desc_el = item.find("{http://www.w3.org/2005/Atom}summary")

                title = strip_html(title_el.text if title_el is not None else "")
                # Clean trailing " - SourceName" from Google News titles
                if source_name.startswith("GoogleNews") and " - " in title:
                    title = title.rsplit(" - ", 1)[0].strip()
                summary = strip_html(desc_el.text if desc_el is not None else "")[:120]
                if not title or title in seen_titles:
                    continue
                if recent_titles:
                    dup, reason = is_duplicate_topic(title, recent_titles, candidate_summary=summary)
                    if dup:
                        print(f"[dedup-rss] Skipped ({source_name}) '{title}' ({reason})")
                        continue
                seen_titles.add(title)
                topics.append(
                    {
                        "source": source_name,
                        "title": title[:80],
                        "summary": summary,
                    }
                )
                source_counts[source_name] = source_counts.get(source_name, 0) + 1
        except Exception as exc:
            print(f"[warn] Feed skipped ({source_name}): {exc}", file=sys.stderr)

    return filter_duplicate_topics(topics, recent_titles or [], max_items=max_items)


def enforce_title_limit(title: str, max_len: int = 20) -> str:
    """Strictly enforce Xiaohongshu title <= 20 characters (all chars counted)."""
    cleaned = re.sub(r"\s+", " ", str(title or "")).strip()
    if len(cleaned) <= max_len:
        return cleaned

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
    exclude_titles: list[str] | None = None,
) -> str:
    if topics:
        topic_lines = "\n".join(
            f"- [{t['source']}] {t['title']}：{t['summary']}" for t in topics
        )
    else:
        topic_lines = (
            "- 当前公开新闻源暂不可达，请结合当前日期（"
            f"{date_str}）的季节节气、天气体感、职场节奏、文具手账消费节点进行全新原创选题创作。"
        )

    feedback_block = format_feedback_block(top_notes_summary)

    exclude_block = ""
    if exclude_titles:
        limited = [str(t).strip() for t in exclude_titles if str(t).strip()][:30]
        if limited:
            exclude_lines = "\n".join(f"- {t}" for t in limited)
            exclude_block = (
                "\n\n近 3 天已使用过的热点与选题（严禁重复、改写、换壳或撞题，必须切入全新维度）：\n"
                + exclude_lines
            )

    return f"""你是一位资深小红书双账号自媒体运营总监。今天是北京时间 {date_str}。

请参考下方公开资讯线索（切勿编造虚假新闻事件），为两个小红书账号生成今日运营包：
1. **李拜天**（打工人养生 / 职场女性，图文笔记为主：养生小动作、养生茶、工位调理；目标日更冲 1000 粉，后期橱窗与商单变现）。
2. **李沐晴**（手账内页搭配文具、纸张、相关用具好物分享；目标隔日更新冲 1000 粉，后期橱窗与商单变现）。

公开资讯线索（已按来源限流去重）：
{topic_lines}{exclude_block}{feedback_block}

硬性规则（必须严格遵守）：
1. **严禁与近 3 天已用选题重复或改写撞题**（如已写过老人/浑身酸痛/日照不足/相同茶方，今天必须彻底换角度、换场景、换单品）。
2. **所有输出严禁使用任何 emoji 表情符号**（保持纯中文、标点、数字和常规字母）。
3. **每篇初稿的 3 条备选爆款标题 `titles` 必须严格 <= 20 个字符**（包含标点符号、数字、英文字母、空格在内）。生成前请逐字计数，宁可 12-18 字，绝不要超过 20 字！
4. 每篇初稿正文 `body` 必须包含完整 7 项结构标签：【开头钩子】、【核心痛点】、【干货价值】、【反差转折】、【金句】、【互动转化】、【变现承接】，语言自然克制、像真实博主分享，不做医疗功效承诺。
5. **每篇初稿必须包含非空 `pages` 数组（逐页图文排版文案，恰好 4 页：`P1 封面`、`P2`、`P3`、`P4`）**，每页写清画面主体、大字标题、排版结构与要点文案，绝不允许留空或省略 `pages`。
6. 只返回合法 JSON，不要包含 Markdown 代码块围栏，严格符合以下结构：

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
- `trends`: 4 到 5 条（覆盖两个账号，彼此话题完全不同，且不与近 3 天重复）。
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
            "temperature": 0.75,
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


def normalize_generated(
    generated: dict[str, Any],
    date_str: str,
    recent_titles: list[str] | None = None,
) -> dict[str, Any]:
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

    if recent_titles is not None:
        trends = filter_duplicate_trends(trends, recent_titles)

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

    recent_titles = collect_recent_titles(existing, date_str, days=DEDUP_LOOKBACK_DAYS)
    print(f"[info] Loaded {len(recent_titles)} recent title(s) from past {DEDUP_LOOKBACK_DAYS} days for dedup.")

    print(f"[info] Fetching diversified public topics for {date_str} (max {MAX_ITEMS_PER_SOURCE}/source)...")
    topics = fetch_public_topics(
        max_items=MAX_PUBLIC_TOPICS,
        max_per_source=MAX_ITEMS_PER_SOURCE,
        recent_titles=recent_titles,
    )
    print(f"[info] Collected {len(topics)} unique public topic(s) after dedup.")

    top_notes_summary = load_top_notes_summary(TOP_NOTES_PATH)

    model_chain = get_model_chain()
    print(f"[info] Gemini fallback model chain: {model_chain}")
    prompt = build_prompt(
        date_str,
        topics,
        top_notes_summary=top_notes_summary,
        exclude_titles=recent_titles,
    )
    raw_generated = call_gemini(prompt, api_key, models=model_chain)
    normalized = normalize_generated(raw_generated, date_str, recent_titles=recent_titles)

    merged_trends = prune_expired_trends(
        merge_by_id(existing.get("trends") or [], normalized["trends"], prepend=True),
        date_str,
        max_age_days=DEDUP_LOOKBACK_DAYS,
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
        f"+{len(normalized['trends'])} fresh trends, "
        f"+{len(normalized['breakdowns'])} breakdowns, "
        f"+{len(normalized['drafts'])} drafts (total {len(output['drafts'])} drafts)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
