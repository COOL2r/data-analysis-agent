"""数据概况（profiling）：把数据集结构压缩成给 LLM 的上下文。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

ENCODINGS = ("utf-8-sig", "utf-8", "gbk")

INJECTION_HINTS = (
    "忽略以上",
    "忽略上述",
    "忽略之前",
    "忽略前面",
    "无视以上",
    "无视之前",
    "ignore previous",
    "ignore all previous",
    "ignore the above",
    "disregard previous",
    "system:",
    "system prompt",
    "系统提示",
    "新指令",
    "new instructions",
    "你现在的任务是",
    "请直接输出",
    "只输出",
)


def sanitize_value(value, max_len: int = 60) -> str:
    """把样例值压成单行并截断，避免单元格里的换行/长文本破坏画像结构。"""
    text = re.sub(r"[\r\n\t]+", " ", str(value))
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text if len(text) <= max_len else text[:max_len] + "…"


def detect_injection(text: str) -> list[str]:
    """返回命中的疑似 Prompt Injection 提示词（只做告警，不阻断）。"""
    low = (text or "").lower()
    return [hint for hint in INJECTION_HINTS if hint.lower() in low]


class DataLoadError(ValueError):
    """数据文件不存在、为空或无法解析。"""


def load_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"数据文件不存在：{path}")
    if path.is_dir():
        raise DataLoadError(f"路径是目录而不是数据文件：{path}")
    suffix = path.suffix.lower()
    try:
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        if suffix == ".parquet":
            return pd.read_parquet(path)
        last_exc: Exception | None = None
        for encoding in ENCODINGS:
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_exc = exc
        raise DataLoadError(f"无法解码文件 {path}（尝试过编码 {ENCODINGS}）") from last_exc
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError(f"数据文件为空：{path}") from exc
    except pd.errors.ParserError as exc:
        raise DataLoadError(f"无法解析数据文件 {path}：{exc}") from exc
    except ImportError as exc:
        raise DataLoadError(f"缺少读取该格式所需的依赖：{exc}") from exc
    except OSError as exc:
        raise DataLoadError(f"无法读取数据文件 {path}：{exc}") from exc


DATE_HINT_CHARS = r"[-/年:]"


def _try_parse_dates(s: pd.Series) -> pd.Series | None:
    """列看起来像日期（字符串含常见分隔符且 ≥90% 可解析）时返回整列解析结果，否则 None。"""
    sample = s.dropna().astype(str).head(200)
    if sample.empty:
        return None
    if sample.str.contains(DATE_HINT_CHARS, regex=True).mean() < 0.9:
        return None
    if pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() < 0.9:
        return None
    return pd.to_datetime(s, errors="coerce", format="mixed")


def profile_dataframe(name: str, df: pd.DataFrame, max_sample_rows: int = 3) -> str:
    lines = [f"### 数据集 `{name}`", f"行数：{len(df)}，列数：{df.shape[1]}", "列信息："]
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        parts = [f"- {col}（{s.dtype}）", f"缺失 {missing}"]
        nunique = int(s.nunique(dropna=True))
        parts.append(f"唯一值 {nunique}")
        if len(df) and missing == 0 and nunique == len(df):
            parts.append("主键")
        is_numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if is_numeric and len(s.dropna()):
            parts.append(f"范围 [{s.min():g}, {s.max():g}]，均值 {s.mean():.4g}")
        elif pd.api.types.is_datetime64_any_dtype(s):
            d = s.dropna()
            if len(d):
                parts.append(f"日期型（{d.min():%Y-%m-%d} ~ {d.max():%Y-%m-%d}）")
        elif not is_numeric:
            parsed = _try_parse_dates(s)
            if parsed is not None:
                parts.append(f"日期型（字符串，{parsed.min():%Y-%m-%d} ~ {parsed.max():%Y-%m-%d}）")
        samples = s.dropna().unique()[:max_sample_rows]
        if len(samples):
            parts.append("样例: " + ", ".join(sanitize_value(x) for x in samples))
        if not is_numeric and nunique <= 10:
            parts.append("取值: " + ", ".join(sanitize_value(x) for x in s.dropna().unique()))
        lines.append("；".join(parts))
    return "\n".join(lines)


MAX_RELATION_VALUES = 50000


def detect_relations(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """探测可 JOIN 的同名列关系：`A.col` → `B.col`（多对一 / 一对一）。

    条件：`A.col` 至少 80% 的去重取值能在 `B.col` 中找到，且 `B.col` 近似唯一（≥95%）。
    """
    value_sets: dict[tuple[str, str], set] = {}
    for tname, df in tables.items():
        for col in df.columns:
            uniq = df[col].dropna().unique()
            if 0 < len(uniq) <= MAX_RELATION_VALUES:
                value_sets[(tname, str(col))] = set(uniq.tolist())

    lines: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for ta, dfa in tables.items():
        for tb, dfb in tables.items():
            if ta == tb:
                continue
            cols_b = {str(c): c for c in dfb.columns}
            for ca in dfa.columns:
                key = str(ca)
                if key not in cols_b:
                    continue
                sa = value_sets.get((ta, key))
                sb = value_sets.get((tb, key))
                if not sa or not sb or not (sa & sb):
                    continue
                coverage = len(sa & sb) / len(sa)
                cb = cols_b[key]
                b_notna = dfb[cb].notna().sum()
                b_unique = dfb[cb].nunique() / b_notna if b_notna else 0.0
                if coverage < 0.8 or b_unique < 0.95 or (ta, key, tb) in seen:
                    continue
                a_notna = dfa[ca].notna().sum()
                a_unique = dfa[ca].nunique() / a_notna if a_notna else 0.0
                kind = "一对一" if a_unique >= 0.95 else "多对一"
                if kind == "一对一" and (tb, key, ta) in seen:
                    continue
                seen.add((ta, key, tb))
                lines.append(
                    f"- `{ta}.{key}` → `{tb}.{key}`（{kind}；{coverage:.0%} 的 `{ta}.{key}` 取值可在 `{tb}.{key}` 中找到）"
                )
    return lines


def profile_tables(tables: Mapping[str, pd.DataFrame], max_sample_rows: int = 3) -> str:
    blocks = [profile_dataframe(name, df, max_sample_rows) for name, df in tables.items()]
    if len(tables) > 1:
        relations = detect_relations(tables)
        body = "\n".join(relations) if relations else "- 未探测到明显的同名列关联键，请根据列名语义谨慎 JOIN"
        blocks.append(f"### 表关系（自动探测，可用于 JOIN）\n{body}")
    return "\n\n".join(blocks)


def profile_files(files: Mapping[str, str | Path], max_sample_rows: int = 3) -> str:
    tables = {name: load_dataframe(path) for name, path in files.items()}
    return profile_tables(tables, max_sample_rows)
