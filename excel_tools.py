"""Excel tools for the agent (v5 Step 3).
Step 3.1: excel_overview — which sheets and columns does a workbook have?
Step 3.2: excel_rows     — filter, sort and return rows (latest / previous / "show me…").
Step 3.3: excel_stats    — sum / mean / median / min / max / count, per day / week / month / column.
Both tools take a date range: last_days, or date_from / date_to. Nothing here is specific
to one file: columns and date columns are found from the sheet itself.
Run: python excel_tools.py   (quick test without the LLM)
"""
import datetime as dt
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from tools import known_files

DOCS_DIR = Path(__file__).parent / "docs"
MAX_LISTED_VALUES = 8       # text columns with this many different values or fewer: list them all
MAX_ROWS = 20               # most rows one tool call may return (keeps Qwen's 4096 context safe)
MAX_GROUPS = 31             # most groups excel_stats lists (a month of day-wise lines)


# ---------- Finding and reading workbooks ----------
def excel_files():
    """Synced Excel files (from manifest.json), e.g. ['activity_report.xlsx']."""
    return [f for f in known_files() if f.lower().endswith(".xlsx")]


def find_excel(document):
    """Excel files whose name contains `document` (ignoring case). Empty → all Excel files."""
    d = document.lower().strip()
    return [f for f in excel_files() if d in f.lower()] if d else excel_files()


MISSING = {"-", "--", "—", "n/a", "N/A", ""}   # cells that mean "no value" in exported data


def clean(df):
    """Make a sheet usable for maths:
    - drop empty rows and empty columns
    - '-' and similar → missing value
    - a text column whose every value is a number ('151', '3645') → real number column
    Row index is kept, so Excel row numbers stay correct."""
    df = df.dropna(how="all").dropna(axis=1, how="all")
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):   # pandas 3 has a separate str dtype
            s = df[col].map(lambda x: None if isinstance(x, str) and x.strip() in MISSING else x)
            nums = pd.to_numeric(s, errors="coerce")
            if s.notna().any() and nums.notna().sum() == s.notna().sum():
                df[col] = nums                           # every value was a number
            else:
                df[col] = s
    return df


def is_table(df):
    """A real table has a header row. If more than 1 in 4 column names are 'Unnamed: N'
    or a number/date (= the first data row was used as header), it's a dashboard,
    pivot or hand-made layout, not a table the Excel tools can query."""
    if df.empty or len(df.columns) == 0:
        return False
    bad = sum(not isinstance(c, str) or c.startswith("Unnamed:") for c in df.columns)
    return bad / len(df.columns) <= 0.25


@lru_cache(maxsize=8)
def _read(name, mtime):
    """Read and clean every sheet once. `mtime` is part of the cache key, so an edited file is read again."""
    sheets = pd.read_excel(DOCS_DIR / name, sheet_name=None)
    return {sheet: clean(df) for sheet, df in sheets.items()}


def tables(name):
    """Only the sheets that are real tables: {sheet name: DataFrame}."""
    return {s: df for s, df in read_workbook(name).items() if is_table(df)}


def read_workbook(name):
    """{sheet name: DataFrame}. Treat the result as read-only, because it is shared through the cache."""
    return _read(name, (DOCS_DIR / name).stat().st_mtime)


# ---------- Describing columns ----------
def fmt(val):
    """Same cleaning as ingest.py: dates → 2026-01-05, 25000.0 → 25000."""
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return val


def describe_column(col, series):
    """One line per column: its type plus a range or example values."""
    s = series.dropna()
    if s.empty:
        return f"- {col}: (empty)"
    if pd.api.types.is_datetime64_any_dtype(s):
        return f"- {col}: date, {fmt(s.min())} to {fmt(s.max())}"
    if pd.api.types.is_bool_dtype(s):
        return f"- {col}: yes/no"
    if pd.api.types.is_numeric_dtype(s):
        return f"- {col}: number, {fmt(s.min())} to {fmt(s.max())}"
    kinds = {seconds(x)[1] for x in s}
    if kinds == {"time"}:
        return f"- {col}: duration (H:MM:SS), {show(min(seconds(x)[0] for x in s), 'time')} to {show(max(seconds(x)[0] for x in s), 'time')}"
    if kinds == {"pace"}:
        return f"- {col}: pace (min'sec\"), {show(min(seconds(x)[0] for x in s), 'pace')} to {show(max(seconds(x)[0] for x in s), 'pace')}"
    values = s.astype(str).str.strip().unique()
    if len(values) <= MAX_LISTED_VALUES:
        return f"- {col}: text, values: {', '.join(values)}"
    return f"- {col}: text, {len(values)} different values, e.g. {', '.join(values[:3])}"


# ---------- Tool ----------
@tool
def excel_overview(document: str = "") -> str:
    """Describe the user's Excel files: sheet names, row counts, column names, column
    types, date ranges and example values. Call this FIRST, before any other Excel
    tool, to learn the exact sheet and column names.

    document: optional part of the file name, e.g. "activity". Leave empty for all Excel files.
    """
    files = find_excel(document)
    if not files:
        return (f"No Excel file matches '{document}'. "
                f"Excel files: {', '.join(excel_files()) or 'none synced yet'}")
    parts = []
    for name in files:
        skipped = []
        for sheet, df in read_workbook(name).items():
            if not is_table(df):
                skipped.append(sheet)
                continue
            lines = [f"File: {name} | Sheet: {sheet} | {len(df)} rows"]
            lines += [describe_column(col, df[col]) for col in df.columns]
            parts.append("\n".join(lines))
        if skipped:
            parts.append(f"File: {name} | Not tables (empty, or no header row), "
                         f"use search_docs for these: {', '.join(skipped)}")
    return "\n\n".join(parts)


# ---------- Step 3.2: picking one file / sheet / column ----------
# These raise ValueError with a helpful message; the tool turns it into text for Qwen.
def one_file(document):
    """Exactly one Excel file for `document`, or a clear error."""
    files = find_excel(document)
    if len(files) == 1:
        return files[0]
    if not files:
        raise ValueError(f"No Excel file matches '{document}'. "
                         f"Excel files: {', '.join(excel_files()) or 'none synced yet'}")
    raise ValueError(f"'{document}' matches several files: {', '.join(files)}. Use a more specific name.")


def find_column(df, column):
    """Real column name for `column`, ignoring case and spaces ('hours' → 'Hours'), or None."""
    wanted = column.lower().strip()
    for col in df.columns:
        if str(col).lower().strip() == wanted:
            return col
    return None


def need_column(df, column, sheet):
    col = find_column(df, column)
    if col is None:
        raise ValueError(f"No column '{column}' in sheet '{sheet}'. "
                         f"Columns: {', '.join(map(str, df.columns))}")
    return col


def pick_sheet(name, sheet, columns):
    """The named sheet, or else the first sheet that has all the `columns` the call uses."""
    sheets = tables(name)
    if not sheets:
        raise ValueError(f"{name} has no sheet with a proper header row; use search_docs for it.")
    if sheet:
        for s in sheets:
            if s.lower() == sheet.lower().strip():
                return s, sheets[s]
        raise ValueError(f"No table sheet '{sheet}' in {name}. Table sheets: {', '.join(sheets)}")
    used = [c for c in columns if c]
    for s, df in sheets.items():
        if all(find_column(df, c) is not None for c in used):
            return s, df
    first = next(iter(sheets))
    return first, sheets[first]                    # need_column() will then explain what's missing


def match_mask(series, value):
    """True for each row where the column matches `value`.
    Numbers: equal (5 ≠ 15). Everything else: 'contains', ignoring case, on the
    cleaned text — so value '2026-03' matches every date in March 2026."""
    v = value.strip()
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        try:
            return series == float(v)
        except ValueError:
            pass                                    # not a number → fall back to text match
    text = series.map(lambda x: str(fmt(x)) if pd.notna(x) else "")
    return text.str.contains(v, case=False, regex=False)


def format_row(idx, row):
    """Same style as ingest.py, plus the Excel row number (header is row 1)."""
    pairs = [f"{col}: {fmt(val)}" for col, val in row.items() if pd.notna(val)]
    return f"row {idx + 2}: " + " | ".join(pairs)


# ---------- Step 3.3: date range (shared by both tools) ----------
def find_date_column(df, date_column, sheet):
    """The named date column, or else the sheet's first column with a date type (or None)."""
    if date_column:
        col = need_column(df, date_column, sheet)
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise ValueError(f"Column '{col}' does not contain dates.")
        return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def parse_day(text, end=False):
    """'2026-10-05' → that day.  '2026-10' → first day of the month (or last day if end=True)."""
    t = text.strip()
    try:
        if re.fullmatch(r"\d{4}-\d{1,2}", t):
            month = pd.Period(t, freq="M")
            return (month.end_time if end else month.start_time).normalize()
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", t):          # strict: 'oct' or '5/10' are rejected
            return pd.Timestamp(t).normalize()
    except ValueError:
        pass
    raise ValueError(f"Date '{text}' should look like 2026-10-05, or 2026-10 for a whole month.")


def filter_dates(df, rows, sheet, date_column, last_days, date_from, date_to):
    """Keep rows inside the date range. Python does the date maths, not the model."""
    last_days = int(last_days or 0)
    if not (last_days or date_from or date_to):
        return rows, ""
    col = find_date_column(df, date_column, sheet)
    if col is None:
        raise ValueError(f"Sheet '{sheet}' has no date column, so it can't be filtered by date.")
    start = end = None
    if last_days:                                   # last_days=10 → today and the 9 days before it
        end = pd.Timestamp(dt.date.today())
        start = end - pd.Timedelta(days=last_days - 1)
    if date_from:
        start = parse_day(date_from)
    if date_to:
        end = parse_day(date_to, end=True)
    day = rows[col].dt.normalize()
    mask = pd.Series(True, index=rows.index)
    if start is not None:
        mask &= day >= start
    if end is not None:
        mask &= day <= end
    span = f"{fmt(start) if start is not None else '…'} to {fmt(end) if end is not None else '…'}"
    return rows[mask], f", {col} from {span}"


def latest_hint(df):
    """When a date filter finds nothing, tell the model where the data actually ends."""
    col = find_date_column(df, "", "")
    return f"\nLatest {col} in this sheet: {fmt(df[col].max())}" if col is not None else ""


def select_rows(document, sheet, column, value, date_column, last_days, date_from, date_to, also_uses=()):
    """File → sheet → text/number filter → date range. Shared by excel_rows and excel_stats."""
    name = one_file(document)
    sheet_name, df = pick_sheet(name, sheet, [column, date_column, *also_uses])
    rows, note = df, ""
    if column or value:
        if not (column and value):
            raise ValueError("Give both column and value to filter, or neither.")
        col = need_column(df, column, sheet_name)
        rows = rows[match_mask(rows[col], value)]
        note = f" where {col} matches '{value}'"
    rows, date_note = filter_dates(df, rows, sheet_name, date_column, last_days, date_from, date_to)
    return name, sheet_name, df, rows, note + date_note


# ---------- Step 3.2: excel_rows ----------
@tool
def excel_rows(document: str = "", sheet: str = "", column: str = "", value: str = "",
               last_days: int = 0, date_from: str = "", date_to: str = "", date_column: str = "",
               sort_by: str = "", descending: bool = False, limit: int = 5) -> str:
    """Return rows from one of the user's Excel files, optionally filtered and sorted.
    Use excel_overview first to learn the exact column names.

    document: part of the Excel file name, e.g. "activity". Can be empty if there is only one Excel file.
    sheet: sheet name; leave empty to use the first sheet that has the columns you use.
    column + value: keep only rows where `column` matches `value`. Text matches if it contains
      the value, ignoring case; numbers must be equal. Leave both empty to keep all rows.
    last_days: only rows from the last N days including today, e.g. 10. 0 = no limit.
    date_from / date_to: only rows in this date range, e.g. "2026-10-01" / "2026-10-15",
      or a whole month like "2026-10". Do NOT calculate dates yourself for "last N days"; use last_days.
    date_column: which date column to use; leave empty for the sheet's first date column.
    sort_by: column to sort by, e.g. the date column. Leave empty to keep the file order.
    descending: true = newest / largest first. For the LATEST entry use sort_by=<date column>,
      descending=true, limit=1. For the latest and the PREVIOUS one use limit=2.
    limit: how many rows to return (1 to 20).
    """
    try:
        name, sheet_name, df, rows, note = select_rows(
            document, sheet, column, value, date_column, last_days, date_from, date_to,
            also_uses=[sort_by])
        if sort_by:
            sort_col = need_column(df, sort_by, sheet_name)
            try:
                rows = rows.sort_values(sort_col, ascending=not descending,
                                        kind="stable", na_position="last")
            except TypeError:
                raise ValueError(f"Column '{sort_col}' mixes numbers and text, so it can't be sorted.")
            note += f", sorted by {sort_col} {'newest/largest' if descending else 'oldest/smallest'} first"
        elif descending:
            rows = rows.iloc[::-1]                          # no sort column: last rows of the file first
            note += ", last rows first"
    except ValueError as e:
        return f"Error: {e}"

    limit = max(1, min(int(limit), MAX_ROWS))
    header = f"{name} | Sheet: {sheet_name} | {len(rows)} of {len(df)} rows{note}"
    if rows.empty:
        return header + "\nNo matching rows." + latest_hint(df)
    shown = rows.head(limit)
    if len(rows) > limit:
        header += f" (showing {limit})"
    return header + "\n" + "\n".join(format_row(i, r) for i, r in shown.iterrows())


# ---------- Step 3.3: turning values into numbers ----------
HMS = re.compile(r"(\d+):(\d{2}):(\d{2})")          # duration 00:31:19
PACE = re.compile(r"""(\d+)'(\d{1,2})"?""")          # pace 9'57"


def seconds(x):
    """(seconds, kind) for a duration or pace value, or (None, None) if it isn't one."""
    if isinstance(x, dt.time):                       # Excel time cell
        return x.hour * 3600 + x.minute * 60 + x.second, "time"
    if isinstance(x, (dt.timedelta, pd.Timedelta)):
        return x.total_seconds(), "time"
    s = str(x).strip()
    if m := HMS.fullmatch(s):
        h, mi, se = map(int, m.groups())
        return h * 3600 + mi * 60 + se, "time"
    if m := PACE.fullmatch(s):
        mi, se = map(int, m.groups())
        return mi * 60 + se, "pace"
    return None, None


def to_numbers(series, col):
    """Non-empty values as floats + their kind: 'number', 'time' (H:MM:SS) or 'pace' (M'SS")."""
    s = series.dropna()
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float), "number"
    parsed = [seconds(x) for x in s]
    kinds = {k for _, k in parsed}
    if None in kinds or len(kinds) > 1:
        raise ValueError(f"Column '{col}' is text, not numbers / durations / paces, so it can't be calculated. "
                         f"Use operation 'count', or group_by this column.")
    return pd.Series([v for v, _ in parsed], index=s.index, dtype=float), (kinds.pop() if kinds else "number")


def show(v, kind):
    """Number back to text in the column's own style."""
    if kind == "number":
        return str(fmt(round(float(v), 2)))
    secs = int(round(v))
    if kind == "pace":
        return f"{secs // 60}'{secs % 60:02d}\""
    return f"{secs // 3600}:{secs % 3600 // 60:02d}:{secs % 60:02d}"


# ---------- Step 3.3: excel_stats ----------
OPERATIONS = {"sum", "mean", "median", "min", "max", "count"}
ALIASES = {"total": "sum", "average": "mean", "avg": "mean", "minimum": "min", "maximum": "max",
           "lowest": "min", "highest": "max", "number": "count"}
PERIODS = {"day": "D", "week": "W", "month": "M", "year": "Y"}   # weeks run Monday–Sunday


def count_text(n):
    return f"{n} value" if n == 1 else f"{n} values"


def period_label(p, group):
    return f"week of {p.start_time:%Y-%m-%d}" if group == "week" else str(p)


@tool
def excel_stats(operation: str, column: str = "", document: str = "", sheet: str = "",
                group_by: str = "", filter_column: str = "", filter_value: str = "",
                last_days: int = 0, date_from: str = "", date_to: str = "",
                date_column: str = "") -> str:
    """Calculate an exact number from one of the user's Excel files: sum, mean (average),
    median, min, max or count — for all rows, a date range, and/or per group.
    Use this for totals, averages, best/worst, "how many", trends, day-wise / week-wise /
    month-wise analysis. Use excel_overview first to learn the exact column names.

    operation: one of sum, mean, median, min, max, count.
    column: number column to calculate, e.g. "Amount". Durations (00:31:19) and paces (9'57")
      also work. For count, leave empty to count rows.
    document: part of the Excel file name. Can be empty if there is only one Excel file.
    sheet: sheet name; leave empty to use the first sheet that has the columns you use.
    group_by: "day", "week", "month" or "year" for a result per period, or a column name
      (e.g. a category column) for a result per value. Leave empty for one overall result.
    filter_column + filter_value: only rows where this column contains this value.
    last_days: only the last N days including today, e.g. 10. Do NOT calculate dates yourself.
    date_from / date_to: date range like "2026-10-01" / "2026-10-15", or a month like "2026-10".
    date_column: which date column to use; leave empty for the sheet's first date column.
    """
    op = ALIASES.get(operation.lower().strip(), operation.lower().strip())
    group = group_by.strip()
    try:
        if op not in OPERATIONS:
            raise ValueError(f"Unknown operation '{operation}'. Use one of: {', '.join(sorted(OPERATIONS))}.")
        group_col_name = "" if group.lower() in PERIODS else group
        name, sheet_name, df, rows, note = select_rows(
            document, sheet, filter_column, filter_value, date_column, last_days, date_from, date_to,
            also_uses=[column, group_col_name])
        header = f"{name} | Sheet: {sheet_name} | {len(rows)} of {len(df)} rows{note}"
        if rows.empty:
            return header + "\nNo matching rows." + latest_hint(df)

        if column:
            col = need_column(df, column, sheet_name)
            values, kind = ((rows[col].dropna(), "number") if op == "count"
                            else to_numbers(rows[col], col))
        elif op == "count":
            col, values, kind = "rows", pd.Series(1.0, index=rows.index), "number"
        else:
            raise ValueError(f"Operation '{op}' needs a column.")

        def calc(v):
            return str(len(v)) if op == "count" else show(getattr(v, op)(), kind)

        if not group:                                           # one overall result
            text = f"{op} of {col} = {calc(values)}"
            if op in ("min", "max") and len(values):
                i = values.idxmin() if op == "min" else values.idxmax()
                date_col = find_date_column(df, date_column, sheet_name)
                when = f", {fmt(rows.at[i, date_col])}" if date_col is not None and pd.notna(rows.at[i, date_col]) else ""
                text += f" (row {i + 2}{when})"
            return f"{header}\n{text} ({count_text(len(values))})"

        if group.lower() in PERIODS:                            # per day / week / month / year
            date_col = find_date_column(df, date_column, sheet_name)
            if date_col is None:
                raise ValueError(f"Sheet '{sheet_name}' has no date column to group by {group}.")
            keys = rows.loc[values.index, date_col].dt.to_period(PERIODS[group.lower()])
            label = lambda k: period_label(k, group.lower())
            by = group.lower()
        else:                                                   # per value of a column
            gcol = need_column(df, group, sheet_name)
            keys = rows.loc[values.index, gcol]
            label, by = (lambda k: str(fmt(k))), gcol
        groups = list(values.groupby(keys))
        lines = [f"{label(k)}: {calc(v)} ({count_text(len(v))})" for k, v in groups[:MAX_GROUPS]]
        more = f"\n…and {len(groups) - MAX_GROUPS} more groups; use a shorter date range." if len(groups) > MAX_GROUPS else ""
        return f"{header}\n{op} of {col} per {by}:\n" + "\n".join(lines) + more
    except ValueError as e:
        return f"Error: {e}"


if __name__ == "__main__":
    print("Excel files:", excel_files())
    print()
    print(excel_overview.invoke({"document": ""}))

    demo = next((f for f in excel_files() if tables(f)), None)     # first file that has a real table
    if demo is None:
        raise SystemExit("\nNo Excel file with a proper table to test.")
    print(f"\n(Tests below use: {demo})")

    print("\n=== excel_rows: last 3 rows of the file ===")
    print(excel_rows.invoke({"document": demo, "descending": True, "limit": 3}))

    print("\n=== excel_rows: last 10 days ===")
    print(excel_rows.invoke({"document": demo, "last_days": 10}))

    print("\n=== excel_stats: number of rows per month ===")
    print(excel_stats.invoke({"document": demo, "operation": "count", "group_by": "month"}))

    print("\n=== excel_rows: wrong column name (Qwen would read this and retry) ===")
    print(excel_rows.invoke({"document": demo, "column": "no_such_column", "value": "x"}))