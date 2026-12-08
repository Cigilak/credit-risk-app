"""
 credit risk assessment: Streamlit dashboard for profiling and exploration and model development.

Pages
  1. Data profiling   - quality, missing values, outliers and anomalies per table
  2. Exploration      - applicant-level analysis of default risk, with features
                        joined in from bureau, previous applications, instalments,
                        credit card and POS tables
  3. SQL explorer     - run your own read-only DuckDB queries

Run:
    pip install -r requirements.txt
    python convert_to_parquet.py --raw data/raw --out data/parquet
    streamlit run app.py
"""
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PARQUET_DIR = Path("data/parquet")
SAMPLE_ROWS = 200_000          # rows sampled for histograms and box plots
SCATTER_ROWS = 20_000          # rows sampled for scatter plots
SENTINEL = 365243              # placeholder used in DAYS_* columns (about 1,000 years)
HIGH_MISSING_PCT = 50          # columns above this are flagged
RARE_CATEGORY_PCT = 0.5        # category values below this share are flagged
FEATURE_TABLE = "app_features" # applicant table enriched with joined features

st.set_page_config(page_title="MCAP Credit Risk Dashboard", layout="wide")

# Primary or natural keys per table, used for the duplicate check.
KEYS = {
    "application_train": ["SK_ID_CURR"],
    "application_test": ["SK_ID_CURR"],
    "app_features": ["SK_ID_CURR"],
    "bureau": ["SK_ID_BUREAU"],
    "bureau_balance": ["SK_ID_BUREAU", "MONTHS_BALANCE"],
    "previous_application": ["SK_ID_PREV"],
    "POS_CASH_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
    "credit_card_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
    "installments_payments": ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"],
}

# Column families that tend to be missing together in application_train.
COLUMN_GROUPS = {
    "Building info (_AVG)": r"_AVG$",
    "Building info (_MODE)": r"_MODE$",
    "Building info (_MEDI)": r"_MEDI$",
    "External scores (EXT_SOURCE_*)": r"^EXT_SOURCE_",
    "Credit bureau enquiries (AMT_REQ_CREDIT_BUREAU_*)": r"^AMT_REQ_CREDIT_BUREAU_",
    "Social circle defaults (*_CNT_SOCIAL_CIRCLE)": r"_CNT_SOCIAL_CIRCLE$",
}

# Rule-based anomaly checks: (description, kind, SQL condition). {t} is the table.
# kind: "Data error", "Placeholder" or "Risk signal" (real behaviour, not bad data).
APPLICATION_RULES = [
    ("Employment days set to 365243 placeholder", "Placeholder", f"DAYS_EMPLOYED = {SENTINEL}"),
    ("Day counts positive (should be negative)", "Data error",
     "DAYS_BIRTH > 0 OR DAYS_REGISTRATION > 0 OR DAYS_ID_PUBLISH > 0 OR DAYS_LAST_PHONE_CHANGE > 0"),
    ("Age under 18 or over 100", "Data error", "-DAYS_BIRTH / 365.25 NOT BETWEEN 18 AND 100"),
    ("Gender recorded as XNA", "Placeholder", "CODE_GENDER = 'XNA'"),
    ("Organization type XNA", "Placeholder", "ORGANIZATION_TYPE = 'XNA'"),
    ("Income above 99.9th percentile", "Data error",
     "AMT_INCOME_TOTAL > (SELECT quantile_cont(AMT_INCOME_TOTAL, 0.999) FROM {t})"),
    ("Annuity larger than credit amount", "Data error", "AMT_ANNUITY > AMT_CREDIT"),
    ("Credit more than 2x goods price", "Risk signal", "AMT_CREDIT > 2 * AMT_GOODS_PRICE"),
    ("Annuity above 50% of income", "Risk signal", "AMT_ANNUITY > 0.5 * AMT_INCOME_TOTAL"),
    ("10 or more children", "Data error", "CNT_CHILDREN >= 10"),
    ("Family size smaller than children + 1", "Data error", "CNT_FAM_MEMBERS < CNT_CHILDREN + 1"),
    ("Social circle defaults exceed observations", "Data error",
     "DEF_30_CNT_SOCIAL_CIRCLE > OBS_30_CNT_SOCIAL_CIRCLE OR DEF_60_CNT_SOCIAL_CIRCLE > OBS_60_CNT_SOCIAL_CIRCLE"),
    ("Social circle above 100 observations", "Data error", "OBS_30_CNT_SOCIAL_CIRCLE > 100"),
]
ANOMALY_RULES = {
    "application_train": APPLICATION_RULES,
    "application_test": APPLICATION_RULES,
    "bureau": [
        ("End date more than 100 years ago", "Data error",
         "DAYS_CREDIT_ENDDATE < -36500 OR DAYS_ENDDATE_FACT < -36500"),
        ("Negative current debt", "Data error", "AMT_CREDIT_SUM_DEBT < 0"),
        ("Negative credit limit", "Data error", "AMT_CREDIT_SUM_LIMIT < 0"),
        ("Debt above total credit", "Data error", "AMT_CREDIT_SUM_DEBT > AMT_CREDIT_SUM"),
        ("Last update in the future", "Data error", "DAYS_CREDIT_UPDATE > 0"),
        ("Currently overdue", "Risk signal", "CREDIT_DAY_OVERDUE > 0"),
    ],
    "bureau_balance": [
        ("Status unknown (X)", "Placeholder", "STATUS = 'X'"),
        ("30+ days past due (status 2 to 5)", "Risk signal", "STATUS IN ('2', '3', '4', '5')"),
    ],
    "previous_application": [
        ("Dates set to 365243 placeholder", "Placeholder",
         f"DAYS_FIRST_DRAWING = {SENTINEL} OR DAYS_FIRST_DUE = {SENTINEL} OR "
         f"DAYS_LAST_DUE_1ST_VERSION = {SENTINEL} OR DAYS_LAST_DUE = {SENTINEL} OR DAYS_TERMINATION = {SENTINEL}"),
        ("Negative down payment", "Data error", "AMT_DOWN_PAYMENT < 0 OR RATE_DOWN_PAYMENT < 0"),
        ("Credit granted above 2x amount applied", "Data error",
         "AMT_APPLICATION > 0 AND AMT_CREDIT > 2 * AMT_APPLICATION"),
        ("Seller area unknown (-1)", "Placeholder", "SELLERPLACE_AREA = -1"),
        ("Application refused", "Risk signal", "NAME_CONTRACT_STATUS = 'Refused'"),
    ],
    "installments_payments": [
        ("Payment missing", "Data error", "AMT_PAYMENT IS NULL OR DAYS_ENTRY_PAYMENT IS NULL"),
        ("Instalment amount of zero", "Data error", "AMT_INSTALMENT = 0"),
        ("Paid late", "Risk signal", "DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT"),
        ("Paid less than due", "Risk signal", "AMT_PAYMENT < AMT_INSTALMENT"),
    ],
    "credit_card_balance": [
        ("Negative balance", "Data error", "AMT_BALANCE < 0"),
        ("Negative drawings", "Data error", "AMT_DRAWINGS_CURRENT < 0 OR AMT_DRAWINGS_ATM_CURRENT < 0"),
        ("Balance above credit limit", "Risk signal",
         "AMT_CREDIT_LIMIT_ACTUAL > 0 AND AMT_BALANCE > AMT_CREDIT_LIMIT_ACTUAL"),
        ("Days past due", "Risk signal", "SK_DPD > 0"),
    ],
    "POS_CASH_balance": [
        ("Negative future instalments", "Data error", "CNT_INSTALMENT_FUTURE < 0"),
        ("Days past due", "Risk signal", "SK_DPD > 0"),
    ],
}

# Applicant-level features calculated on the application_train row.
# Each entry: (SQL expression, alias, columns it needs, plain-English definition).
DERIVED_FEATURES = [
    ("-DAYS_BIRTH / 365.25", "AGE_YEARS", ["DAYS_BIRTH"],
     "Applicant age in years at application."),
    (f"CASE WHEN DAYS_EMPLOYED = {SENTINEL} THEN NULL ELSE -DAYS_EMPLOYED / 365.25 END",
     "YEARS_EMPLOYED", ["DAYS_EMPLOYED"],
     "Years in current job; the 365243 placeholder is set to missing."),
    (f"CASE WHEN DAYS_EMPLOYED = {SENTINEL} THEN 1 ELSE 0 END", "FLAG_EMPLOYED_PLACEHOLDER", ["DAYS_EMPLOYED"],
     "1 if DAYS_EMPLOYED held the 365243 placeholder (typically pensioners or unemployed)."),
    ("AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL, 0)", "CREDIT_INCOME_RATIO", ["AMT_CREDIT", "AMT_INCOME_TOTAL"],
     "Loan amount divided by annual income."),
    ("AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)", "ANNUITY_INCOME_RATIO", ["AMT_ANNUITY", "AMT_INCOME_TOTAL"],
     "Loan annuity divided by income: a payment-burden ratio."),
    ("AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)", "CREDIT_ANNUITY_RATIO", ["AMT_CREDIT", "AMT_ANNUITY"],
     "Loan amount divided by annuity: a proxy for loan term."),
    ("AMT_GOODS_PRICE / NULLIF(AMT_CREDIT, 0)", "GOODS_CREDIT_RATIO", ["AMT_GOODS_PRICE", "AMT_CREDIT"],
     "Price of goods divided by loan amount; below 1 means the loan exceeds the goods price."),
    ("AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)", "INCOME_PER_PERSON", ["AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"],
     "Income divided by family size."),
    ("CASE WHEN BUR_N_LOANS IS NULL AND PREV_N_APPS IS NULL AND CC_AVG_UTILIZATION IS NULL THEN 'No history' "
     "WHEN BUR_N_LOANS IS NULL AND PREV_N_APPS IS NOT NULL THEN 'Internal history only' "
     "WHEN PREV_N_APPS IS NULL AND CC_AVG_UTILIZATION IS NULL THEN 'Bureau history only' "
     "ELSE 'Bureau and internal history' END",
     "CREDIT_HISTORY_TYPE", [],
     "Where the applicant has credit history: none, only with this lender, only at the bureau, or both."),
    ("(0.2 * COALESCE(EXT_SOURCE_1, 0) + 0.4 * COALESCE(EXT_SOURCE_2, 0) + 0.4 * COALESCE(EXT_SOURCE_3, 0)) "
     "/ NULLIF(0.2 * CAST(EXT_SOURCE_1 IS NOT NULL AS INTEGER) "
     "+ 0.4 * CAST(EXT_SOURCE_2 IS NOT NULL AS INTEGER) "
     "+ 0.4 * CAST(EXT_SOURCE_3 IS NOT NULL AS INTEGER), 0)",
     "EXT_SOURCE_WEIGHTED", ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"],
     "Weighted mean of external scores (20/40/40), using only the scores available; weights rescaled to sum to 1."),


]

# Child-table aggregates. Each child table is grouped by SK_ID_CURR to one row
# per applicant, then LEFT JOINed to application_train on SK_ID_CURR.
# Each entry: (SQL aggregate, alias, columns it needs, plain-English definition).
CHILD_AGGREGATES = {
    "bureau": [
        ("COUNT(*)", "BUR_N_LOANS", [], "Number of credits at other lenders reported to the credit bureau."),
        ("SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)", "BUR_N_ACTIVE", ["CREDIT_ACTIVE"],
         "Number of those credits still active."),
        ("SUM(AMT_CREDIT_SUM_DEBT)", "BUR_TOTAL_DEBT", ["AMT_CREDIT_SUM_DEBT"],
         "Total current debt across bureau credits."),
        ("SUM(AMT_CREDIT_SUM_OVERDUE)", "BUR_TOTAL_OVERDUE", ["AMT_CREDIT_SUM_OVERDUE"],
         "Total amount currently overdue across bureau credits."),
        ("MAX(CREDIT_DAY_OVERDUE)", "BUR_MAX_DAYS_OVERDUE", ["CREDIT_DAY_OVERDUE"],
         "Most days past due on any bureau credit."),
        ("SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0)", "BUR_DEBT_CREDIT_RATIO",
         ["AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM"], "Total bureau debt divided by total bureau credit amount."),
        ("SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN AMT_CREDIT_SUM_DEBT ELSE 0 END) / NULLIF(SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN AMT_CREDIT_SUM ELSE 0 END), 0)", "BUR_ACTIVEDEBT_CREDIT_RATIO",
         ["AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM", "CREDIT_ACTIVE"], "Total active bureau debt divided by total active bureau credit amount."),
        ("-MAX(DAYS_CREDIT) / 365.25", "BUR_YEARS_SINCE_LAST_CREDIT", ["DAYS_CREDIT"],
         "Years since the applicant last took a credit elsewhere."),
        ("COUNT(CASE WHEN CREDIT_DAYS >= -180 THEN SK_ID_BUREAU END)", "BUR_CREDIT_SEEKER", ["SK_ID_BUREAU", "CREDIT_DAYS"],
         "Total amount currently overdue across bureau credits."),
        ("SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN AMT_ANNUITY ELSE 0 END)", "BUR_TOTAL_ACTIVE_ANNUITY",
         ["AMT_ANNUITY", "CREDIT_ACTIVE"], "Total active annuity amount applicable for the borrower"),
        ("LN(1 + GREATEST(AVG(CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 " "THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL END), 0))",
         "CC_LOG_UTILIZATION", ["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"], "Log of (1 + average monthly utilization). Negative averages set to 0 before the log."),
        
    ],
    "previous_application": [
        ("COUNT(*)", "PREV_N_APPS", [], "Number of previous applications with this lender."),
        ("AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0 END)", "PREV_REFUSED_RATE",
         ["NAME_CONTRACT_STATUS"], "Share of previous applications that were refused."),
        ("SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END)", "PREV_N_APPROVED",
         ["NAME_CONTRACT_STATUS"], "Number of previous applications approved."),
        ("AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))", "PREV_CREDIT_APPLICATION_RATIO",
         ["AMT_CREDIT", "AMT_APPLICATION"], "Average of credit granted divided by amount applied for."),
    ],
    "installments_payments": [
        ("COUNT(*)", "INST_N_PAYMENTS", [], "Number of instalments on previous loans with this lender."),
        ("AVG(CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0 END)", "INST_LATE_RATE",
         ["DAYS_ENTRY_PAYMENT", "DAYS_INSTALMENT"], "Share of instalments paid after the due date."),
        ("AVG(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0))", "INST_AVG_DAYS_LATE",
         ["DAYS_ENTRY_PAYMENT", "DAYS_INSTALMENT"], "Average days late per instalment (0 if on time)."),
        ("AVG(CASE WHEN AMT_PAYMENT < AMT_INSTALMENT THEN 1.0 ELSE 0 END)", "INST_UNDERPAID_RATE",
         ["AMT_PAYMENT", "AMT_INSTALMENT"], "Share of instalments paid less than the amount due."),
    ],
    "credit_card_balance": [
        ("AVG(CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL END)",
         "CC_AVG_UTILIZATION", ["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"], "Average monthly card balance divided by credit limit."),
        ("SUM(CNT_DRAWINGS_ATM_CURRENT)", "CC_SUM_ATMDRAWINGS_CURRENT", ["SK_DPD"], "Sum of the amount drawn from ATMs everymonth on cards."),
        ("SUM(CNT_DRAWINGS_CURRENT)", "CC_SUM_DRAWINGS_CURRENT", ["CNT_DRAWINGS_CURRENT"], "Sum of the amount drawn everymonth on cards."),
        ("MAX(SK_DPD)", "CC_MAX_DPD", ["SK_DPD"], "Most days past due in any month on previous cards."),
        ("AVG(AMT_TOTAL_RECEIVABLE)", "CC_AVG_RECEIVABLE", ["AMT_TOTAL_RECEIVABLE"], "Mean of the amount drawn everymonth on cards."),
        ("MODE(NAME_CONTRACT_STATUS)", "CC_MODE_CONTRACT_STATUS", ["NAME_CONTRACT_STATUS"], "Mode of the dominant account status over time."),
    ],
    "POS_CASH_balance": [
        ("COUNT(*)", "POS_N_MONTHS", [], "Number of monthly records on previous POS and cash loans."),
        ("MAX(SK_DPD)", "POS_MAX_DPD", ["SK_DPD"], "Most days past due in any month on previous POS and cash loans."),
    ],
}

# How each child table relates to the applicant, for the join documentation.
CHILD_GRAIN = {
    "bureau": "One row per credit the applicant holds at other lenders",
    "previous_application": "One row per previous application with this lender",
    "installments_payments": "One row per instalment paid on a previous loan",
    "credit_card_balance": "One row per month per previous credit card",
    "POS_CASH_balance": "One row per month per previous POS or cash loan",
}

NUMERIC_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT",
                 "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "REAL"}


# =========================================================================== #
# DuckDB helpers
# =========================================================================== #
# Standard table names. Longer names first so "bureau_balance" wins over "bureau".
CANONICAL = ["HomeCredit_columns_description", "application_train", "application_test", "bureau_balance",
             "bureau", "previous_application", "POS_CASH_balance", "credit_card_balance", "installments_payments"]


def canonical_name(stem: str) -> str:
    """Map names like 'application_train_sample' or 'Bureau (1)' to the standard table name."""
    s = re.sub(r"[\s\-]+", "_", stem.lower())
    s = re.sub(r"[^a-z_]", "", s)
    for name in CANONICAL:
        if name.lower() in s:
            return name
    return stem


@st.cache_resource
def get_con() -> duckdb.DuckDBPyConnection:
    """One in-memory DuckDB with a view per Parquet file, named by standard table name."""
    con = duckdb.connect()
    used = set()
    for f in sorted(PARQUET_DIR.glob("*.parquet")):
        name = canonical_name(f.stem)
        if name in used:          # two files for one table: keep the first, expose the other as-is
            name = f.stem
        used.add(name)
        con.execute(f'CREATE OR REPLACE VIEW "{name}" AS SELECT * FROM read_parquet(\'{f.as_posix()}\')')
    return con


@st.cache_data(show_spinner=False)
def q(sql: str) -> pd.DataFrame:
    """Run SQL and return a DataFrame. Cached by query text."""
    return get_con().cursor().execute(sql).df()


def ident(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'


def lit(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def is_numeric(col_type: str) -> bool:
    return col_type in NUMERIC_TYPES or col_type.startswith("DECIMAL")


def as_list(value, n):
    """DuckDB returns quantile lists as arrays, or None when a column is empty."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return [None] * n
    return list(value)


def table_columns(tbl: str) -> pd.DataFrame:
    return q(f"DESCRIBE {ident(tbl)}")[["column_name", "column_type"]]


def list_tables() -> list[str]:
    return get_con().cursor().execute(
        "SELECT table_name FROM information_schema.tables ORDER BY table_name").df()["table_name"].tolist()


# =========================================================================== #
# Profiling logic
# =========================================================================== #
@st.cache_data(show_spinner="Profiling columns...")
def profile_table(tbl: str) -> tuple[pd.DataFrame, int]:
    t = ident(tbl)
    n = int(q(f"SELECT COUNT(*) AS n FROM {t}")["n"][0])
    schema = table_columns(tbl)
    cols = schema["column_name"].tolist()

    # Completeness and cardinality for every column, in one scan.
    agg = ", ".join(
        f'COUNT({ident(c)}) AS "nn_{i}", approx_count_distinct({ident(c)}) AS "d_{i}"'
        for i, c in enumerate(cols)
    )
    base = q(f"SELECT {agg} FROM {t}").iloc[0]
    prof = schema.rename(columns={"column_name": "column", "column_type": "type"})
    prof["non_null"] = [int(base[f"nn_{i}"]) for i in range(len(cols))]
    prof["missing"] = n - prof["non_null"]
    prof["missing_pct"] = (prof["missing"] / n * 100).round(2) if n else 0.0
    prof["distinct"] = [int(base[f"d_{i}"]) for i in range(len(cols))]
    prof["numeric"] = prof["type"].map(is_numeric)

    num_cols = prof.loc[prof["numeric"], "column"].tolist()
    if not num_cols:
        prof["has_365243"] = False
        return prof, n

    # Distribution statistics for numeric columns, in one scan.
    agg = ", ".join(
        f'MIN({ident(c)}) AS "min_{i}", MAX({ident(c)}) AS "max_{i}", '
        f'AVG({ident(c)}) AS "mean_{i}", STDDEV_SAMP({ident(c)}) AS "std_{i}", '
        f'quantile_cont({ident(c)}, [0.01, 0.25, 0.5, 0.75, 0.99]) AS "q_{i}"'
        for i, c in enumerate(num_cols)
    )
    s = q(f"SELECT {agg} FROM {t}").iloc[0]
    rows = []
    for i, c in enumerate(num_cols):
        p01, q25, med, q75, p99 = as_list(s[f"q_{i}"], 5)
        rows.append({"column": c, "min": s[f"min_{i}"], "p01": p01, "q25": q25, "median": med,
                     "q75": q75, "p99": p99, "max": s[f"max_{i}"], "mean": s[f"mean_{i}"],
                     "std": s[f"std_{i}"]})
    stats = pd.DataFrame(rows)

    # IQR outliers (outside Q1 - 1.5*IQR or Q3 + 1.5*IQR). Skip IDs, the target
    # and columns with no spread, such as 0/1 flags.
    cand = stats[~stats["column"].str.startswith("SK_ID") & (stats["column"] != "TARGET")].copy()
    cand["iqr"] = cand["q75"] - cand["q25"]
    cand = cand[cand["iqr"] > 0]
    if len(cand):
        agg = ", ".join(
            f'SUM(CASE WHEN {ident(r.column)} < {r.q25 - 1.5 * r.iqr!r} '
            f'OR {ident(r.column)} > {r.q75 + 1.5 * r.iqr!r} THEN 1 ELSE 0 END) AS "o_{i}"'
            for i, r in enumerate(cand.itertuples())
        )
        o = q(f"SELECT {agg} FROM {t}").iloc[0]
        cand["iqr_outliers"] = [int(o[f"o_{i}"] or 0) for i in range(len(cand))]
        stats = stats.merge(cand[["column", "iqr_outliers"]], on="column", how="left")
    else:
        stats["iqr_outliers"] = pd.NA

    prof = prof.merge(stats, on="column", how="left")
    prof["outlier_pct"] = (prof["iqr_outliers"] / prof["non_null"] * 100).astype(float).round(2)
    prof["has_365243"] = prof["max"].eq(SENTINEL)
    return prof, n


# Standard IV strength bands used in credit scoring.
IV_BANDS = [(0.02, "Not useful"), (0.1, "Weak"), (0.3, "Medium"), (0.5, "Strong"),
            (float("inf"), "Very strong (check for leakage)")]
IV_COLORS = {"Not useful": "#bdbdbd", "Weak": "#9ecae1", "Medium": "#4292c6", "Strong": "#08519c",
             "Very strong (check for leakage)": "#d62728"}


def iv_band(iv: float) -> str:
    for limit, label in IV_BANDS:
        if iv < limit:
            return label
    return IV_BANDS[-1][1]


@st.cache_data(show_spinner="Binning features for WOE, IV and mutual information...")
def target_bins(tbl: str, n_bins: int = 10, rare_pct: float = 1.0) -> pd.DataFrame:
    """Bin every feature and count applicants and defaults per bin.

    Numeric columns are split at deciles; missing values and the 365243
    placeholder get their own bins. Category values below rare_pct of rows are
    grouped as "Other (rare)". Returns one row per feature and bin, with WOE,
    the bin's IV contribution and its mutual-information contribution.
    """
    prof, n = profile_table(tbl)
    T = ident(tbl)
    feats = prof[~prof["column"].str.startswith("SK_ID") & (prof["column"] != "TARGET")]
    num = feats[feats["numeric"]]
    cat = feats[~feats["numeric"] & (feats["distinct"] <= 200)]
    parts, labels = [], {}

    if len(num):
        probs = [round(i / n_bins, 4) for i in range(1, n_bins)]

        def clean(col, has_sentinel):
            c = ident(col)
            return f"CASE WHEN {c} = {SENTINEL} THEN NULL ELSE {c} END" if has_sentinel else c

        agg = ", ".join(f'quantile_cont({clean(r.column, bool(r.has_365243))}, {probs}) AS "e_{i}"'
                        for i, r in enumerate(num.itertuples()))
        e = q(f"SELECT {agg} FROM {T}").iloc[0]
        for i, r in enumerate(num.itertuples()):
            edges = sorted({float(x) for x in as_list(e[f"e_{i}"], n_bins - 1) if x is not None and pd.notna(x)})
            if not edges:
                continue
            c = ident(r.column)
            idx = " + ".join(f"CAST({c} > {x!r} AS INTEGER)" for x in edges)
            sentinel = f"WHEN {c} = {SENTINEL} THEN 'placeholder 365243' " if bool(r.has_365243) else ""
            expr = f"CASE WHEN {c} IS NULL THEN 'missing' {sentinel}ELSE 'B' || LPAD(CAST({idx} AS VARCHAR), 2, '0') END"
            parts.append(f"SELECT {lit(r.column)} AS feature, 'numeric' AS kind, {expr} AS bin, "
                         f"COUNT(*) AS n, SUM(TARGET) AS bad FROM {T} GROUP BY 3")
            fmt = "{:,.4g}".format
            lab = {"B00": f"<= {fmt(edges[0])}"}
            lab.update({f"B{k:02d}": f"{fmt(edges[k - 1])} to {fmt(edges[k])}" for k in range(1, len(edges))})
            lab[f"B{len(edges):02d}"] = f"> {fmt(edges[-1])}"
            labels[r.column] = lab

    for col in cat["column"]:
        parts.append(f"SELECT {lit(col)} AS feature, 'categorical' AS kind, "
                     f"COALESCE(CAST({ident(col)} AS VARCHAR), 'missing') AS bin, "
                     f"COUNT(*) AS n, SUM(TARGET) AS bad FROM {T} GROUP BY 3")
    if not parts:
        return pd.DataFrame()

    df = q(" UNION ALL ".join(parts))
    df["n"] = df["n"].astype(float)
    df["bad"] = df["bad"].astype(float)
    rare = (df["kind"] == "categorical") & (df["n"] / n * 100 < rare_pct) & (df["bin"] != "missing")
    df.loc[rare, "bin"] = "Other (rare)"
    df = df.groupby(["feature", "kind", "bin"], as_index=False)[["n", "bad"]].sum()
    df["label"] = [labels.get(f, {}).get(b, b) for f, b in zip(df["feature"], df["bin"])]

    # WOE = ln(share of non-defaulters / share of defaulters) in each bin.
    # 0.5 is added to each count so an empty bin does not give an infinite value.
    df["good"] = df["n"] - df["bad"]
    tot_good = df.groupby("feature")["good"].transform("sum")
    tot_bad = df.groupby("feature")["bad"].transform("sum")
    k = df.groupby("feature")["bin"].transform("count")
    df["dist_good"] = (df["good"] + 0.5) / (tot_good + 0.5 * k)
    df["dist_bad"] = (df["bad"] + 0.5) / (tot_bad + 0.5 * k)
    df["woe"] = np.log(df["dist_good"] / df["dist_bad"])
    df["iv_part"] = (df["dist_good"] - df["dist_bad"]) * df["woe"]
    df["default_rate"] = df["bad"] / df["n"]
    df["share_pct"] = df["n"] / n * 100

    # Mutual information between the binned feature and TARGET, in nats.
    p_x = df["n"] / n
    p_y1, p_y0 = tot_bad / n, tot_good / n
    p_x1, p_x0 = df["bad"] / n, df["good"] / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(p_x1 > 0, p_x1 * np.log(p_x1 / (p_x * p_y1)), 0.0)
        t0 = np.where(p_x0 > 0, p_x0 * np.log(p_x0 / (p_x * p_y0)), 0.0)
    df["mi_part"] = t1 + t0

    # Sort: numeric bins low to high, then placeholder and missing; categories by size.
    df["order"] = np.where(df["bin"].str.startswith("B") & (df["kind"] == "numeric"), 0,
                           np.where(df["bin"] == "placeholder 365243", 1, np.where(df["bin"] == "missing", 2, 0)))
    df = df.sort_values(["feature", "order", "bin"]).drop(columns="order")
    return df.reset_index(drop=True)


def target_summary(bins: pd.DataFrame) -> pd.DataFrame:
    s = (bins.groupby(["feature", "kind"])
             .agg(iv=("iv_part", "sum"), mutual_info=("mi_part", "sum"), bins=("bin", "count"))
             .reset_index())
    s["strength"] = s["iv"].map(iv_band)
    return s


@st.cache_data(show_spinner="Computing rank correlations...")
def spearman_with_target(tbl: str) -> pd.DataFrame:
    """Spearman rank correlation of each numeric column with TARGET, on a sample."""
    prof, _ = profile_table(tbl)
    num = prof[prof["numeric"] & ~prof["column"].str.startswith("SK_ID") & (prof["column"] != "TARGET")]
    if num.empty:
        return pd.DataFrame(columns=["feature", "spearman"])
    cols = num["column"].tolist()
    s = q(f"SELECT {', '.join(ident(c) for c in cols + ['TARGET'])} FROM {ident(tbl)} "
          f"USING SAMPLE reservoir({SAMPLE_ROWS} ROWS) REPEATABLE (42)")
    for c in num.loc[num["has_365243"].fillna(False).astype(bool), "column"]:
        s.loc[s[c] == SENTINEL, c] = np.nan
    ranked = s.rank()
    sp = ranked[cols].corrwith(ranked["TARGET"])
    return pd.DataFrame({"feature": sp.index, "spearman": sp.values})


def duplicate_keys(tbl: str, cols: list[str]) -> tuple[list[str], int, int]:
    keys = [k for k in KEYS.get(tbl, []) if k in cols]
    if not keys:
        return [], 0, 0
    k = ", ".join(ident(c) for c in keys)
    d = q(f"SELECT COUNT(*) AS dup_keys, COALESCE(SUM(c), 0) AS dup_rows FROM "
          f"(SELECT {k}, COUNT(*) AS c FROM {ident(tbl)} GROUP BY {k} HAVING COUNT(*) > 1)").iloc[0]
    return keys, int(d["dup_keys"]), int(d["dup_rows"])


def sample_column(tbl: str, col: str) -> pd.DataFrame:
    return q(f"SELECT {ident(col)} FROM {ident(tbl)} WHERE {ident(col)} IS NOT NULL "
             f"USING SAMPLE reservoir({SAMPLE_ROWS} ROWS) REPEATABLE (42)")


# =========================================================================== #
# Exploration logic
# =========================================================================== #
@st.cache_resource(show_spinner="Building the applicant feature table (runs once)...")
def build_features() -> dict:
    """Join applicant data with aggregated history from the child tables.

    Child tables are aggregated to one row per SK_ID_CURR before joining, so the
    result keeps exactly one row per applicant.
    """
    con = get_con()
    tables = set(list_tables())
    if "application_train" not in tables:
        return {"ok": False}

    def cols_of(tbl):
        return set(con.execute(f"DESCRIBE {ident(tbl)}").df()["column_name"])

    app_cols = cols_of("application_train")
    derived = [(e, a, d) for e, a, need, d in DERIVED_FEATURES if set(need) <= app_cols]
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app_cols]
    if ext:
        num = " + ".join(f"COALESCE({c}, 0)" for c in ext)
        den = " + ".join(f"CAST({c} IS NOT NULL AS INTEGER)" for c in ext)
        derived.append((f"({num}) / NULLIF({den}, 0)", "EXT_SOURCE_MEAN",
                        f"Average of the available external credit scores ({', '.join(ext)})."))

    # Data dictionary rows for every engineered column.
    dictionary = [{"feature": a, "source_table": "application_train", "join_key": "none (same row)",
                   "how_joined": "Calculated on the applicant's own application row",
                   "definition": d, "sql": e} for e, a, d in derived]
    join_summary = [{"table": "application_train", "join_key": "SK_ID_CURR (primary key)",
                     "grain_before_join": "One row per applicant", "join": "Base table",
                     "aggregation": "None", "features_added": len(derived)}]

    ctes, joins, sources = [], [], {"Application (derived)": [a for _, a, _ in derived]}
    for tbl, aggs in CHILD_AGGREGATES.items():
        if tbl not in tables or "SK_ID_CURR" not in cols_of(tbl):
            continue
        tcols = cols_of(tbl)
        usable = [(e, a, d) for e, a, need, d in aggs if set(need) <= tcols]
        if not usable:
            continue
        alias = f"agg_{tbl.lower()}"
        sel = ", ".join(f"{e} AS {a}" for e, a, _ in usable)
        ctes.append(f"{alias} AS (SELECT SK_ID_CURR, {sel} FROM {ident(tbl)} GROUP BY SK_ID_CURR)")
        joins.append(f"LEFT JOIN {alias} USING (SK_ID_CURR)")
        sources[tbl] = [a for _, a, _ in usable]
        how = f"{tbl} grouped by SK_ID_CURR, then LEFT JOIN on SK_ID_CURR"
        dictionary += [{"feature": a, "source_table": tbl, "join_key": "SK_ID_CURR", "how_joined": how,
                        "definition": d, "sql": e} for e, a, d in usable]
        join_summary.append({"table": tbl, "join_key": "SK_ID_CURR", "grain_before_join": CHILD_GRAIN.get(tbl, ""),
                             "join": "LEFT JOIN (applicants with no history get missing values)",
                             "aggregation": "GROUP BY SK_ID_CURR to one row per applicant",
                             "features_added": len(usable)})

    if "bureau_balance" in tables:
        join_summary.append({"table": "bureau_balance", "join_key": "SK_ID_BUREAU (links to bureau, not applicants)",
                             "grain_before_join": "One row per month per bureau credit", "join": "Not joined",
                             "aggregation": "Not used: needs a two-step join through bureau",
                             "features_added": 0})

    derived_sql = "".join(f", {e} AS {a}" for e, a, _ in derived)
    with_sql = ("WITH " + ", ".join(ctes)) if ctes else ""
    # SELECT * with USING joins keeps one SK_ID_CURR plus every aggregate column.
    con.execute(f"CREATE OR REPLACE TABLE {FEATURE_TABLE} AS {with_sql} "
                f"SELECT *{derived_sql} FROM application_train a {' '.join(joins)}")
    n_app = con.execute("SELECT COUNT(*) FROM application_train").fetchone()[0]
    n_feat = con.execute(f"SELECT COUNT(*) FROM {FEATURE_TABLE}").fetchone()[0]

    # Share of applicants matched in each child table.
    for row in join_summary:
        src = sources.get(row["table"])
        if src:
            row["applicants_matched_pct"] = round(con.execute(
                f"SELECT AVG(CASE WHEN {src[0]} IS NOT NULL THEN 100.0 ELSE 0 END) FROM {FEATURE_TABLE}"
            ).fetchone()[0], 2)
        elif row["table"] == "application_train":
            row["applicants_matched_pct"] = 100.0
    return {"ok": True, "sources": sources, "n_app": n_app, "n_feat": n_feat,
            "dictionary": pd.DataFrame(dictionary), "join_summary": pd.DataFrame(join_summary)}


@st.cache_data(show_spinner=False)
def column_descriptions() -> dict:
    """Descriptions from HomeCredit_columns_description, keyed by (table, column)."""
    if "HomeCredit_columns_description" not in list_tables():
        return {}
    d = q('SELECT * FROM "HomeCredit_columns_description"')
    cols = {c.lower(): c for c in d.columns}
    if not {"table", "row", "description"} <= set(cols):
        return {}
    out = {}
    for t, r, desc in zip(d[cols["table"]], d[cols["row"]], d[cols["description"]]):
        out.setdefault((canonical_name(str(t)), str(r)), str(desc))
    return out


def feature_definitions(tbl: str) -> pd.DataFrame:
    """Source and definition for every column of a table, for the analysis tables."""
    desc = column_descriptions()
    base = "application_train" if tbl == FEATURE_TABLE else tbl
    cols = table_columns(tbl)["column_name"].tolist()
    rows = {c: {"feature": c, "source_table": base, "how_joined": "Original column",
                "definition": desc.get((base, c), "")} for c in cols}
    if tbl == FEATURE_TABLE:
        feat = build_features()
        for r in feat.get("dictionary", pd.DataFrame()).to_dict("records"):
            rows[r["feature"]] = {"feature": r["feature"], "source_table": r["source_table"],
                                  "how_joined": r["how_joined"], "definition": r["definition"]}
    return pd.DataFrame(rows.values())


def build_filters(schema: pd.DataFrame) -> str:
    """Sidebar filters for the exploration page. Returns a SQL WHERE clause."""
    cols = set(schema["column_name"])
    F = FEATURE_TABLE
    conds = []
    st.sidebar.header("Filter applicants")
    for col, label in [("NAME_CONTRACT_TYPE", "Contract type"), ("CODE_GENDER", "Gender"),
                       ("NAME_EDUCATION_TYPE", "Education"), ("NAME_INCOME_TYPE", "Income type"),
                       ("NAME_FAMILY_STATUS", "Family status")]:
        if col not in cols:
            continue
        opts = q(f"SELECT DISTINCT {ident(col)} AS v FROM {F} WHERE {ident(col)} IS NOT NULL ORDER BY 1")["v"].tolist()
        picked = st.sidebar.multiselect(label, opts, default=[], placeholder="All")
        if picked:
            conds.append(f"{ident(col)} IN ({', '.join(lit(v) for v in picked)})")
    for col, label in [("AGE_YEARS", "Age (years)"), ("AMT_INCOME_TOTAL", "Income"), ("AMT_CREDIT", "Credit amount")]:
        if col not in cols:
            continue
        lo, hi = q(f"SELECT quantile_cont({ident(col)}, 0.01) AS lo, quantile_cont({ident(col)}, 0.99) AS hi "
                   f"FROM {F}").iloc[0]
        if pd.isna(lo) or lo == hi:
            continue
        rng = st.sidebar.slider(label, float(lo), float(hi), (float(lo), float(hi)))
        # Only filter if moved, so the extreme 1% at each end stays in by default.
        if rng[0] > lo:
            conds.append(f"{ident(col)} >= {rng[0]!r}")
        if rng[1] < hi:
            conds.append(f"{ident(col)} <= {rng[1]!r}")
    return " AND ".join(conds) if conds else "TRUE"


def dim_sql(col: str, numeric: bool, bins: int) -> tuple[str, str]:
    """SQL expression and filter that turn a column into a segment label."""
    if numeric:
        return (f"'Q' || LPAD(CAST(NTILE({bins}) OVER (ORDER BY {ident(col)}) AS VARCHAR), 2, '0')",
                f"{ident(col)} IS NOT NULL")
    return f"COALESCE(CAST({ident(col)} AS VARCHAR), '<missing>')", "TRUE"


def segment_table(base: str, col: str, numeric: bool, bins: int, base_rate: float) -> pd.DataFrame:
    """Default rate by segment. `base` is a CTE named f holding the filtered applicants."""
    if numeric:
        seg = q(f"{base}, b AS (SELECT {ident(col)} AS x, TARGET, NTILE({bins}) OVER (ORDER BY {ident(col)}) AS bin "
                f"FROM f WHERE {ident(col)} IS NOT NULL) "
                f"SELECT bin, MIN(x) AS lo, MAX(x) AS hi, COUNT(*) AS n, AVG(TARGET) AS default_rate "
                f"FROM b GROUP BY bin ORDER BY bin")
        seg["segment"] = [f"{int(b):02d}: {lo:,.3g} to {hi:,.3g}" for b, lo, hi in zip(seg["bin"], seg["lo"], seg["hi"])]
        miss = q(f"{base} SELECT COUNT(*) AS n, AVG(TARGET) AS default_rate FROM f WHERE {ident(col)} IS NULL")
        if int(miss["n"][0]) > 0:
            seg = pd.concat([seg, miss.assign(segment="missing")], ignore_index=True)
        seg = seg[["segment", "n", "default_rate"]]
    else:
        seg = q(f"{base} SELECT COALESCE(CAST({ident(col)} AS VARCHAR), '<missing>') AS segment, "
                f"COUNT(*) AS n, AVG(TARGET) AS default_rate FROM f GROUP BY 1 ORDER BY n DESC")
    total = seg["n"].sum()
    seg["share_pct"] = seg["n"] / total * 100 if total else 0
    seg["lift_vs_avg"] = seg["default_rate"] / base_rate if base_rate else None
    return seg


def segment_chart(seg: pd.DataFrame, base_rate: float, title: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=seg["segment"], y=seg["n"], name="Applicants", opacity=0.35, secondary_y=True)
    fig.add_scatter(x=seg["segment"], y=seg["default_rate"], name="Default rate", mode="lines+markers",
                    secondary_y=False)
    fig.add_hline(y=base_rate, line_dash="dash", annotation_text="Average")
    fig.update_yaxes(title_text="Default rate", tickformat=".1%", secondary_y=False)
    fig.update_yaxes(title_text="Applicants", secondary_y=True, showgrid=False)
    fig.update_layout(title=title, height=430, legend=dict(orientation="h", y=1.12))
    return fig


# =========================================================================== #
# Page 1: Data profiling
# =========================================================================== #
def profiling_page():
    st.title("Data profiling")
    feat_info = build_features()        # creates app_features so it can be profiled here too
    tables = list_tables()
    with st.sidebar:
        st.header("Dataset")
        default = tables.index("application_train") if "application_train" in tables else 0
        tbl = st.selectbox("Table", tables, index=default)
        if st.button("Clear cache"):
            st.cache_data.clear()
            st.rerun()
        st.caption("application_train is the primary, one-row-per-applicant table. "
                   f"{FEATURE_TABLE} is application_train plus features joined from the other tables. "
                   "TARGET = 1 means the client had payment difficulties.")

    if tbl == FEATURE_TABLE and feat_info.get("ok"):
        with st.expander(f"How {FEATURE_TABLE} is built: join keys and feature definitions", expanded=True):
            st.markdown(
                f"**{FEATURE_TABLE}** starts from `application_train` (one row per applicant, key `SK_ID_CURR`). "
                "Each history table is first **grouped by `SK_ID_CURR`** to one row per applicant, then "
                "**LEFT JOINed on `SK_ID_CURR`**, so every applicant is kept and those without history get "
                f"missing values. Row check: {feat_info['n_feat']:,} rows vs {feat_info['n_app']:,} applicants.")
            st.dataframe(feat_info["join_summary"], width="stretch", hide_index=True)
            st.markdown("**Feature dictionary**")
            st.dataframe(feat_info["dictionary"], width="stretch", hide_index=True,
                         column_config={"definition": st.column_config.TextColumn(width="large"),
                                        "sql": st.column_config.TextColumn(width="medium")})
            st.download_button("Download feature dictionary (CSV)", feat_info["dictionary"].to_csv(index=False),
                               f"{FEATURE_TABLE}_dictionary.csv", "text/csv")

    prof, n_rows = profile_table(tbl)
    cols = prof["column"].tolist()
    has_target = "TARGET" in cols
    T = ident(tbl)
    base_rate = float(q(f"SELECT AVG(TARGET) AS r FROM {T}")["r"][0]) if has_target else None

    tab_over, tab_miss, tab_num, tab_cat, tab_anom, tab_target = st.tabs(
        ["Overview", "Missing values", "Numeric and outliers", "Categorical", "Anomalies", "Target"]
    )

    # --- Overview ---------------------------------------------------------- #
    with tab_over:
        keys, dup_keys, dup_rows = duplicate_keys(tbl, cols)
        total_cells = n_rows * len(cols)
        c = st.columns(6)
        c[0].metric("Rows", f"{n_rows:,}")
        c[1].metric("Columns", len(cols))
        c[2].metric("Numeric / text", f"{int(prof['numeric'].sum())} / {int((~prof['numeric']).sum())}")
        c[3].metric("Missing cells", f"{prof['missing'].sum() / total_cells:.1%}" if total_cells else "0%")
        c[4].metric(f"Columns > {HIGH_MISSING_PCT}% missing", int((prof["missing_pct"] > HIGH_MISSING_PCT).sum()))
        c[5].metric("Duplicate keys", f"{dup_keys:,}" if keys else "n/a")
        if has_target:
            st.info(f"Default rate (TARGET = 1): **{base_rate:.2%}**. Segments are compared with this baseline.")
        if keys:
            st.caption(f"Key checked: {', '.join(keys)}. Rows sharing a duplicated key: {dup_rows:,}.")
        const = prof.loc[prof["distinct"] <= 1, "column"].tolist()
        if const:
            st.warning(f"Constant columns (one value or empty), candidates to drop: {', '.join(const)}")
        sentinel_cols = prof.loc[prof["has_365243"].fillna(False).astype(bool), "column"].tolist()
        if sentinel_cols:
            st.warning(f"Columns containing the 365243 placeholder: {', '.join(sentinel_cols)}")

        st.subheader("Column profile")
        show = ["column", "type", "missing_pct", "distinct", "min", "median", "mean", "max", "outlier_pct"]
        st.dataframe(prof[[c for c in show if c in prof.columns]], width="stretch", hide_index=True, height=420)
        st.download_button("Download profile (CSV)", prof.to_csv(index=False), f"{tbl}_profile.csv", "text/csv")

    # --- Missing values ---------------------------------------------------- #
    with tab_miss:
        miss = prof[prof["missing"] > 0].sort_values("missing_pct", ascending=False)
        if miss.empty:
            st.success("No missing values in this table.")
        else:
            top = st.slider("Columns to show", 1, len(miss), min(40, len(miss)))
            fig = px.bar(miss.head(top).iloc[::-1], x="missing_pct", y="column", orientation="h",
                         labels={"missing_pct": "Missing (%)", "column": ""},
                         height=max(350, 18 * min(top, len(miss))))
            fig.add_vline(x=HIGH_MISSING_PCT, line_dash="dash")
            st.plotly_chart(fig, width="stretch")

            # Columns that are missing together usually come from one optional form section.
            rows = []
            for label, pattern in COLUMN_GROUPS.items():
                g = [c for c in cols if re.search(pattern, c)]
                if not g:
                    continue
                all_null = " AND ".join(f"{ident(c)} IS NULL" for c in g)
                any_null = " OR ".join(f"{ident(c)} IS NULL" for c in g)
                extra = (f", AVG(CASE WHEN {all_null} THEN TARGET END) AS rate_all_missing, "
                         f"AVG(CASE WHEN NOT ({any_null}) THEN TARGET END) AS rate_complete") if has_target else ""
                r = q(f"SELECT AVG(CASE WHEN {all_null} THEN 1 ELSE 0 END) * 100 AS pct_all_missing, "
                      f"AVG(CASE WHEN {any_null} THEN 1 ELSE 0 END) * 100 AS pct_any_missing{extra} FROM {T}").iloc[0]
                rows.append({"column group": label, "columns": len(g), **r.to_dict()})
            if rows:
                st.subheader("Missing-value patterns by column group")
                st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)

            if has_target:
                st.subheader("Does missingness predict default?")
                check = miss.head(30)["column"].tolist()
                agg = ", ".join(
                    f'AVG(CASE WHEN {ident(c)} IS NULL THEN TARGET END) AS "m_{i}", '
                    f'AVG(CASE WHEN {ident(c)} IS NOT NULL THEN TARGET END) AS "p_{i}"'
                    for i, c in enumerate(check)
                )
                r = q(f"SELECT {agg} FROM {T}").iloc[0]
                mt = pd.DataFrame({
                    "column": check,
                    "missing_pct": miss.head(30)["missing_pct"].values,
                    "default_rate_if_missing": [r[f"m_{i}"] for i in range(len(check))],
                    "default_rate_if_present": [r[f"p_{i}"] for i in range(len(check))],
                })
                mt["lift"] = mt["default_rate_if_missing"] / mt["default_rate_if_present"]
                st.dataframe(mt.sort_values("lift", ascending=False).round(4), width="stretch", hide_index=True)
                st.caption("Lift above 1 means applicants with the field missing default more often. "
                           "Consider a missing flag as a model feature rather than only imputing.")

    # --- Numeric and outliers ---------------------------------------------- #
    with tab_num:
        num = prof[prof["numeric"] & ~prof["column"].str.startswith("SK_ID")]
        if num.empty:
            st.info("No numeric columns in this table.")
        else:
            st.subheader("Outliers by column (IQR rule)")
            st.dataframe(
                num.sort_values("outlier_pct", ascending=False)[
                    ["column", "iqr_outliers", "outlier_pct", "min", "p01", "q25", "median", "q75", "p99", "max",
                     "has_365243"]],
                width="stretch", hide_index=True, height=300)

            st.subheader("Inspect a column")
            col = st.selectbox("Numeric column", num["column"].tolist())
            row = num.set_index("column").loc[col]
            c = st.columns(5)
            c[0].metric("Missing", f"{row['missing_pct']:.1f}%")
            c[1].metric("Median", f"{row['median']:,.2f}" if pd.notna(row["median"]) else "n/a")
            c[2].metric("Min", f"{row['min']:,.2f}" if pd.notna(row["min"]) else "n/a")
            c[3].metric("Max", f"{row['max']:,.2f}" if pd.notna(row["max"]) else "n/a")
            c[4].metric("IQR outliers", f"{row['outlier_pct']:.1f}%" if pd.notna(row["outlier_pct"]) else "n/a")

            o = st.columns(4)
            drop_sentinel = o[0].checkbox("Exclude 365243 placeholder", value=bool(row["has_365243"]))
            clip = o[1].checkbox("Clip to 1st-99th percentile")
            log_y = o[2].checkbox("Log scale counts")
            to_years = o[3].checkbox("Show DAYS_* in years", value=col.startswith("DAYS_"))

            s = sample_column(tbl, col).copy()
            if drop_sentinel:
                s = s[s[col] != SENTINEL]
            if clip and pd.notna(row["p01"]):
                s = s[s[col].between(row["p01"], row["p99"])]
            if to_years and col.startswith("DAYS_"):
                s[col] = -s[col] / 365.25
            st.caption(f"Charts use a random sample of up to {SAMPLE_ROWS:,} non-missing rows.")
            left, right = st.columns([2, 1])
            left.plotly_chart(px.histogram(s, x=col, nbins=60, log_y=log_y), width="stretch")
            right.plotly_chart(px.box(s, y=col, points="outliers"), width="stretch")

    # --- Categorical ------------------------------------------------------- #
    with tab_cat:
        cat = prof[~prof["numeric"]]
        if cat.empty:
            st.info("No text columns in this table.")
        else:
            st.dataframe(cat[["column", "distinct", "missing_pct"]].sort_values("distinct", ascending=False),
                         width="stretch", hide_index=True, height=250)
            col = st.selectbox("Categorical column", cat["column"].tolist())
            extra = ", AVG(TARGET) AS default_rate" if has_target else ""
            vc = q(f"SELECT COALESCE(CAST({ident(col)} AS VARCHAR), '<missing>') AS value, COUNT(*) AS n{extra} "
                   f"FROM {T} GROUP BY 1 ORDER BY n DESC")
            vc["share_pct"] = (vc["n"] / n_rows * 100).round(2)
            vc["flag"] = ""
            vc.loc[vc["share_pct"] < RARE_CATEGORY_PCT, "flag"] = "rare"
            vc.loc[vc["value"].isin(["XNA", "XAP", "Unknown", "<missing>"]), "flag"] = "placeholder or missing"
            st.plotly_chart(px.bar(vc.head(30), x="value", y="share_pct", hover_data=vc.columns.tolist(),
                                   labels={"share_pct": "Share of rows (%)", "value": ""}), width="stretch")
            if has_target:
                vc["lift_vs_base"] = (vc["default_rate"] / base_rate).round(2)
            st.dataframe(vc, width="stretch", hide_index=True)

    # --- Anomalies --------------------------------------------------------- #
    with tab_anom:
        rules = ANOMALY_RULES.get(tbl, [])
        if not rules:
            st.info("No rules defined for this table yet. Add them to ANOMALY_RULES.")
        else:
            results = []
            for name, kind, cond in rules:
                cond_sql = cond.format(t=T)
                extra = f", AVG(CASE WHEN {cond_sql} THEN TARGET END) AS default_rate" if has_target else ""
                try:
                    r = q(f"SELECT SUM(CASE WHEN {cond_sql} THEN 1 ELSE 0 END) AS rows_flagged{extra} FROM {T}").iloc[0]
                    flagged = int(r["rows_flagged"] or 0)
                    rec = {"check": name, "type": kind, "rows_flagged": flagged,
                           "pct_rows": round(flagged / n_rows * 100, 3) if n_rows else 0.0}
                    if has_target:
                        rec["default_rate"] = r["default_rate"]
                        rec["lift_vs_base"] = (r["default_rate"] / base_rate) if pd.notna(r["default_rate"]) else None
                except duckdb.Error:
                    rec = {"check": name, "type": kind, "rows_flagged": None, "pct_rows": None,
                           "note": "skipped: column not in table"}
                rec["condition"] = cond_sql
                results.append(rec)
            res = pd.DataFrame(results)
            st.dataframe(res.round(4), width="stretch", hide_index=True)
            st.caption("Data error: fix or exclude. Placeholder: replace with missing and add a flag. "
                       "Risk signal: real behaviour, keep it as a model feature.")

            valid = res.dropna(subset=["rows_flagged"])
            valid = valid[valid["rows_flagged"] > 0]
            if not valid.empty:
                pick = st.selectbox("Show sample rows for", valid["check"].tolist())
                cond_sql = valid.set_index("check").loc[pick, "condition"]
                st.dataframe(q(f"SELECT * FROM {T} WHERE {cond_sql} LIMIT 50"), width="stretch")

    # --- Target ------------------------------------------------------------ #
    with tab_target:
        if not has_target:
            st.info("TARGET is only in application_train. Select that table to analyse default drivers.")
        else:
            counts = q(f"SELECT TARGET, COUNT(*) AS n FROM {T} GROUP BY 1 ORDER BY 1")
            c = st.columns(3)
            c[0].metric("Default rate", f"{base_rate:.2%}")
            c[1].metric("Defaults", f"{int(counts.loc[counts['TARGET'] == 1, 'n'].sum()):,}")
            c[2].metric("Non-defaults", f"{int(counts.loc[counts['TARGET'] == 0, 'n'].sum()):,}")
            st.caption("The classes are imbalanced, so judge models on AUC, precision and recall, not accuracy.")

            num_cols = prof.loc[prof["numeric"] & ~prof["column"].isin(["TARGET"])
                                & ~prof["column"].str.startswith("SK_ID"), "column"].tolist()
            if num_cols:
                st.subheader("Strongest linear relationships with TARGET")
                agg = ", ".join(f'CORR({ident(c)}, TARGET) AS "c_{i}"' for i, c in enumerate(num_cols))
                r = q(f"SELECT {agg} FROM {T}").iloc[0]
                corr = pd.DataFrame({"column": num_cols, "corr": [r[f"c_{i}"] for i in range(len(num_cols))]}).dropna()
                corr["abs"] = corr["corr"].abs()
                top = corr.sort_values("abs", ascending=False).head(20).iloc[::-1]
                st.plotly_chart(px.bar(top, x="corr", y="column", orientation="h", height=500,
                                       labels={"corr": "Correlation with TARGET", "column": ""}), width="stretch")
                st.caption("Linear (Pearson) correlation only catches straight-line relationships. "
                           "The views below also catch curved, threshold and categorical effects.")

            bins = target_bins(tbl)
            if not bins.empty:
                summ = (target_summary(bins)
                        .merge(spearman_with_target(tbl), on="feature", how="left")
                        .merge(feature_definitions(tbl), on="feature", how="left"))
                hover_def = {"source_table": True, "definition": True}

                # --- Non-linear relationships ------------------------------ #
                st.subheader("Non-linear relationships with TARGET")
                measure = st.radio("Measure", ["Mutual information (any shape)",
                                               "Spearman rank correlation (monotonic)"],
                                   horizontal=True, key="nl_measure")
                if measure.startswith("Mutual"):
                    top = summ.nlargest(20, "mutual_info").iloc[::-1]
                    fig = px.bar(top, x="mutual_info", y="feature", orientation="h", height=520,
                                 hover_data={"spearman": ":.3f", "iv": ":.3f", "kind": True, **hover_def},
                                 labels={"mutual_info": "Mutual information with TARGET (nats)", "feature": ""})
                    note = ("Mutual information measures how much knowing a feature's band reduces uncertainty "
                            "about default, whatever the shape of the relationship. It covers categorical "
                            "fields too. Higher means more informative; 0 means no relationship.")
                else:
                    sp = summ.dropna(subset=["spearman"]).assign(abs_sp=lambda d: d["spearman"].abs())
                    top = sp.nlargest(20, "abs_sp").iloc[::-1]
                    fig = px.bar(top, x="spearman", y="feature", orientation="h", height=520,
                                 hover_data={"mutual_info": ":.4f", "iv": ":.3f", **hover_def},
                                 labels={"spearman": "Spearman rank correlation with TARGET", "feature": ""})
                    note = ("Spearman correlation works on ranks, so it catches any steadily rising or falling "
                            "relationship, curved or not. Numeric fields only; the 365243 placeholder is excluded.")
                st.plotly_chart(fig, width="stretch")
                st.caption(note)

                # --- Information Value ------------------------------------- #
                st.subheader("Information Value (IV)")
                top = summ.nlargest(25, "iv").iloc[::-1]
                fig = px.bar(top, x="iv", y="feature", color="strength", orientation="h", height=620,
                             color_discrete_map=IV_COLORS,
                             category_orders={"strength": [b for _, b in IV_BANDS]},
                             hover_data={"mutual_info": ":.4f", "spearman": ":.3f", "bins": True, **hover_def},
                             labels={"iv": "Information Value", "feature": "", "strength": "Predictive strength"})
                for x in (0.02, 0.1, 0.3, 0.5):
                    fig.add_vline(x=x, line_dash="dot", line_color="grey")
                st.plotly_chart(fig, width="stretch")
                st.caption("IV sums how differently defaulters and non-defaulters spread across a feature's bins. "
                           "Rule of thumb: below 0.02 not useful, 0.02-0.1 weak, 0.1-0.3 medium, 0.3-0.5 strong, "
                           "above 0.5 suspiciously strong, so check it is not leaking the outcome.")
                with st.expander("All features: IV, mutual information, Spearman and definitions", expanded=False):
                    table = summ.sort_values("iv", ascending=False)[
                        ["feature", "source_table", "how_joined", "definition", "kind", "iv", "strength",
                         "mutual_info", "spearman", "bins"]]
                    st.dataframe(table.round(4), width="stretch", hide_index=True,
                                 column_config={"definition": st.column_config.TextColumn(width="large")})
                    st.download_button("Download (CSV)", table.to_csv(index=False), f"{tbl}_iv_summary.csv",
                                       "text/csv")

                # --- Weight of Evidence ------------------------------------ #
                st.subheader("Weight of Evidence (WOE) by bin")
                feat = st.selectbox("Feature", summ.sort_values("iv", ascending=False)["feature"].tolist(),
                                    key="woe_feat")
                b = bins[bins["feature"] == feat].copy()
                info = summ.set_index("feature").loc[feat]
                src = info.get("source_table")
                if isinstance(src, str):
                    definition = info.get("definition") if isinstance(info.get("definition"), str) else ""
                    st.caption(f"**Source:** {src}. **Join:** {info.get('how_joined', '')}. "
                               f"**Definition:** {definition or 'no description available'}")
                if info["kind"] == "categorical":
                    b = b.sort_values("woe")
                c = st.columns(3)
                c[0].metric("Information Value", f"{info['iv']:.3f}", info["strength"], delta_color="off")
                c[1].metric("Mutual information", f"{info['mutual_info']:.4f}")
                c[2].metric("Bins", int(info["bins"]))
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_bar(x=b["label"], y=b["woe"], name="WOE",
                            marker_color=["#2ca02c" if w >= 0 else "#d62728" for w in b["woe"]])
                fig.add_scatter(x=b["label"], y=b["default_rate"], name="Default rate", mode="lines+markers",
                                line=dict(color="#555555"), secondary_y=True)
                fig.add_hline(y=0, line_color="grey")
                fig.update_yaxes(title_text="Weight of Evidence", secondary_y=False)
                fig.update_yaxes(title_text="Default rate", tickformat=".1%", secondary_y=True, showgrid=False)
                fig.update_layout(height=440, legend=dict(orientation="h", y=1.12), xaxis_title=feat)
                st.plotly_chart(fig, width="stretch")
                st.caption("WOE = ln(share of non-defaulters in the bin / share of defaulters in the bin). "
                           "Positive (green) bins are safer than average, negative (red) bins riskier. "
                           "A smooth trend across numeric bins suggests a stable, explainable feature for a "
                           "scorecard; jagged WOE suggests merging bins.")
                st.dataframe(
                    b[["label", "n", "share_pct", "bad", "default_rate", "woe", "iv_part"]]
                    .rename(columns={"label": "bin", "bad": "defaults", "iv_part": "iv_contribution"}).round(4),
                    width="stretch", hide_index=True)

            if num_cols:
# =========================================================================== #
                st.subheader("Default rate by decile: business view")
                # Headline wording per feature. Add your own; others get an automatic headline.
                # (headline, side where risk should be highest). A preset is only used when the data agrees.
                INSIGHT_ACTIONS = {
                    "EXT_SOURCE_MEAN": ("Use external credit scores as an early warning and fast-track system", "low"),
                    "EXT_SOURCE_1": ("Use external credit scores as an early warning and fast-track system", "low"),
                    "EXT_SOURCE_2": ("Use external credit scores as an early warning and fast-track system", "low"),
                    "EXT_SOURCE_3": ("Use external credit scores as an early warning and fast-track system", "low"),
                    "AGE_YEARS": ("Younger applicants need closer affordability checks", "low"),
                    "DAYS_BIRTH": ("Younger applicants need closer affordability checks", "high"),
                    "ANNUITY_INCOME_RATIO": ("Cap repayments as a share of income", "high"),
                    "INST_LATE_RATE": ("Past late payments are a strong warning sign", "high"),
                    "PREV_REFUSED_RATE": ("Previously refused applicants carry more risk", "high"),
                }
                ranked = corr.sort_values("abs", ascending=False)["column"].tolist()
                default_feat = ranked.index("EXT_SOURCE_MEAN") if "EXT_SOURCE_MEAN" in ranked else 0
                col = st.selectbox("Feature", ranked, index=default_feat, key="dec_feat")
                sentinel = bool(prof.set_index("column").loc[col, "has_365243"])
                excl = f" AND {ident(col)} <> {SENTINEL}" if sentinel else ""
                dec = q(f"WITH b AS (SELECT {ident(col)} AS x, TARGET, NTILE(10) OVER (ORDER BY {ident(col)}) AS decile "
                        f"FROM {T} WHERE {ident(col)} IS NOT NULL{excl}) "
                        f"SELECT decile, MIN(x) AS from_value, MAX(x) AS to_value, COUNT(*) AS n, "
                        f"SUM(TARGET) AS defaults, AVG(TARGET) AS default_rate FROM b GROUP BY decile ORDER BY decile")
                miss = q(f"SELECT COUNT(*) AS n, SUM(TARGET) AS defaults, AVG(TARGET) AS default_rate FROM {T} "
                         f"WHERE {ident(col)} IS NULL" + (f" OR {ident(col)} = {SENTINEL}" if sentinel else "")).iloc[0]

                if len(dec) >= 2:
                    # Steady trend across deciles: compare the two ends. Otherwise use the highest and lowest deciles.
                    rho = dec["decile"].corr(dec["default_rate"], method="spearman")
                    monotone = pd.notna(rho) and abs(rho) >= 0.7
                    if monotone:
                        ends = (dec.iloc[0], dec.iloc[-1])
                        risky, safe = ends if rho < 0 else ends[::-1]
                    else:
                        risky = dec.loc[dec["default_rate"].idxmax()]
                        safe = dec.loc[dec["default_rate"].idxmin()]
                    ratio = risky["default_rate"] / safe["default_rate"] if safe["default_rate"] > 0 else float("nan")
                    ratio_txt = f"{ratio:.1f}x" if pd.notna(ratio) else "far above"
                    # Two-proportion z-test between the two groups; z >= 3 guards against picking noise.
                    pool = (risky["defaults"] + safe["defaults"]) / (risky["n"] + safe["n"])
                    se = np.sqrt(pool * (1 - pool) * (1 / risky["n"] + 1 / safe["n"])) if 0 < pool < 1 else 0
                    z = (risky["default_rate"] - safe["default_rate"]) / se if se else 0.0
                    strong = pd.notna(ratio) and ratio >= 1.3 and z >= 3
                    share_defaults = (dec.nlargest(2, "default_rate")["defaults"].sum() / dec["defaults"].sum()
                                      if dec["defaults"].sum() else 0)
                    first, last = int(dec["decile"].iloc[0]), int(dec["decile"].iloc[-1])
                    rng = lambda r: f"{r['from_value']:,.3g} to {r['to_value']:,.3g}"
                    noun = "-scoring" if col.startswith("EXT_SOURCE") else ""
                    risky_side = "low" if int(risky["decile"]) <= (first + last) / 2 else "high"

                    if not strong:
                        headline = f"{col}: no strong link to default in this data"
                    else:
                        preset = INSIGHT_ACTIONS.get(col)
                        if preset and preset[1] == risky_side:
                            headline = f"{col}: {preset[0]}"
                        elif monotone:
                            headline = f"{col}: higher values signal {'lower' if rho < 0 else 'higher'} risk"
                        else:
                            headline = f"{col}: risk peaks at {rng(risky)}"

                    if int(risky["decile"]) == first and int(safe["decile"]) == last:
                        detail = (f"Lowest{noun} 10% of applicants default at {risky['default_rate']:.1%}, "
                                  f"{ratio_txt} the rate of the top 10% ({safe['default_rate']:.1%}).")
                    elif int(risky["decile"]) == last and int(safe["decile"]) == first:
                        detail = (f"Highest{noun} 10% of applicants default at {risky['default_rate']:.1%}, "
                                  f"{ratio_txt} the rate of the bottom 10% ({safe['default_rate']:.1%}).")
                    else:
                        detail = (f"The riskiest 10% ({col} {rng(risky)}) default at {risky['default_rate']:.1%}, "
                                  f"{ratio_txt} the safest 10% ({col} {rng(safe)}, {safe['default_rate']:.1%}).")

                    with st.container(border=True):
                        st.markdown(f"#### {headline}")
                        st.markdown(detail)
                        c = st.columns(4)
                        c[0].metric("Riskiest 10%", f"{risky['default_rate']:.1%}",
                                    f"{(risky['default_rate'] - base_rate) * 100:+.1f} pts vs average", delta_color="inverse")
                        c[1].metric("Safest 10%", f"{safe['default_rate']:.1%}",
                                    f"{(safe['default_rate'] - base_rate) * 100:+.1f} pts vs average", delta_color="inverse")
                        c[2].metric("Risk ratio", ratio_txt, "riskiest vs safest", delta_color="off")
                        c[3].metric("Defaults in riskiest 20%", f"{share_defaults:.0%}", "of all defaults", delta_color="off")
                        if strong:
                            st.markdown(f"**Suggested use:** fast-track applicants with {col} {rng(safe)} "
                                        f"(default rate {safe['default_rate']:.1%}) and route those with {col} "
                                        f"{rng(risky)} ({risky['default_rate']:.1%}) to manual review.")
                        else:
                            st.markdown(f"**Suggested use:** the gap between the riskiest and safest groups is small "
                                        f"(under 1.3x) or not statistically clear (z = {z:.1f}, below 3), so it could be "
                                        f"chance. {col} is not reliable on its own for decisions, but may still help "
                                        "a model alongside other features.")

                    # Chart: bars red above the average, green below, labelled with the rate.
                    plot = dec.copy()
                    plot["label"] = [f"{int(d)}<br>{lo:,.3g} to {hi:,.3g}" for d, lo, hi in
                                     zip(plot["decile"], plot["from_value"], plot["to_value"])]
                    if int(miss["n"] or 0) > 0:
                        plot = pd.concat([plot, pd.DataFrame([{
                            "label": "Missing" + (" / 365243" if sentinel else ""), "n": miss["n"],
                            "defaults": miss["defaults"], "default_rate": miss["default_rate"]}])], ignore_index=True)
                    colors = ["#d73027" if r > base_rate else "#1a9850" for r in plot["default_rate"]]
                    if int(miss["n"] or 0) > 0:
                        colors[-1] = "#999999"
                    fig = go.Figure(go.Bar(
                        x=plot["label"], y=plot["default_rate"], marker_color=colors,
                        text=[f"{r:.1%}" for r in plot["default_rate"]], textposition="outside",
                        customdata=plot["n"],
                        hovertemplate="%{x}<br>Default rate %{y:.2%}<br>Applicants %{customdata:,}<extra></extra>"))
                    fig.add_hline(y=base_rate, line_dash="dash", line_color="#555555",
                                  annotation_text=f"Portfolio average {base_rate:.1%}", annotation_position="top right")
                    fig.update_layout(
                        title={"text": f"<b>{headline}</b><br><sup>{detail}</sup>", "x": 0, "xanchor": "left"},
                        height=480, margin=dict(t=90, l=10, r=10, b=10), showlegend=False,
                        xaxis_title=f"{col} decile (1 = lowest values, 10 = highest; value range shown)",
                        yaxis_title="Default rate", yaxis_tickformat=".0%",
                        yaxis_range=[0, float(plot["default_rate"].max()) * 1.18])
                    st.plotly_chart(fig, width="stretch", key="dec_chart")
                    st.caption("Red bars default more often than the portfolio average, green bars less. "
                               "Each decile holds 10% of applicants with a value. The grey bar shows applicants "
                               "with no value, which can be a risk signal on its own.")
                    with st.expander("Decile table"):
                        st.dataframe(dec.round(4), width="stretch", hide_index=True)

# Business-friendly bands. Edit the edges to change the groups.
AGE_EDGES = [20, 27, 34, 41, 48, 55, 62, 69, 76]                 # years
BURDEN_EDGES = [0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, float("inf")]      # annuity / income


def _band_case(col: str, edges: list, label_fn) -> tuple[str, list[dict]]:
    """SQL CASE that puts `col` into bands [edges[i], edges[i+1]) and returns band labels in order."""
    whens, bands = [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        label = label_fn(lo, hi, i == len(edges) - 2)
        cond = f"{ident(col)} >= {lo!r}" + ("" if hi == float("inf") else f" AND {ident(col)} < {hi!r}")
        whens.append(f"WHEN {cond} THEN {i}")
        bands.append({"order": i, "label": label, "from": lo, "to": hi})
    return f"CASE {' '.join(whens)} END", bands


def _age_label(lo, hi, last):
    return f"{int(lo)}+ yrs" if last and hi >= 100 else f"{int(lo)} to {int(hi) - 1} yrs"


def _burden_label(lo, hi, last):
    return f"{lo:.0%}+ of income" if hi == float("inf") else f"{lo:.0%} to {hi:.0%}"


def age_burden_heatmap(base: str, base_rate: float) -> None:
    """Default rate by age group (rows) and payment burden (columns).

    `base` is the exploration page's CTE ("WITH f AS (...)") so sidebar filters apply.
    """
    st.subheader("Default rate by age and payment burden")
    cols = set(q(f"DESCRIBE {FEATURE_TABLE}")["column_name"])
    if not {"AGE_YEARS", "ANNUITY_INCOME_RATIO", "TARGET"} <= cols:
        st.info("AGE_YEARS and ANNUITY_INCOME_RATIO are needed. Check DERIVED_FEATURES in app.py.")
        return

    age_sql, age_bands = _band_case("AGE_YEARS", AGE_EDGES, _age_label)
    bur_sql, bur_bands = _band_case("ANNUITY_INCOME_RATIO", BURDEN_EDGES, _burden_label)
    min_n = st.number_input("Hide cells with fewer applicants than", 1, 10_000, 100, step=50, key="ab_min")

    cells = q(f"{base}, b AS (SELECT {age_sql} AS age_band, {bur_sql} AS burden_band, TARGET FROM f "
              f"WHERE AGE_YEARS IS NOT NULL AND ANNUITY_INCOME_RATIO IS NOT NULL) "
              f"SELECT age_band, burden_band, COUNT(*) AS n, AVG(TARGET) AS default_rate "
              f"FROM b WHERE age_band IS NOT NULL AND burden_band IS NOT NULL GROUP BY 1, 2")
    if cells.empty:
        st.info("No applicants match the current filters.")
        return

    age_lab = {b["order"]: b["label"] for b in age_bands}
    bur_lab = {b["order"]: b["label"] for b in bur_bands}
    rates = (cells.pivot(index="age_band", columns="burden_band", values="default_rate")
                  .reindex(index=range(len(age_bands)), columns=range(len(bur_bands))))
    counts = (cells.pivot(index="age_band", columns="burden_band", values="n")
                   .reindex(index=range(len(age_bands)), columns=range(len(bur_bands))).fillna(0))
    shown = rates.where(counts >= min_n)

    text = [[(f"{r:.1%}<br>n={int(n):,}" if pd.notna(r) else (f"n={int(n):,}" if n else ""))
             for r, n in zip(rrow, nrow)] for rrow, nrow in zip(shown.to_numpy(), counts.to_numpy())]
    zmax = float(max(shown.max().max(), base_rate * 2)) if shown.notna().any().any() else base_rate * 2

    fig = go.Figure(go.Heatmap(
        z=shown.to_numpy(), x=[bur_lab[c] for c in shown.columns], y=[age_lab[i] for i in shown.index],
        text=text, texttemplate="%{text}", textfont={"size": 11},
        colorscale=[[0, "#1a9850"], [0.5, "#ffffbf"], [1, "#d73027"]],   # green -> yellow -> red
        zmin=0, zmid=base_rate, zmax=zmax,
        colorbar={"title": "Default rate", "tickformat": ".0%"},
        customdata=counts.to_numpy(),
        hovertemplate="Age %{y}<br>Annuity / income %{x}<br>Default rate %{z:.2%}<br>"
                      "Applicants %{customdata:,}<extra></extra>",
        xgap=2, ygap=2,
    ))
    fig.update_layout(height=120 + 46 * len(age_bands), margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Loan annuity as a share of income (payment burden)",
                      yaxis_title="Age group")
    fig.update_yaxes(autorange="reversed")          # youngest at the top
    fig.update_xaxes(side="top")
    st.plotly_chart(fig, width="stretch", key="age_burden_heatmap")
    st.caption(f"Colours are centred on the portfolio average of {base_rate:.2%} (yellow): red cells default more "
               f"often than average, green cells less. Blank cells have fewer than {min_n:,} applicants.")

    # Headline insight: the riskiest and safest cells with enough applicants.
    ok = cells[cells["n"] >= min_n].copy()
    if len(ok):
        ok["age"] = ok["age_band"].map(age_lab)
        ok["burden"] = ok["burden_band"].map(bur_lab)
        hi, lo = ok.loc[ok["default_rate"].idxmax()], ok.loc[ok["default_rate"].idxmin()]
        st.markdown(
            f"**Highest risk:** applicants aged **{hi['age']}** with a payment burden of **{hi['burden']}** "
            f"default at **{hi['default_rate']:.1%}**, {hi['default_rate'] / base_rate:.1f}x the average "
            f"({int(hi['n']):,} applicants).  \n"
            f"**Lowest risk:** aged **{lo['age']}** with **{lo['burden']}** default at "
            f"**{lo['default_rate']:.1%}** ({int(lo['n']):,} applicants).")

    # Legend: exact from/to values for every band, with totals.
    age_tot = cells.groupby("age_band").apply(
        lambda d: pd.Series({"applicants": d["n"].sum(), "default_rate": (d["n"] * d["default_rate"]).sum() / d["n"].sum()}),
        include_groups=False)
    bur_tot = cells.groupby("burden_band").apply(
        lambda d: pd.Series({"applicants": d["n"].sum(), "default_rate": (d["n"] * d["default_rate"]).sum() / d["n"].sum()}),
        include_groups=False)
    age_leg = pd.DataFrame(age_bands).set_index("order").join(age_tot)
    age_leg["to"] = age_leg["to"].map(lambda v: "and over" if v >= 100 else f"under {int(v)}")
    age_leg["from"] = age_leg["from"].map(lambda v: f"{int(v)}")
    bur_leg = pd.DataFrame(bur_bands).set_index("order").join(bur_tot)
    bur_leg["from"] = bur_leg["from"].map(lambda v: f"{v:.0%}")
    bur_leg["to"] = bur_leg["to"].map(lambda v: "and over" if v == float("inf") else f"under {v:.0%}")

    left, right = st.columns(2)
    left.markdown("**Age groups**")
    left.dataframe(age_leg.rename(columns={"label": "age group", "from": "from age", "to": "to age"})
                   .assign(applicants=lambda d: d["applicants"].fillna(0).astype(int)),
                   width="stretch", hide_index=True,
                   column_config={"default_rate": st.column_config.NumberColumn("default rate", format="percent")})
    right.markdown("**Payment burden bands** (annuity / income)")
    right.dataframe(bur_leg.rename(columns={"label": "band", "from": "from", "to": "to"})
                    .assign(applicants=lambda d: d["applicants"].fillna(0).astype(int)),
                    width="stretch", hide_index=True,
                    column_config={"default_rate": st.column_config.NumberColumn("default rate", format="percent")})




# Each signal: (column, display name, bands). A band is (label, SQL condition on the column).
# Bands are checked in order; the first match wins. Edit labels and cut-offs here.
REPAYMENT_SIGNALS = [
    ("INST_LATE_RATE", "Late instalments (share paid after the due date)", [
        ("No instalment history", "{c} IS NULL"),
        ("Never late", "{c} = 0"),
        ("Up to 10% late", "{c} <= 0.10"),
        ("10% to 25% late", "{c} <= 0.25"),
        ("Over 25% late", "{c} > 0.25"),
    ]),
    ("INST_UNDERPAID_RATE", "Underpaid instalments (share paid less than due)", [
        ("No instalment history", "{c} IS NULL"),
        ("Always paid in full", "{c} = 0"),
        ("Up to 10% underpaid", "{c} <= 0.10"),
        ("Over 10% underpaid", "{c} > 0.10"),
    ]),
    ("PREV_REFUSED_RATE", "Previous applications refused", [
        ("No previous applications", "{c} IS NULL"),
        ("Never refused", "{c} = 0"),
        ("Under half refused", "{c} < 0.5"),
        ("Half or more refused", "{c} >= 0.5"),
    ]),
    ("BUR_MAX_DAYS_OVERDUE", "Most days overdue at other lenders", [
        ("No bureau record", "{c} IS NULL"),
        ("Never overdue", "{c} = 0"),
        ("1 to 30 days", "{c} <= 30"),
        ("Over 30 days", "{c} > 30"),
    ]),
    ("BUR_ACTIVE_OVERDUE_CREDIT_RATIO", "Overdue share of active credit at other lenders", [
        ("No active bureau credit", "{c} IS NULL"),
        ("Nothing overdue", "{c} = 0"),
        ("Some amount overdue", "{c} > 0"),
    ]),
]


def _warning_conditions(cols: set, late_cut: float) -> list[tuple[str, str]]:
    """One 0/1 warning sign per available signal: (description, SQL condition)."""
    signs = [
        ("INST_LATE_RATE", f"INST_LATE_RATE > {late_cut!r}", f"more than {late_cut:.0%} of instalments late"),
        ("INST_UNDERPAID_RATE", "INST_UNDERPAID_RATE > 0.10", "more than 10% of instalments underpaid"),
        ("PREV_REFUSED_RATE", "PREV_REFUSED_RATE > 0", "a previous application refused"),
        ("BUR_MAX_DAYS_OVERDUE", "BUR_MAX_DAYS_OVERDUE > 0", "overdue at another lender"),
        ("BUR_ACTIVE_OVERDUE_CREDIT_RATIO", "BUR_ACTIVE_OVERDUE_CREDIT_RATIO > 0", "active credit overdue elsewhere"),
    ]
    return [(desc, cond) for col, cond, desc in signs if col in cols]


def _clear_gap(r1, n1, r0, n0) -> bool:
    """True if rate r1 is at least 1.3x r0 and the gap passes a two-proportion z-test (z >= 3)."""
    if not (n1 and n0) or pd.isna(r1) or pd.isna(r0) or r0 <= 0:
        return False
    pool = (r1 * n1 + r0 * n0) / (n1 + n0)
    se = (pool * (1 - pool) * (1 / n1 + 1 / n0)) ** 0.5
    return r1 / r0 >= 1.3 and se > 0 and (r1 - r0) / se >= 3


def repayment_behaviour_tab(base: str, base_rate: float) -> None:
    """Insight: past repayment behaviour predicts future default."""
    cols = set(q(f"DESCRIBE {FEATURE_TABLE}")["column_name"])
    signals = [s for s in REPAYMENT_SIGNALS if s[0] in cols]
    if not signals:
        st.info("None of the repayment columns are in app_features. Check CHILD_AGGREGATES in app.py.")
        return

    late_cut = st.slider("Late-payment threshold (share of instalments paid late)", 0.05, 0.50, 0.10, 0.05,
                         format="%.2f", key="rb_late")

    # --- Headline: fills the [X%] and [Y%] of the insight -------------------- #
    lines, evidence = [], []
    if "INST_LATE_RATE" in cols:
        h = q(f"{base} SELECT "
              f"AVG(CASE WHEN INST_LATE_RATE > {late_cut!r} THEN TARGET END) AS late_rate, "
              f"SUM(CASE WHEN INST_LATE_RATE > {late_cut!r} THEN 1 ELSE 0 END) AS late_n, "
              f"AVG(CASE WHEN INST_LATE_RATE = 0 THEN TARGET END) AS clean_rate, "
              f"SUM(CASE WHEN INST_LATE_RATE = 0 THEN 1 ELSE 0 END) AS clean_n FROM f").iloc[0]
        if pd.notna(h["late_rate"]) and pd.notna(h["clean_rate"]) and h["clean_rate"] > 0:
            evidence.append(_clear_gap(h["late_rate"], h["late_n"], h["clean_rate"], h["clean_n"]))
            lines.append(f"Applicants with a late-payment share above **{late_cut:.0%}** default at "
                         f"**{h['late_rate']:.1%}**, **{h['late_rate'] / h['clean_rate']:.1f}x** those who always "
                         f"paid on time ({h['clean_rate']:.1%}). That is {int(h['late_n']):,} vs "
                         f"{int(h['clean_n']):,} applicants.")
    if "PREV_REFUSED_RATE" in cols:
        r = q(f"{base} SELECT AVG(CASE WHEN PREV_REFUSED_RATE > 0 THEN TARGET END) AS ref_rate, "
              f"SUM(CASE WHEN PREV_REFUSED_RATE > 0 THEN 1 ELSE 0 END) AS ref_n, "
              f"AVG(CASE WHEN PREV_REFUSED_RATE = 0 THEN TARGET END) AS ok_rate, "
              f"SUM(CASE WHEN PREV_REFUSED_RATE = 0 THEN 1 ELSE 0 END) AS ok_n FROM f").iloc[0]
        if pd.notna(r["ref_rate"]) and pd.notna(r["ok_rate"]):
            evidence.append(_clear_gap(r["ref_rate"], r["ref_n"], r["ok_rate"], r["ok_n"]))
            lines.append(f"Applicants with at least one refused application default at **{r['ref_rate']:.1%}** "
                         f"vs {r['ok_rate']:.1%} for those never refused.")

    with st.container(border=True):
        if any(evidence):
            st.markdown("#### Past repayment behaviour predicts future default")
            lines.append("This history is already in MCAP's own records, so it can be weighted heavily in approval "
                         "decisions and used to monitor existing customers.")
        else:
            st.markdown("#### Past repayment behaviour shows no strong link to default in this data")
            lines.append("Neither gap is both large (1.3x or more) and statistically clear, so these signals should "
                         "not drive decisions on their own here. Check the charts below for other bands.")
        st.markdown("  \n".join(lines))

    # --- Chart 1: default rate by band, one panel per signal ---------------- #
    results = []
    for col, title, bands in signals:
        case = " ".join(f"WHEN {cond.format(c=ident(col))} THEN {i}" for i, (_, cond) in enumerate(bands))
        d = q(f"{base} SELECT CASE {case} END AS band, COUNT(*) AS n, AVG(TARGET) AS default_rate "
              f"FROM f GROUP BY 1 ORDER BY 1")
        d = d.dropna(subset=["band"])
        d["label"] = d["band"].astype(int).map(lambda i: bands[i][0])
        d["signal"] = title
        d["column"] = col
        results.append(d)

    st.subheader("Default rate by past repayment behaviour")
    fig = make_subplots(rows=len(results), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[f"{d['signal'].iloc[0]}  ({d['column'].iloc[0]})" for d in results],
                        row_heights=[len(d) for d in results])
    for i, d in enumerate(results, start=1):
        colors = ["#999999" if lab.startswith("No ") else ("#d73027" if r > base_rate else "#1a9850")
                  for lab, r in zip(d["label"], d["default_rate"])]
        fig.add_bar(row=i, col=1, orientation="h", y=d["label"], x=d["default_rate"], marker_color=colors,
                    text=[f"{r:.1%}  (n={int(n):,})" for r, n in zip(d["default_rate"], d["n"])],
                    textposition="outside", cliponaxis=False, showlegend=False,
                    hovertemplate="%{y}<br>Default rate %{x:.2%}<extra></extra>")
        fig.add_vline(x=base_rate, line_dash="dash", line_color="#555555", row=i, col=1)
        fig.update_yaxes(autorange="reversed", row=i, col=1)
    xmax = max(float(d["default_rate"].max()) for d in results)
    fig.update_xaxes(tickformat=".0%", range=[0, xmax * 1.35])
    fig.update_xaxes(title_text=f"Default rate (dashed line = average {base_rate:.1%})", row=len(results), col=1)
    fig.update_layout(height=140 + 48 * sum(len(d) for d in results), margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch", key="rb_bands")
    st.caption("Red bands default more often than the average, green less. Grey bands are applicants with no "
               "history in that table, shown separately so they don't blur the comparison.")

    # --- Chart 2: risk ladder by number of warning signs -------------------- #
    signs = _warning_conditions(cols, late_cut)
    if signs:
        st.subheader("Risk ladder: default rate by number of warning signs")
        total = " + ".join(f"CASE WHEN {cond} THEN 1 ELSE 0 END" for _, cond in signs)
        lad = q(f"{base} SELECT LEAST({total}, 3) AS signs, COUNT(*) AS n, AVG(TARGET) AS default_rate "
                f"FROM f GROUP BY 1 ORDER BY 1")
        lad["label"] = lad["signs"].map(lambda s: "3 or more" if s >= 3 else str(int(s)))
        lad["share"] = lad["n"] / lad["n"].sum()
        fig = go.Figure(go.Bar(
            x=lad["label"], y=lad["default_rate"],
            marker_color=["#d73027" if r > base_rate else "#1a9850" for r in lad["default_rate"]],
            text=[f"{r:.1%}<br>{s:.0%} of applicants" for r, s in zip(lad["default_rate"], lad["share"])],
            textposition="outside", cliponaxis=False,
            customdata=lad["n"], hovertemplate="%{x} warning signs<br>Default rate %{y:.2%}<br>"
                                                 "Applicants %{customdata:,}<extra></extra>"))
        fig.add_hline(y=base_rate, line_dash="dash", line_color="#555555")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                          xaxis_title="Number of warning signs",
                          yaxis_title=f"Default rate (dashed line = average {base_rate:.1%})",
                          yaxis_tickformat=".0%", yaxis_range=[0, float(lad["default_rate"].max()) * 1.3])
        st.plotly_chart(fig, width="stretch", key="rb_ladder")
        st.caption("Warning signs counted: " + "; ".join(desc for desc, _ in signs) + ".")
        if len(lad) >= 2 and lad["default_rate"].iloc[0] > 0:
            top, zero = lad.iloc[-1], lad.iloc[0]
            if not _clear_gap(top["default_rate"], top["n"], zero["default_rate"], zero["n"]):
                st.markdown("The ladder does not rise clearly in this data: applicants with more warning signs do "
                            "not default meaningfully more often than those with none.")
            else:
                st.markdown(f"Applicants with **{top['label']}** warning signs default at **{top['default_rate']:.1%}**, "
                            f"**{top['default_rate'] / zero['default_rate']:.1f}x** those with none "
                            f"({zero['default_rate']:.1%}). They are {top['share']:.0%} of applicants.")

# =========================================================================== #
# Page 2: Exploration
# =========================================================================== #
def exploration_page():
    st.title("Applicant exploration")
    feat = build_features()
    if not feat["ok"]:
        found = sorted(f.name for f in PARQUET_DIR.glob("*.parquet"))
        st.error(f"application_train.parquet was not found in `{PARQUET_DIR.resolve()}`. "
                 "Run `python convert_to_parquet.py` and check its summary for failed files.")
        st.write("Parquet files found:", found or "none")
        return

    schema = table_columns(FEATURE_TABLE)
    where = build_filters(schema)
    base = f"WITH f AS (SELECT * FROM {FEATURE_TABLE} WHERE {where})"

    numeric_cols = [c for c, t in zip(schema["column_name"], schema["column_type"])
                    if is_numeric(t) and not c.startswith("SK_ID") and c != "TARGET"]
    cat_cols = [c for c, t in zip(schema["column_name"], schema["column_type"]) if not is_numeric(t)]
    engineered = [c for cols in feat["sources"].values() for c in cols]

    kpi = q(f"{base} SELECT COUNT(*) AS n, AVG(TARGET) AS rate FROM f").iloc[0]
    overall = float(q(f"SELECT AVG(TARGET) AS r FROM {FEATURE_TABLE}")["r"][0])
    n, rate = int(kpi["n"]), (float(kpi["rate"]) if pd.notna(kpi["rate"]) else 0.0)
    c = st.columns(4)
    c[0].metric("Applicants in view", f"{n:,}", f"{n / feat['n_app']:.0%} of all", delta_color="off")
    c[1].metric("Default rate in view", f"{rate:.2%}", f"{(rate - overall) * 100:+.2f} pts vs all", delta_color="inverse")
    c[2].metric("Portfolio default rate", f"{overall:.2%}")
    c[3].metric("Engineered features", len(engineered), f"{sum(len(v) for k, v in feat['sources'].items() if k != 'Application (derived)')} from other tables", delta_color="off")
    if feat["n_feat"] != feat["n_app"]:
        st.error(f"Join check failed: {feat['n_feat']:,} rows after joins vs {feat['n_app']:,} applicants.")
    else:
        st.caption(f"Join check passed: {feat['n_feat']:,} rows, one per applicant. Filters are in the sidebar.")
    if n == 0:
        st.warning("No applicants match the current filters.")
        return

    tabs = st.tabs(["Segments", "Two-way heatmap", "Distributions", "Relationships",
                    "Joined features", "Riskiest segments"])

    # --- Segments ---------------------------------------------------------- #
    with tabs[0]:
        st.caption("Default rate and volume by segment. Numeric columns are split into equal-sized bands.")
        a, b, c2 = st.columns([3, 1, 1])
        options = cat_cols + numeric_cols
        default = options.index("EXT_SOURCE_MEAN") if "EXT_SOURCE_MEAN" in options else 0
        col = a.selectbox("Segment by", options, index=default, key="seg_col")
        bins = b.slider("Bands", 3, 20, 10, key="seg_bins")
        min_pct = c2.number_input("Min. share (%)", 0.0, 50.0, 0.0, step=0.5, key="seg_min")
        seg = segment_table(base, col, col in numeric_cols, bins, rate)
        seg = seg[seg["share_pct"] >= min_pct]
        if col in cat_cols:
            seg = seg.head(30)
        st.plotly_chart(segment_chart(seg, rate, f"Default rate by {col}"), width="stretch", key="seg_chart")
        st.dataframe(seg.round(4), width="stretch", hide_index=True)

    # --- Two-way heatmap --------------------------------------------------- #
    with tabs[1]:
        st.caption("Default rate for combinations of two fields. Cells with few applicants are hidden.")
        a, b, c2, d = st.columns([2, 2, 1, 1])
        opts = cat_cols + numeric_cols
        x = a.selectbox("Rows", opts, index=opts.index("NAME_EDUCATION_TYPE") if "NAME_EDUCATION_TYPE" in opts else 0,
                        key="hm_x")
        y = b.selectbox("Columns", opts, index=opts.index("AGE_YEARS") if "AGE_YEARS" in opts else min(1, len(opts) - 1),
                        key="hm_y")
        hm_bins = c2.slider("Bands", 3, 10, 5, key="hm_bins")
        min_n = d.number_input("Min. applicants", 1, 10_000, 50, key="hm_min")
        if x == y:
            st.info("Pick two different fields.")
        else:
            ex, wx = dim_sql(x, x in numeric_cols, hm_bins)
            ey, wy = dim_sql(y, y in numeric_cols, hm_bins)
            hm = q(f"{base}, d AS (SELECT {ex} AS d1, {ey} AS d2, TARGET FROM f WHERE {wx} AND {wy}) "
                   f"SELECT d1, d2, COUNT(*) AS n, AVG(TARGET) AS default_rate FROM d GROUP BY 1, 2")
            keep1 = hm.groupby("d1")["n"].sum().nlargest(15).index
            keep2 = hm.groupby("d2")["n"].sum().nlargest(15).index
            hm = hm[hm["d1"].isin(keep1) & hm["d2"].isin(keep2)]
            rates = hm.pivot(index="d1", columns="d2", values="default_rate").sort_index().sort_index(axis=1)
            counts = hm.pivot(index="d1", columns="d2", values="n").reindex_like(rates)
            rates = rates.where(counts >= min_n)
            fig = px.imshow(rates, text_auto=".1%", aspect="auto", color_continuous_scale="RdYlGn_r",
                            labels=dict(x=y, y=x, color="Default rate"), height=520)
            st.plotly_chart(fig, width="stretch")
            if x in numeric_cols or y in numeric_cols:
                st.caption("Numeric fields are shown as bands: Q01 is the lowest values, the highest band the largest.")
            with st.expander("Applicant counts per cell"):
                st.dataframe(counts, width="stretch")
        age_burden_heatmap(base, rate)
    # --- Distributions ----------------------------------------------------- #
    with tabs[2]:
        st.caption("Compare the distribution of a field for clients who defaulted and those who did not.")
        a, b, c2 = st.columns([3, 1, 1])
        col = a.selectbox("Numeric field", numeric_cols,
                          index=numeric_cols.index("AGE_YEARS") if "AGE_YEARS" in numeric_cols else 0, key="dist_col")
        clip = b.checkbox("Clip 1st-99th pct", True, key="dist_clip")
        density = c2.checkbox("Normalize", True, key="dist_norm")
        s = q(f"{base} SELECT {ident(col)} AS x, CASE WHEN TARGET = 1 THEN 'Default' ELSE 'No default' END AS outcome "
              f"FROM f WHERE {ident(col)} IS NOT NULL USING SAMPLE reservoir({SAMPLE_ROWS} ROWS) REPEATABLE (42)")
        if clip and len(s):
            lo, hi = s["x"].quantile([0.01, 0.99])
            s = s[s["x"].between(lo, hi)]
        fig = px.histogram(s, x="x", color="outcome", barmode="overlay", nbins=60, opacity=0.55,
                           histnorm="probability density" if density else None,
                           labels={"x": col}, color_discrete_map={"Default": "#d62728", "No default": "#1f77b4"})
        st.plotly_chart(fig, width="stretch")
        summary = s.groupby("outcome")["x"].describe(percentiles=[0.25, 0.5, 0.75]).round(3)
        st.dataframe(summary, width="stretch")

    # --- Relationships ----------------------------------------------------- #
    with tabs[3]:
        st.caption(f"Scatter of two fields on a sample of up to {SCATTER_ROWS:,} applicants, coloured by outcome.")
        a, b = st.columns(2)
        xi = numeric_cols.index("EXT_SOURCE_2") if "EXT_SOURCE_2" in numeric_cols else 0
        yi = numeric_cols.index("ANNUITY_INCOME_RATIO") if "ANNUITY_INCOME_RATIO" in numeric_cols else min(1, len(numeric_cols) - 1)
        xc = a.selectbox("X axis", numeric_cols, index=xi, key="sc_x")
        yc = b.selectbox("Y axis", numeric_cols, index=yi, key="sc_y")
        sc = q(f"{base} SELECT {ident(xc)} AS x, {ident(yc)} AS y, "
               f"CASE WHEN TARGET = 1 THEN 'Default' ELSE 'No default' END AS outcome FROM f "
               f"WHERE {ident(xc)} IS NOT NULL AND {ident(yc)} IS NOT NULL "
               f"USING SAMPLE reservoir({SCATTER_ROWS} ROWS) REPEATABLE (42)")
        if len(sc):
            for axis in ("x", "y"):
                lo, hi = sc[axis].quantile([0.01, 0.99])
                sc = sc[sc[axis].between(lo, hi)]
        st.plotly_chart(px.scatter(sc, x="x", y="y", color="outcome", opacity=0.4, labels={"x": xc, "y": yc},
                                   color_discrete_map={"Default": "#d62728", "No default": "#1f77b4"}),
                        width="stretch")

        st.subheader("Correlation matrix")
        defaults = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS", "YEARS_EMPLOYED",
                                "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "ANNUITY_INCOME_RATIO",
                                "CREDIT_INCOME_RATIO"] if c in numeric_cols]
        pick = st.multiselect("Fields (up to 15)", numeric_cols, default=defaults[:10] or numeric_cols[:5],
                              max_selections=15, key="corr_cols")
        if len(pick) >= 2:
            cols_sql = ", ".join(ident(c) for c in pick + ["TARGET"])
            cm = q(f"{base} SELECT {cols_sql} FROM f USING SAMPLE reservoir({SAMPLE_ROWS} ROWS) REPEATABLE (42)").corr()
            st.plotly_chart(px.imshow(cm, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                      aspect="auto", height=560), width="stretch")
            st.caption("Pairs above about 0.8 carry overlapping information, so a model may only need one of them.")

    # --- Joined features --------------------------------------------------- #
    with tabs[4]:
        st.caption("Features built from the other tables, aggregated to one row per applicant before joining.")
        rows = []
        for source, cols in feat["sources"].items():
            for col in cols:
                r = q(f"{base}, b AS (SELECT TARGET, NTILE(10) OVER (ORDER BY {ident(col)}) AS bin FROM f "
                      f"WHERE {ident(col)} IS NOT NULL) "
                      f"SELECT (SELECT AVG(CASE WHEN {ident(col)} IS NOT NULL THEN 1.0 ELSE 0 END) FROM f) AS coverage, "
                      f"(SELECT CORR({ident(col)}, TARGET) FROM f) AS corr, "
                      f"AVG(CASE WHEN bin = 1 THEN TARGET END) AS rate_lowest_10pct, "
                      f"AVG(CASE WHEN bin = 10 THEN TARGET END) AS rate_highest_10pct FROM b").iloc[0]
                rows.append({"source": source, "feature": col, **r.to_dict()})
        jf = pd.DataFrame(rows)
        if jf.empty:
            st.info("No features could be built from the available tables.")
        else:
            jf["spread_pts"] = (jf["rate_highest_10pct"] - jf["rate_lowest_10pct"]) * 100
            jf["abs_corr"] = jf["corr"].abs()
            jf = jf.sort_values("abs_corr", ascending=False)
            defs = feat["dictionary"][["feature", "how_joined", "definition"]]
            jf = jf.merge(defs, on="feature", how="left")
            st.dataframe(jf.drop(columns="abs_corr").round(4), width="stretch", hide_index=True,
                         column_config={"definition": st.column_config.TextColumn(width="large")})
            st.caption("Spread = default rate of the top 10% minus the bottom 10%, in percentage points. "
                       "Coverage below 100% means some applicants have no history in that table.")

            hist_cols = {s: c[0] for s, c in feat["sources"].items() if s != "Application (derived)" and c}
            if hist_cols:
                st.subheader("Applicants with and without history")
                parts = [f"SELECT {lit(s)} AS source, CASE WHEN {ident(c)} IS NULL THEN 'No history' ELSE 'Has history' "
                         f"END AS history, COUNT(*) AS n, AVG(TARGET) AS default_rate FROM f GROUP BY 2"
                         for s, c in hist_cols.items()]
                hh = q(f"{base} {' UNION ALL '.join(parts)} ORDER BY 1, 2")
                st.plotly_chart(px.bar(hh, x="source", y="default_rate", color="history", barmode="group",
                                       hover_data=["n"], labels={"default_rate": "Default rate", "source": ""}),
                                width="stretch")

            st.subheader("Default rate by band")
            col = st.selectbox("Feature", jf["feature"].tolist(), key="jf_col")
            seg = segment_table(base, col, True, 10, rate)
            st.plotly_chart(segment_chart(seg, rate, f"Default rate by {col}"), width="stretch", key="jf_chart")

    # --- Riskiest segments ------------------------------------------------- #
    with tabs[5]:
        st.caption("Category values with the highest and lowest default rates, among segments large enough to act on.")
        min_share = st.slider("Minimum segment size (% of applicants in view)", 0.5, 20.0, 2.0, 0.5, key="risk_min")
        small = [c for c in cat_cols if int(q(f"SELECT approx_count_distinct({ident(c)}) AS d FROM {FEATURE_TABLE}")["d"][0]) <= 60]
        parts = [f"SELECT {lit(c)} AS feature, COALESCE(CAST({ident(c)} AS VARCHAR), '<missing>') AS value, "
                 f"COUNT(*) AS n, AVG(TARGET) AS default_rate FROM f GROUP BY 2" for c in small]
        if parts:
            rs = q(f"{base} {' UNION ALL '.join(parts)}")
            rs["share_pct"] = rs["n"] / n * 100
            rs = rs[rs["share_pct"] >= min_share]
            rs["lift_vs_avg"] = rs["default_rate"] / rate if rate else None
            rs["insight"] = [f"{f} = {v}: {dr:.1%} default rate, {lf:.2f}x the average, {sh:.1f}% of applicants"
                             for f, v, dr, lf, sh in zip(rs["feature"], rs["value"], rs["default_rate"],
                                                         rs["lift_vs_avg"], rs["share_pct"])]
            left, right = st.columns(2)
            left.subheader("Highest risk")
            left.dataframe(rs.sort_values("lift_vs_avg", ascending=False).head(15)[
                ["feature", "value", "share_pct", "default_rate", "lift_vs_avg"]].round(3),
                width="stretch", hide_index=True)
            right.subheader("Lowest risk")
            right.dataframe(rs.sort_values("lift_vs_avg").head(15)[
                ["feature", "value", "share_pct", "default_rate", "lift_vs_avg"]].round(3),
                width="stretch", hide_index=True)
            with st.expander("Insight sentences for the write-up"):
                for line in rs.sort_values("lift_vs_avg", ascending=False).head(8)["insight"]:
                    st.markdown(f"- {line}")
        else:
            st.info("No categorical fields with 60 or fewer values.")
    with tabs[6]:
        repayment_behaviour_tab(base, rate)


# =========================================================================== #
# Page 3: SQL explorer
# =========================================================================== #
def sql_page():
    st.title("SQL explorer")
    build_features()
    tables = list_tables()
    st.caption("Read-only DuckDB SQL over the Parquet tables. "
               f"`{FEATURE_TABLE}` is application_train plus derived and joined features.")
    st.write("Tables: " + ", ".join(f"`{t}`" for t in tables))
    example = (f"SELECT NAME_INCOME_TYPE, COUNT(*) AS n, AVG(TARGET) AS default_rate\n"
               f"FROM {FEATURE_TABLE}\nGROUP BY 1\nORDER BY default_rate DESC")
    sql = st.text_area("Query", example, height=180)
    if st.button("Run query", type="primary"):
        first = sql.strip().split(None, 1)[0].upper() if sql.strip() else ""
        if first not in {"SELECT", "WITH", "DESCRIBE", "SUMMARIZE", "FROM", "PIVOT", "SHOW"}:
            st.error("Only read-only queries are allowed (SELECT, WITH, DESCRIBE, SUMMARIZE, PIVOT).")
            return
        try:
            df = get_con().cursor().execute(sql).df()
        except duckdb.Error as err:
            st.error(str(err))
            return
        st.caption(f"{len(df):,} rows" + (" (showing the first 10,000)" if len(df) > 10_000 else ""))
        st.dataframe(df.head(10_000), width="stretch", hide_index=True)
        st.download_button("Download result (CSV)", df.to_csv(index=False), "query_result.csv", "text/csv")
# =========================================================================== #
# =========================================================================== #
#  MODEL PAGE: feature selection + XGBoost + CatBoost + logistic regression benchmark.
#
#  Paste this whole block at the END of app.py, REPLACING the earlier model
#  page block (delete from its first banner down to `nav.run()` at the end,
#  and delete any older "App entry point" block). This block ends with the
#  app's entry point.
#
#  Extra libraries:  pip install xgboost catboost scikit-learn
#  (CatBoost is optional: without it the page trains the other two models.)
# =========================================================================== #
# =========================================================================== #
try:
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                                 precision_recall_curve, roc_auc_score, roc_curve)
    from sklearn.model_selection import train_test_split
    MODEL_LIBS_OK, MODEL_IMPORT_ERROR = True, ""
except ImportError as _err:
    MODEL_LIBS_OK, MODEL_IMPORT_ERROR = False, str(_err)
try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_OK = True
except ImportError:
    CATBOOST_OK = False

MODEL_COLORS = {"XGBoost": "#14213D", "CatBoost": "#4A90C2", "Logistic regression": "#E0A526"}

SHAP_SAMPLE = 5_000      # test rows used for SHAP explanations
SEL_SAMPLE = 50_000      # training rows used for Spearman and redundancy checks
# Columns whose 365243 placeholder already has a flag in app_features.
EXISTING_SENTINEL_FLAGS = {"DAYS_EMPLOYED": "FLAG_EMPLOYED_PLACEHOLDER"}


@st.cache_resource(show_spinner="Loading app_features for modelling...")
def load_model_frame() -> pd.DataFrame:
    """The full app_features table in memory, loaded once and shared (not copied)."""
    build_features()
    return get_con().cursor().execute(f"SELECT * FROM {FEATURE_TABLE}").df()


def _is_cat(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s))


def split_indices(y: np.ndarray, seed: int):
    """Stratified 60/20/20 split into train, validation and test row positions."""
    idx = np.arange(len(y))
    tmp, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    tr, va = train_test_split(tmp, test_size=0.25, stratify=y[tmp], random_state=seed)
    return tr, va, te


def build_model_frame(df: pd.DataFrame, candidates: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Text columns become categories. In numeric columns the 365243 placeholder becomes missing,
    and a Yes/No category column records where it was, so the information is kept."""
    X = df[candidates].copy()
    added = []
    for c in candidates:
        s = X[c]
        if _is_cat(s):
            X[c] = s.astype("category")
            continue
        is_sent = (s == SENTINEL)
        if is_sent.any():
            X[c] = s.where(~is_sent)
            existing = EXISTING_SENTINEL_FLAGS.get(c)
            if existing and existing in df.columns:
                continue
            flag = f"{c}_IS_365243"
            X[flag] = pd.Categorical(np.where(is_sent, "Yes", "No"), categories=["No", "Yes"])
            added.append(flag)
    return X, added


# --- Binning, WOE and IV (fitted on training rows only) ---------------------- #
def fit_bin_spec(s: pd.Series, n_bins: int = 10, rare: float = 0.01):
    """Deciles for numeric columns; categories under `rare` share grouped as Other. Missing has its own bin."""
    if _is_cat(s):
        share = s.astype(object).value_counts(normalize=True, dropna=True)
        keep = [str(k) for k in share[share >= rare].index]
        return {"kind": "cat", "keep": keep, "labels": {**{i: k for i, k in enumerate(keep)},
                                                        len(keep): "Other", -1: "Missing"}}
    v = s.dropna().to_numpy(dtype=float)
    if v.size == 0:
        return None
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))
    fmt = "{:,.4g}".format
    labels = {0: f"<= {fmt(edges[0])}", len(edges): f"> {fmt(edges[-1])}", -1: "Missing"}
    labels.update({i: f"{fmt(edges[i - 1])} to {fmt(edges[i])}" for i in range(1, len(edges))})
    return {"kind": "num", "edges": edges, "labels": labels}


def apply_bin_spec(s: pd.Series, spec: dict) -> np.ndarray:
    """Integer bin codes: -1 = missing."""
    if spec["kind"] == "cat":
        lookup = {k: i for i, k in enumerate(spec["keep"])}
        raw = s.astype(object)
        codes = np.array(raw.map(lambda v: lookup.get(str(v), len(spec["keep"]))), dtype=int)   # writable copy
        codes[raw.isna().to_numpy()] = -1
        return codes
    x = np.array(s, dtype=float)                                     # writable copy (pandas 3 is read-only)
    codes = np.searchsorted(spec["edges"], x, side="left").astype(int)
    codes[np.isnan(x)] = -1
    return codes


def woe_stats(codes: np.ndarray, y: np.ndarray):
    """Per-bin counts, WOE = ln(share of non-defaulters / share of defaulters), IV and mutual information."""
    t = pd.DataFrame({"b": codes, "y": y}).groupby("b")["y"].agg(n="size", bad="sum")
    t["good"] = t["n"] - t["bad"]
    k = len(t)
    dg = (t["good"] + 0.5) / (t["good"].sum() + 0.5 * k)
    db = (t["bad"] + 0.5) / (t["bad"].sum() + 0.5 * k)
    t["woe"] = np.log(dg / db)
    iv = float(((dg - db) * t["woe"]).sum())
    n = t["n"].sum()
    p_x, p1 = t["n"] / n, t["bad"].sum() / n
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(t["bad"] > 0, (t["bad"] / n) * np.log((t["bad"] / n) / (p_x * p1)), 0.0)
        b = np.where(t["good"] > 0, (t["good"] / n) * np.log((t["good"] / n) / (p_x * (1 - p1))), 0.0)
    return t, iv, float(np.sum(a + b))


def woe_trend(t: pd.DataFrame) -> str:
    w = t.loc[t.index >= 0, "woe"].sort_index().to_numpy()
    if len(w) < 3:
        return "Too few bins"
    d = np.diff(w)
    return "Monotonic" if (d >= -1e-9).all() or (d <= 1e-9).all() else "Not monotonic (review)"


def run_feature_selection(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, added_flags: list[str],
                          max_missing: float, iv_min: float, iv_leak: float, drop_leak: bool,
                          sp_min: float, mi_min: float, corr_max: float, seed: int) -> dict:
    """Steps 1-4 of the selection funnel, computed on training rows only."""
    Xtr, ytr = X.iloc[tr], y[tr]
    rows = {c: {"feature": c, "type": "categorical" if _is_cat(Xtr[c]) else "numeric",
                "added_365243_flag": c in added_flags, "dropped_at": "", "reason": ""} for c in X.columns}
    funnel = [("Candidates", len(rows))]

    # Step 1: quality filter
    keep = []
    for c in X.columns:
        miss = float(Xtr[c].isna().mean() * 100)
        rows[c]["missing_pct"] = round(miss, 2)
        nun = Xtr[c].nunique(dropna=True)
        if nun <= 1:
            rows[c].update(dropped_at="1 Quality", reason="Constant (one value or empty)")
        elif miss > max_missing:
            rows[c].update(dropped_at="1 Quality", reason=f"Over {max_missing:.0f}% missing")
        else:
            keep.append(c)
    funnel.append(("1 Quality filter", len(keep)))

    # Step 2: IV and WOE
    specs, tables = {}, {}
    step2 = []
    for c in keep:
        spec = fit_bin_spec(Xtr[c])
        if spec is None:
            rows[c].update(dropped_at="2 IV", reason="No values to bin")
            continue
        t, iv, mi = woe_stats(apply_bin_spec(Xtr[c], spec), ytr)
        specs[c], tables[c] = spec, t
        trend = woe_trend(t) if spec["kind"] == "num" else "n/a (categories)"
        rows[c].update(iv=round(iv, 4), mutual_info=round(mi, 5), woe_trend=trend,
                       iv_flag="Review: possible leakage" if iv > iv_leak else "")
        if iv < iv_min:
            rows[c].update(dropped_at="2 IV", reason=f"IV {iv:.3f} below {iv_min}")
        elif iv > iv_leak and drop_leak:
            rows[c].update(dropped_at="2 IV", reason=f"IV {iv:.2f} above {iv_leak}: possible leakage")
        else:
            step2.append(c)
    funnel.append(("2 IV and WOE", len(step2)))

    # Step 3: Spearman (monotonic) or mutual information (any shape)
    rng_rows = np.random.default_rng(seed).choice(len(tr), min(SEL_SAMPLE, len(tr)), replace=False)
    sample = Xtr.iloc[rng_rows]
    ys = pd.Series(ytr[rng_rows], index=sample.index)
    num2 = [c for c in step2 if not _is_cat(Xtr[c])]
    ranked = sample[num2].rank()
    sp = ranked.corrwith(ys.rank()) if num2 else pd.Series(dtype=float)
    step3 = []
    for c in step2:
        rho = sp.get(c, np.nan)
        rows[c]["spearman"] = round(float(rho), 4) if pd.notna(rho) else None
        if (pd.notna(rho) and abs(rho) >= sp_min) or rows[c]["mutual_info"] >= mi_min:
            step3.append(c)
        else:
            rows[c].update(dropped_at="3 Spearman/MI",
                           reason=f"|Spearman| under {sp_min} and mutual information under {mi_min}")
    funnel.append(("3 Spearman and mutual information", len(step3)))

    # Step 4: redundancy among numeric features (rank correlation), keep the higher IV
    num3 = [c for c in step3 if not _is_cat(Xtr[c])]
    pairs = []
    if len(num3) > 1:
        cm = sample[num3].rank().corr().abs()
        upper = cm.where(np.triu(np.ones(cm.shape, dtype=bool), k=1)).stack()
        for (a, b), r in upper[upper > corr_max].sort_values(ascending=False).items():
            if rows[a]["dropped_at"] or rows[b]["dropped_at"]:
                continue
            if abs(rows[a]["iv"] - rows[b]["iv"]) < 1e-6:        # tie: keep the readable one, not raw DAYS_
                lose, win = (a, b) if a.startswith("DAYS_") and not b.startswith("DAYS_") else (b, a)
            else:
                lose, win = (a, b) if rows[a]["iv"] < rows[b]["iv"] else (b, a)
            rows[lose].update(dropped_at="4 Redundancy",
                              reason=f"Correlation {r:.2f} with {win}, which has higher IV")
            pairs.append({"kept": win, "dropped": lose, "correlation": round(float(r), 3),
                          "iv_kept": rows[win]["iv"], "iv_dropped": rows[lose]["iv"]})
    step4 = [c for c in step3 if not rows[c]["dropped_at"]]
    funnel.append(("4 Redundancy check", len(step4)))

    report = pd.DataFrame(rows.values())
    return {"report": report, "funnel": funnel, "survivors": step4, "specs": specs, "tables": tables,
            "pairs": pd.DataFrame(pairs)}


# --- Models -------------------------------------------------------------------- #
def woe_encode(X: pd.DataFrame, features: list[str], specs: dict, tables: dict) -> np.ndarray:
    """Replace each value by its bin's training WOE (bins unseen in training get 0)."""
    cols = []
    for c in features:
        codes = apply_bin_spec(X[c], specs[c])
        woe = tables[c]["woe"].to_dict()
        cols.append(pd.Series(codes).map(woe).fillna(0.0).to_numpy())
    return np.column_stack(cols)


def score_metrics(y, p) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": float(np.max(tpr - fpr)),
            "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Log loss": log_loss(y, p)}


def gains_table(y, p, n_bands: int = 10) -> pd.DataFrame:
    """Applicants ranked by predicted risk, split into equal bands (1 = riskiest)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["band"] = pd.qcut(d["p"].rank(method="first", ascending=False), n_bands, labels=range(1, n_bands + 1))
    t = (d.groupby("band", observed=True)
           .agg(applicants=("y", "size"), defaults=("y", "sum"), min_score=("p", "min"),
                max_score=("p", "max"), avg_predicted=("p", "mean"))
           .reset_index())
    t["default_rate"] = t["defaults"] / t["applicants"]
    t["cum_applicants_pct"] = t["applicants"].cumsum() / t["applicants"].sum() * 100
    t["cum_defaults_captured_pct"] = t["defaults"].cumsum() / t["defaults"].sum() * 100
    t["lift"] = t["default_rate"] / d["y"].mean()
    return t


def train_models(df: pd.DataFrame, X: pd.DataFrame, y: np.ndarray, split, features: list[str], sel: dict,
                 params: dict, balance: bool, lr_c: float, seed: int) -> dict:
    tr, va, te = split
    Xf = X[features]
    X_tr, X_va, X_te = Xf.iloc[tr], Xf.iloc[va], Xf.iloc[te]
    y_tr, y_va, y_te = y[tr], y[va], y[te]
    spw = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)) if balance else 1.0

    # XGBoost on raw features (categories handled natively, missing values learned)
    model = xgb.XGBClassifier(
        n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
        max_depth=params["max_depth"], min_child_weight=params["min_child_weight"],
        subsample=params["subsample"], colsample_bytree=params["colsample_bytree"],
        reg_lambda=params["reg_lambda"], scale_pos_weight=spw,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
        eval_metric=["auc", "logloss"], early_stopping_rounds=params["early_stopping"],
        random_state=seed, n_jobs=-1)
    model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
    best = getattr(model, "best_iteration", None)
    px = {k: model.predict_proba(d)[:, 1] for k, d in (("Train", X_tr), ("Validation", X_va), ("Test", X_te))}

    # Logistic regression on WOE-encoded features (the scorecard benchmark)
    W = {k: woe_encode(d, features, sel["specs"], sel["tables"])
         for k, d in (("Train", X_tr), ("Validation", X_va), ("Test", X_te))}
    lr = LogisticRegression(C=lr_c, max_iter=2000, class_weight="balanced" if balance else None)
    lr.fit(W["Train"], y_tr)
    pl = {k: lr.predict_proba(W[k])[:, 1] for k in W}
    coefs = pd.DataFrame({"feature": features, "coefficient": lr.coef_[0]})
    coefs["iv"] = coefs["feature"].map(sel["report"].set_index("feature")["iv"])
    # WOE is ln(good/bad), so a higher WOE means safer: its coefficient for default should be negative.
    coefs["sign_check"] = np.where(coefs["coefficient"] < 0, "OK", "Check: positive")
    coefs = coefs.sort_values("coefficient", key=abs, ascending=False)

    # CatBoost on raw features (ordered target statistics for categories, same splits and early stopping)
    cb, pc, cb_best, cb_imp = None, {}, None, None
    if CATBOOST_OK:
        cat_cols = [c for c in features if _is_cat(Xf[c])]
        def _cb(d):
            d = d.copy()
            for c in d.columns:
                if c in cat_cols:  # CatBoost needs strings in category columns, with no missing values
                    d[c] = d[c].astype(object).where(d[c].notna(), "Missing").astype(str)
                else:  # nullable Int64/Float64/boolean hold <NA>, which CatBoost cannot read: use float NaN
                    d[c] = pd.to_numeric(d[c].astype(object).where(d[c].notna(), np.nan),
                                         errors="coerce").astype("float64")
            return d
        C = {k: _cb(d) for k, d in (("Train", X_tr), ("Validation", X_va), ("Test", X_te))}
        cb = CatBoostClassifier(
            iterations=params["n_estimators"], learning_rate=params["learning_rate"],
            depth=min(params["max_depth"] + 1, 10), l2_leaf_reg=max(params["reg_lambda"], 1.0),
            rsm=params["colsample_bytree"], scale_pos_weight=spw, eval_metric="AUC",
            od_type="Iter", od_wait=params["early_stopping"], use_best_model=True,
            random_seed=seed, verbose=False, thread_count=-1, allow_writing_files=False)
        cb.fit(Pool(C["Train"], y_tr, cat_features=cat_cols), eval_set=Pool(C["Validation"], y_va, cat_features=cat_cols))
        pc = {k: cb.predict_proba(C[k])[:, 1] for k in C}
        cb_best = cb.get_best_iteration()
        cb_imp = (pd.Series(cb.get_feature_importance(), index=features, name="catboost_importance")
                  .rename_axis("feature").reset_index())

    # SHAP values for XGBoost (pred_contribs), on a sample of the test set
    Xs = X_te.sample(min(SHAP_SAMPLE, len(X_te)), random_state=seed)
    rng = (0, best + 1) if best is not None else (0, 0)
    contribs = model.get_booster().predict(xgb.DMatrix(Xs, enable_categorical=True),
                                           pred_contribs=True, iteration_range=rng)
    shap = pd.DataFrame(contribs[:, :-1], columns=Xf.columns, index=Xs.index)
    pos = {i: k for k, i in enumerate(X_te.index)}
    ids = df["SK_ID_CURR"].to_numpy() if "SK_ID_CURR" in df else np.arange(len(df))
    return {
        "model": model, "lr": lr, "features": list(features), "params": params, "balance": balance,
        "lr_c": lr_c, "seed": seed, "best_iteration": best, "evals": model.evals_result(),
        "sizes": {"Train": len(tr), "Validation": len(va), "Test": len(te)},
        "metrics": {name: {k: score_metrics(yy, pp[k]) for k, yy in (("Train", y_tr), ("Validation", y_va), ("Test", y_te))}
                    for name, pp in (("XGBoost", px), ("CatBoost", pc), ("Logistic regression", pl)) if pp},
        "y_te": y_te,
        "p_te": {name: pp["Test"] for name, pp in (("XGBoost", px), ("CatBoost", pc), ("Logistic regression", pl)) if pp},
        "cb": cb, "cb_best_iteration": cb_best, "cb_importance": cb_imp,
        "ids_te": ids[te], "coefs": coefs,
        "shap": shap, "X_shap": Xs, "shap_base": contribs[:, -1],
        "p_shap": model.predict_proba(Xs)[:, 1], "y_shap": y_te[[pos[i] for i in Xs.index]],
        "ids_shap": ids[Xs.index.to_numpy()],
        "gain": pd.Series(model.get_booster().get_score(importance_type="gain"), name="gain")
                  .rename_axis("feature").reset_index(),
        "base_rate": float(y.mean()),
    }


def partial_dependence(model, X: pd.DataFrame, feat: str, n_rows: int = 1000, grid_points: int = 20,
                       n_ice: int = 50, seed: int = 42):
    """Average predicted default (PDP) and per-applicant curves (ICE) as one feature varies.

    Every sampled applicant keeps their other features; only `feat` is set to each grid value.
    """
    Xs = X.sample(min(n_rows, len(X)), random_state=seed)
    col = X[feat]
    is_cat = isinstance(col.dtype, pd.CategoricalDtype)
    if is_cat:
        grid = col.value_counts().head(20).index.tolist()
    else:
        vals = col.dropna()
        if vals.empty:
            return None
        grid = np.unique(vals.quantile(np.linspace(0.02, 0.98, grid_points)).to_numpy())
    preds = []
    for v in grid:
        Xm = Xs.copy()
        Xm[feat] = pd.Categorical([v] * len(Xm), categories=col.cat.categories) if is_cat else v
        preds.append(model.predict_proba(Xm)[:, 1])
    P = np.vstack(preds)                       # grid points x applicants
    ice_cols = np.random.default_rng(seed).choice(P.shape[1], min(n_ice, P.shape[1]), replace=False)
    return {"grid": [str(g) for g in grid] if is_cat else grid, "pdp": P.mean(axis=1),
            "ice": P[:, ice_cols], "is_cat": is_cat, "n_rows": len(Xs)}


def _definitions() -> pd.DataFrame:
    """Feature definitions from the profiling section, if that function exists in this app.py."""
    try:
        return feature_definitions(FEATURE_TABLE)[["feature", "source_table", "definition"]]
    except Exception:
        return pd.DataFrame(columns=["feature", "source_table", "definition"])




def model_page():
    st.title("Default model: XGBoost and CatBoost with a logistic regression benchmark")
    if not MODEL_LIBS_OK:
        st.error(f"Modelling libraries are missing. Run `pip install xgboost scikit-learn`. ({MODEL_IMPORT_ERROR})")
        return
    if not CATBOOST_OK:
        st.info("CatBoost is not installed, so only XGBoost and logistic regression will be trained. "
                "Run `pip install catboost` and restart to add it.")
    if not build_features().get("ok"):
        st.error("application_train was not found, so app_features could not be built.")
        return

    df = load_model_frame()
    y = df["TARGET"].astype(int).to_numpy()
    candidates = [c for c in df.columns if c != "TARGET" and not c.startswith("SK_ID")]
    st.caption(f"Data: `{FEATURE_TABLE}`, {len(df):,} applicants, default rate {y.mean():.2%}. "
               "Stratified split: 60% train, 20% validation (early stopping), 20% test (all reported results). "
               "Feature selection uses training rows only, so the test set never influences which features are chosen.")

    # --- 1. Feature selection ---------------------------------------------- #
    with st.expander("1. Feature selection settings", expanded=True):
        c = st.columns(4)
        max_missing = c[0].slider("Step 1: drop if missing above (%)", 50, 100, 95, key="fs_miss")
        iv_min = c[1].number_input("Step 2: minimum IV", 0.0, 0.5, 0.02, 0.01, format="%.3f", key="fs_iv")
        iv_leak = c[2].number_input("Step 2: leakage review above IV", 0.1, 5.0, 0.5, 0.1, key="fs_leak")
        drop_leak = c[3].checkbox("Drop features above the leakage IV", False, key="fs_dropleak")
        c = st.columns(4)
        sp_min = c[0].number_input("Step 3: minimum |Spearman|", 0.0, 0.5, 0.01, 0.005, format="%.3f", key="fs_sp")
        mi_min = c[1].number_input("Step 3: minimum mutual information", 0.0, 0.05, 0.0005, 0.0005,
                                   format="%.4f", key="fs_mi")
        corr_max = c[2].slider("Step 4: redundancy above correlation", 0.5, 0.99, 0.8, 0.01, key="fs_corr")
        seed = int(c[3].number_input("Random seed (split)", 0, 10_000, 42, key="m_seed"))
        settings = (max_missing, iv_min, iv_leak, drop_leak, sp_min, mi_min, corr_max, seed)
        if st.button("Run feature selection", type="primary", key="fs_run"):
            with st.spinner("Running steps 1-4 on the training rows..."):
                X, added = build_model_frame(df, candidates)
                split = split_indices(y, seed)
                sel = run_feature_selection(X, y, split[0], added, max_missing, iv_min, iv_leak, drop_leak,
                                            sp_min, mi_min, corr_max, seed)
                st.session_state["fs"] = {"settings": settings, "X": X, "split": split, "sel": sel,
                                          "added": added}
                st.session_state.pop("model_result", None)

    fs = st.session_state.get("fs")
    if fs is None:
        st.info("Click **Run feature selection** to build the feature list, then train the models.")
        return
    if fs["settings"] != settings:
        st.warning("Selection settings changed. Click Run feature selection again to apply them.")
    sel, X, split = fs["sel"], fs["X"], fs["split"]

    # Step 5: business sense check (manual)
    st.markdown("**Step 5: business sense check.** Remove any feature you can't explain or act on.")
    removed = st.multiselect("Features to remove", sel["survivors"], default=[], key="fs_remove",
                             placeholder="None removed")
    final = [c for c in sel["survivors"] if c not in removed]
    funnel = sel["funnel"] + [("5 Business sense check", len(final))]
    report = sel["report"].copy()
    report.loc[report["feature"].isin(removed), ["dropped_at", "reason"]] = ["5 Business", "Removed in business review"]
    report["selected"] = report["feature"].isin(final)

    # --- 2. Model settings --------------------------------------------------- #
    with st.expander("2. Model settings"):
        c = st.columns(4)
        params = {
            "n_estimators": c[0].number_input("Max trees (XGBoost and CatBoost)", 50, 5000, 1000, step=50, key="m_trees"),
            "learning_rate": c[1].select_slider("Learning rate", [0.01, 0.02, 0.03, 0.05, 0.1, 0.2], 0.05, key="m_lr"),
            "max_depth": c[2].slider("Max tree depth", 2, 10, 5, key="m_depth"),
            "min_child_weight": c[3].slider("Min child weight", 1, 100, 5, key="m_mcw"),
        }
        c = st.columns(4)
        params["subsample"] = c[0].slider("Row sample per tree", 0.5, 1.0, 0.8, 0.05, key="m_sub")
        params["colsample_bytree"] = c[1].slider("Feature sample per tree", 0.3, 1.0, 0.7, 0.05, key="m_col")
        params["reg_lambda"] = c[2].slider("L2 regularization", 0.0, 20.0, 1.0, 0.5, key="m_l2")
        params["early_stopping"] = c[3].slider("Early stopping rounds", 10, 300, 50, 10, key="m_es")
        c = st.columns(3)
        lr_c = c[0].select_slider("Logistic regression C (lower = stronger regularization)",
                                  [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], 1.0, key="m_lrc")
        balance = c[1].checkbox("Balance classes", False, key="m_bal",
                                help="Weights defaults up in all models. Ranking metrics barely change, but "
                                     "predicted probabilities are no longer calibrated.")

    if st.button("Train XGBoost, CatBoost and logistic regression", type="primary", disabled=not final, key="m_train"):
        with st.spinner("Training the models... this can take a few minutes on the full data."):
            st.session_state["model_result"] = train_models(df, X, y, split, final, sel, params, balance, lr_c, seed)

    res = st.session_state.get("model_result")
    tab_sel, tab_cmp, tab_shap, tab_lr, tab_bands, tab_thr, tab_dl = st.tabs(
        ["Feature selection", "Model comparison", "Feature importance (SHAP)", "Logistic regression (scorecard)",
         "Risk bands", "Decision threshold", "Downloads"])

    # --- Feature selection ------------------------------------------------ #
    with tab_sel:
        f = pd.DataFrame(funnel, columns=["step", "features_remaining"])
        f["dropped_at_this_step"] = (-f["features_remaining"].diff()).fillna(0).astype(int)
        fig = go.Figure(go.Funnel(y=f["step"], x=f["features_remaining"], textinfo="value",
                                  marker={"color": ["#14213D"] + ["#E0A526"] * (len(f) - 2) + ["#1F7A6B"]}))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch", key="fs_funnel")
        st.dataframe(f, width="stretch", hide_index=True)
        n = dict(funnel)
        st.markdown("**Numbers for the slide:** " + " -> ".join(f"{s.split(' ', 1)[-1]}: **{v}**" for s, v in funnel))
        if fs["added"]:
            st.caption(f"Placeholder flags added in step 1 (365243 kept as a Yes/No category): {', '.join(fs['added'])}.")
        if not sel["pairs"].empty:
            st.markdown("**Step 4 redundancy decisions**")
            st.dataframe(sel["pairs"], width="stretch", hide_index=True)
        leaks = report[report["iv_flag"].fillna("") != ""] if "iv_flag" in report else pd.DataFrame()
        if len(leaks):
            st.warning("IV above the leakage threshold, review before trusting: " + ", ".join(leaks["feature"]))
        st.markdown("**Every candidate feature and where it was dropped**")
        cols = [c for c in ["feature", "type", "selected", "dropped_at", "reason", "missing_pct", "iv", "iv_flag",
                            "woe_trend", "spearman", "mutual_info", "added_365243_flag"] if c in report]
        st.dataframe(report[cols].sort_values(["selected", "iv"], ascending=[False, False]), width="stretch",
                     hide_index=True, height=420)

    if res is None:
        for t in (tab_cmp, tab_shap, tab_lr, tab_bands, tab_thr, tab_dl):
            with t:
                st.info("Train the models to see results.")
        return
    if res["features"] != final or res["params"] != params or res["balance"] != balance or res["lr_c"] != lr_c:
        st.warning("Features or settings changed since the last training run. Results below are from the last run.")

    m = res["metrics"]
    base = res["base_rate"]
    xt, lt = m["XGBoost"]["Test"], m["Logistic regression"]["Test"]
    ct = m["CatBoost"]["Test"] if "CatBoost" in m else None
    c = st.columns(6)
    c[0].metric("XGBoost test AUC", f"{xt['AUC']:.3f}", f"{xt['AUC'] - lt['AUC']:+.3f} vs logistic")
    c[1].metric("CatBoost test AUC", f"{ct['AUC']:.3f}" if ct else "Not trained",
                f"{ct['AUC'] - lt['AUC']:+.3f} vs logistic" if ct else None)
    c[2].metric("Logistic regression test AUC", f"{lt['AUC']:.3f}")
    c[3].metric("Features used", len(res["features"]))
    c[4].metric("XGBoost trees", f"{(res['best_iteration'] or 0) + 1:,}")
    c[5].metric("CatBoost trees", f"{(res.get('cb_best_iteration') or 0) + 1:,}" if ct else "-")

    # --- Model comparison ------------------------------------------------- #
    with tab_cmp:
        comp = pd.DataFrame({k: m[k]["Test"] for k in m}).T.rename(index={"Logistic regression": "Logistic regression (WOE)"})
        st.dataframe(comp.round(4), width="stretch")
        gap = {k: m[k]["Train"]["AUC"] - m[k]["Test"]["AUC"] for k in m}
        st.caption("Train minus test AUC (overfitting check): " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items())
                   + ". Above about 0.05 suggests overfitting.")
        y_te = res["y_te"]
        left, right = st.columns(2)
        fig = go.Figure()
        for name in res["p_te"]:
            color = MODEL_COLORS[name]
            fpr, tpr, _ = roc_curve(y_te, res["p_te"][name])
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {m[name]['Test']['AUC']:.3f})",
                            line=dict(color=color, width=3))
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
        fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate",
                          yaxis_title="Defaults caught (true positive rate)", height=440,
                          legend=dict(orientation="h", y=-0.2))
        left.plotly_chart(fig, width="stretch", key="m_roc")
        cap = []
        for name in res["p_te"]:
            g = gains_table(y_te, res["p_te"][name])
            for top in (1, 2, 3):
                cap.append({"model": name, "riskiest": f"{top * 10}%",
                            "defaults_caught": g.iloc[top - 1]["cum_defaults_captured_pct"] / 100})
        cap = pd.DataFrame(cap)
        fig = px.bar(cap, x="riskiest", y="defaults_caught", color="model", barmode="group",
                     text=cap["defaults_caught"].map("{:.0%}".format),
                     color_discrete_map=MODEL_COLORS,
                     labels={"riskiest": "Riskiest share of applicants", "defaults_caught": "Share of all defaults caught"},
                     title="Defaults caught in the riskiest applicants (test set)")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(height=440, legend=dict(orientation="h", y=-0.2))
        right.plotly_chart(fig, width="stretch", key="m_capture")
        ranked = sorted(m, key=lambda k: m[k]["Test"]["AUC"], reverse=True)
        best_name = ranked[0]
        st.markdown(f"**Takeaway:** {best_name} ranks risk best on the test set (AUC {m[best_name]['Test']['AUC']:.3f}; "
                    + ", ".join(f"{k} {m[k]['Test']['AUC']:.3f}" for k in ranked[1:]) + "). "
                    "The logistic regression is simpler to explain as a points scorecard, so a small gap may favour it; "
                    "a large gap justifies a boosted model with SHAP explanations. If XGBoost and CatBoost are within "
                    "about 0.005 AUC of each other, the difference is noise: pick on stability and ease of deployment.")
        if res.get("cb_importance") is not None:
            st.markdown("**Do the two boosted models agree on what matters?**")
            xg_imp = res["shap"].abs().mean().rename("xgboost_mean_abs_shap").rename_axis("feature").reset_index()
            both = xg_imp.merge(res["cb_importance"], on="feature", how="outer").fillna(0)
            both["xgboost_rank"] = both["xgboost_mean_abs_shap"].rank(ascending=False).astype(int)
            both["catboost_rank"] = both["catboost_importance"].rank(ascending=False).astype(int)
            rho = both[["xgboost_rank", "catboost_rank"]].corr(method="spearman").iloc[0, 1]
            st.caption(f"Rank agreement between XGBoost SHAP and CatBoost importance (Spearman): {rho:.2f}. "
                       "Above about 0.7 means both models lean on the same drivers, which supports the story.")
            st.dataframe(both.sort_values("xgboost_rank").head(20).round(4), width="stretch", hide_index=True)

    # --- Feature importance ------------------------------------------------ #
    with tab_shap:
        shap = res["shap"]
        imp = (shap.abs().mean().rename("mean_abs_shap").rename_axis("feature").reset_index()
               .merge(res["gain"], on="feature", how="left").merge(_definitions(), on="feature", how="left")
               .sort_values("mean_abs_shap", ascending=False))
        top = imp.head(25).iloc[::-1]
        st.plotly_chart(px.bar(top, x="mean_abs_shap", y="feature", orientation="h", height=650,
                               hover_data={"gain": ":.1f", "source_table": True, "definition": True},
                               labels={"mean_abs_shap": "Mean |SHAP value| (impact on log-odds of default)",
                                       "feature": ""},
                               title=f"Top 25 features by SHAP importance ({len(shap):,} test applicants)"),
                        width="stretch", key="m_imp")
        st.caption("SHAP shows how much each feature moves an individual prediction. It is more reliable than "
                   "XGBoost's built-in gain, which is shown in the table for comparison.")
        with st.expander("All features"):
            st.dataframe(imp.round(4), width="stretch", hide_index=True)

        st.subheader("How a feature drives risk")
        feat = st.selectbox("Feature", imp["feature"].tolist(), key="m_dep")
        dep = pd.DataFrame({"value": res["X_shap"][feat], "shap": shap[feat]})
        if isinstance(res["X_shap"][feat].dtype, pd.CategoricalDtype):
            dep["value"] = dep["value"].astype(str)
            fig = px.box(dep, x="value", y="shap", labels={"value": feat, "shap": "SHAP value"})
        else:
            dep = dep.dropna()
            if len(dep):
                lo, hi = dep["value"].quantile([0.01, 0.99])
                dep = dep[dep["value"].between(lo, hi)]
            fig = px.scatter(dep, x="value", y="shap", opacity=0.35, labels={"value": feat, "shap": "SHAP value"})
        fig.add_hline(y=0, line_color="grey")
        st.plotly_chart(fig, width="stretch", key="m_depchart")
        st.caption("Above 0 the feature value pushes predicted default risk up; below 0 it pushes it down.")

        # --- SHAP waterfall for one applicant ------------------------------- #
        st.subheader("Why did the model score this applicant? (SHAP waterfall)")
        p_s, ids_s = res["p_shap"], res["ids_shap"]
        order = np.argsort(p_s)
        a, b = st.columns([3, 1])
        pick = a.radio("Applicant", ["Highest risk", "Median risk", "Lowest risk", "Choose by ID"],
                       horizontal=True, key="m_wf_pick")
        top_n = b.slider("Features shown", 5, 25, 12, key="m_wf_n")
        if pick == "Choose by ID":
            chosen = st.selectbox("SK_ID_CURR", sorted(ids_s.tolist()), key="m_wf_id")
            pos = int(np.where(ids_s == chosen)[0][0])
        else:
            pos = int({"Highest risk": order[-1], "Median risk": order[len(order) // 2],
                       "Lowest risk": order[0]}[pick])
        row = shap.iloc[pos]
        xrow = res["X_shap"].iloc[pos]
        base_logit = float(res["shap_base"][pos])
        top = row.reindex(row.abs().sort_values(ascending=False).index[:top_n])
        rest = float(row.sum() - top.sum())
        final_logit = base_logit + float(row.sum())

        def _fmt(v):
            if pd.isna(v):
                return "missing"
            return f"{v:,.3g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)

        labels = [f"{f} = {_fmt(xrow[f])}" for f in top.index] + [f"{len(row) - len(top)} other features"]
        steps = top.tolist() + [rest]
        running = base_logit + np.cumsum([0] + steps)
        lo, hi = float(running.min()), float(running.max())
        pad = max((hi - lo) * 0.18, 0.05)
        fig = go.Figure(go.Waterfall(
            orientation="h", base=base_logit, measure=["relative"] * len(steps),
            y=labels, x=steps, text=[f"{v:+.3f}" for v in steps], textposition="outside", cliponaxis=False,
            increasing={"marker": {"color": "#d62728"}}, decreasing={"marker": {"color": "#2ca02c"}},
            connector={"line": {"color": "#999999", "width": 1}},
        ))
        fig.add_vline(x=base_logit, line_dash="dash", line_color="grey",
                      annotation_text=f"Average {base_logit:.2f}", annotation_position="top left")
        fig.add_vline(x=final_logit, line_color="#1f77b4", line_width=2,
                      annotation_text=f"This applicant {final_logit:.2f}", annotation_position="top right")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[lo - pad, hi + pad])
        fig.update_layout(height=150 + 32 * len(steps), xaxis_title="Log-odds of default", showlegend=False,
                          margin=dict(l=10, r=30, t=40, b=60))
        st.plotly_chart(fig, width="stretch", key="m_waterfall")
        prob = 1 / (1 + np.exp(-final_logit))
        base_prob = 1 / (1 + np.exp(-base_logit))
        c = st.columns(4)
        c[0].metric("Applicant", str(ids_s[pos]))
        c[1].metric("Predicted default", f"{prob:.1%}", f"{(prob - base_prob) * 100:+.1f} pts vs average",
                    delta_color="inverse")
        c[2].metric("Average prediction", f"{base_prob:.1%}")
        c[3].metric("Actual outcome", "Defaulted" if res["y_shap"][pos] == 1 else "Did not default")
        st.caption("Read top to bottom: starting from the model's average (dashed line), each red bar raises this "
                   "applicant's risk and each green bar lowers it, ending at their score (blue line). Values are in "
                   "log-odds, which XGBoost adds up; the predicted probability is shown above.")

        # --- Partial dependence -------------------------------------------- #
        st.subheader("Partial dependence: average effect of one feature")
        a, b = st.columns([3, 1])
        pdp_feat = a.selectbox("Feature", imp["feature"].tolist(), key="m_pdp")
        show_ice = b.checkbox("Show individual applicants (ICE)", True, key="m_ice")
        cache = st.session_state.setdefault("pdp_cache", {})
        cache_key = (id(res["model"]), pdp_feat)
        if cache_key not in cache:
            with st.spinner("Computing partial dependence..."):
                cache[cache_key] = partial_dependence(res["model"], res["X_shap"], pdp_feat)
        pdp = cache[cache_key]
        if pdp is None:
            st.info("This feature has no values to vary.")
        elif pdp["is_cat"]:
            fig = px.bar(x=pdp["grid"], y=pdp["pdp"], labels={"x": pdp_feat, "y": "Average predicted default"})
            fig.add_hline(y=float(np.mean(res["p_shap"])), line_dash="dash", annotation_text="Average prediction")
            fig.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig, width="stretch", key="m_pdp_chart")
        else:
            fig = go.Figure()
            if show_ice:
                for j in range(pdp["ice"].shape[1]):
                    fig.add_scatter(x=pdp["grid"], y=pdp["ice"][:, j], mode="lines", showlegend=False,
                                    line=dict(color="rgba(120,120,120,0.18)", width=1), hoverinfo="skip")
            fig.add_scatter(x=pdp["grid"], y=pdp["pdp"], mode="lines+markers", name="Average (PDP)",
                            line=dict(color="#d62728", width=3))
            fig.update_layout(height=440, xaxis_title=pdp_feat, yaxis_title="Predicted default",
                              yaxis_tickformat=".1%", legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, width="stretch", key="m_pdp_chart")
        st.caption(f"Each of {pdp['n_rows'] if pdp else 0:,} test applicants is re-scored with this feature set to "
                   "each value in turn, keeping everything else the same; the red line is the average. Grey lines "
                   "(ICE) show individual applicants: if they diverge, the feature interacts with others. "
                   "Caution: when a feature is strongly correlated with another (for example AGE_YEARS and "
                   "DAYS_BIRTH), the plot includes combinations that rarely occur in real data.")

    # --- Logistic regression (scorecard) ----------------------------------- #
    with tab_lr:
        st.caption("Each feature is replaced by its bin's Weight of Evidence from the training rows, then a logistic "
                   "regression is fitted. Because WOE = ln(non-defaulters / defaulters), a higher WOE means safer, so "
                   "every coefficient should be negative. A positive one usually means the feature overlaps with "
                   "others; consider removing it in step 5.")
        co = res["coefs"].merge(_definitions(), on="feature", how="left")
        fig = px.bar(co.head(25).iloc[::-1], x="coefficient", y="feature", orientation="h", color="sign_check",
                     color_discrete_map={"OK": "#14213D", "Check: positive": "#d73027"}, height=620,
                     labels={"coefficient": "Coefficient on WOE", "feature": "", "sign_check": "Sign"},
                     title="Logistic regression coefficients (largest 25)")
        st.plotly_chart(fig, width="stretch", key="m_coefs")
        st.dataframe(co.round(4), width="stretch", hide_index=True)

    # --- Risk bands -------------------------------------------------------- #
    with tab_bands:
        pick = st.radio("Model", list(res["p_te"]), horizontal=True, key="m_pick_bands")
        gt = gains_table(res["y_te"], res["p_te"][pick])
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=gt["band"].astype(str), y=gt["default_rate"], name="Default rate in band")
        fig.add_scatter(x=gt["band"].astype(str), y=gt["cum_defaults_captured_pct"] / 100, mode="lines+markers",
                        name="Cumulative share of defaults caught", secondary_y=True)
        fig.add_hline(y=base, line_dash="dash", annotation_text="Average")
        fig.update_yaxes(tickformat=".0%", title_text="Default rate", secondary_y=False)
        fig.update_yaxes(tickformat=".0%", title_text="Defaults caught", secondary_y=True, showgrid=False)
        fig.update_layout(title=f"{pick}: test applicants in 10 equal bands, 1 = highest predicted risk", height=440,
                          xaxis_title="Risk band", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch", key="m_gains")
        st.dataframe(gt.round(4), width="stretch", hide_index=True)
        top = gt.iloc[0]
        st.markdown(f"The riskiest 10% of applicants default at **{top['default_rate']:.1%}**, "
                    f"**{top['lift']:.1f}x** the average, and contain **{top['cum_defaults_captured_pct']:.0f}%** "
                    f"of all defaults. The top 30% contain **{gt.iloc[2]['cum_defaults_captured_pct']:.0f}%**.")
        cal = gt[["band", "avg_predicted", "default_rate"]].melt("band", var_name="series", value_name="rate")
        cal["series"] = cal["series"].map({"avg_predicted": "Predicted", "default_rate": "Actual"})
        st.plotly_chart(px.line(cal, x="band", y="rate", color="series", markers=True,
                                title="Calibration: predicted vs actual default rate by band",
                                labels={"rate": "Default rate", "band": "Risk band"}),
                        width="stretch", key="m_cal")
        if res["balance"]:
            st.caption("Balance classes was on, so predicted rates are inflated. Use the bands for ranking, "
                       "not as probabilities.")

    # --- Decision threshold ------------------------------------------------ #
    with tab_thr:
        pick = st.radio("Model", list(res["p_te"]), horizontal=True, key="m_pick_thr")
        st.caption("Simulate a policy: decline (or send to manual review) the riskiest share of applicants.")
        yy, p = res["y_te"], res["p_te"][pick]
        pct = st.slider("Decline the riskiest (% of applicants)", 1, 60, 10, key="m_cut")
        thr = float(np.quantile(p, 1 - pct / 100))
        declined = p >= thr
        tp = int(((yy == 1) & declined).sum()); fp = int(((yy == 0) & declined).sum())
        fn = int(((yy == 1) & ~declined).sum()); tn = int(((yy == 0) & ~declined).sum())
        approved_rate = fn / max(fn + tn, 1)
        c = st.columns(4)
        c[0].metric("Score cut-off", f"{thr:.3f}")
        c[1].metric("Defaults caught", f"{tp / max(tp + fn, 1):.1%}")
        c[2].metric("Default rate of approved", f"{approved_rate:.2%}", f"{(approved_rate - base) * 100:+.2f} pts",
                    delta_color="inverse")
        c[3].metric("Good applicants declined", f"{fp / max(fp + tn, 1):.1%}")
        st.dataframe(pd.DataFrame({"Predicted: decline": [tp, fp], "Predicted: approve": [fn, tn]},
                                  index=["Actual: default", "Actual: no default"]), width="stretch")
        st.markdown(f"With {pick}, declining the riskiest **{pct}%** catches **{tp / max(tp + fn, 1):.0%}** of "
                    f"defaults and lowers the default rate of approved applicants from **{base:.2%}** to "
                    f"**{approved_rate:.2%}**, at the cost of declining **{fp / max(fp + tn, 1):.1%}** of good applicants.")

    # --- Downloads --------------------------------------------------------- #
    with tab_dl:
        preds = pd.DataFrame({"SK_ID_CURR": res["ids_te"], "TARGET": res["y_te"],
                              "xgboost_predicted_default": res["p_te"]["XGBoost"],
                              "logreg_predicted_default": res["p_te"]["Logistic regression"]})
        if "CatBoost" in res["p_te"]:
            preds.insert(3, "catboost_predicted_default", res["p_te"]["CatBoost"])
        st.download_button("Test predictions, all models (CSV)", preds.to_csv(index=False),
                           "test_predictions.csv", "text/csv")
        st.download_button("Feature selection report (CSV)", report.to_csv(index=False),
                           "feature_selection_report.csv", "text/csv")
        st.download_button("Logistic regression coefficients (CSV)", res["coefs"].to_csv(index=False),
                           "logreg_coefficients.csv", "text/csv")
        shap_imp = res["shap"].abs().mean().rename("mean_abs_shap").rename_axis("feature").reset_index()
        st.download_button("XGBoost SHAP importance (CSV)", shap_imp.to_csv(index=False),
                           "xgb_shap_importance.csv", "text/csv")
        st.download_button("XGBoost model (JSON)", bytes(res["model"].get_booster().save_raw("json")),
                           "xgb_default_model.json", "application/json")
        if res.get("cb") is not None:
            import tempfile, os
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "catboost_default_model.cbm")
                res["cb"].save_model(path)
                cb_bytes = open(path, "rb").read()
            st.download_button("CatBoost model (.cbm)", cb_bytes, "catboost_default_model.cbm",
                               "application/octet-stream")
            st.download_button("CatBoost feature importance (CSV)", res["cb_importance"].to_csv(index=False),
                               "catboost_importance.csv", "text/csv")


# =========================================================================== #
# App entry point (replaces the old one; keep this as the last block in app.py)
# =========================================================================== #
if not any(PARQUET_DIR.glob("*.parquet")):
    st.error(f"No Parquet files in `{PARQUET_DIR}`. Run `python convert_to_parquet.py` first.")
    st.stop()

nav = st.navigation([
    st.Page(profiling_page, title="Data profiling", url_path="profiling", default=True),
    st.Page(exploration_page, title="Exploration", url_path="exploration"),
    st.Page(sql_page, title="SQL explorer", url_path="sql"),
    st.Page(model_page, title="Default model", url_path="model"),
])
nav.run()
