"""
credit_risk_pipeline.py
=======================
End-to-end credit default pipeline for the Home Credit style dataset
(application_train, bureau_sample, previous_application, credit_card_balance).

Sections run in order:
    0. Configuration
    1. Data loading                (DuckDB views over Parquet)
    2. Data profiling and quality  (missing, distinct, 365243 placeholder)
    3. Feature engineering         (applicant ratios + child-table aggregates joined on SK_ID_CURR)
    4. Transformation              (365243 -> missing + Yes/No flag, types, stratified train/test split)
    5. Exploratory data analysis   (summary tables used by the plots)
    6. Feature selection           (quality, IV/WOE, Spearman/MI, redundancy, business check - training rows only)
    7. Preprocessing per model     (LR: clip/log + median impute + MinMax + one-hot; XGBoost/CatBoost: native)
    8. Hyperparameter tuning       (RandomizedSearchCV, stratified k-fold, ROC AUC)
    9. Final fit and evaluation    (train vs test metrics, gains, calibration, thresholds)
   10. Explainability              (SHAP for all three models, partial dependence)
   11. Saving outputs              (joblib bundle + CSVs)
   12. Plots                       (Plotly figures, used by the Streamlit view)
   13. Streamlit view              (optional UI over the saved results)
   14. Command-line entry point

How to run
----------
    pip install duckdb pandas numpy scipy scikit-learn xgboost catboost plotly joblib streamlit
    python credit_risk_pipeline.py --parquet-dir data/parquet            # full run, saves to outputs/
    python credit_risk_pipeline.py --fast                                 # quick smoke test
    streamlit run credit_risk_pipeline.py                                 # UI: run or load the last run

From Streamlit app:
    from credit_risk_pipeline import PipelineConfig, run_pipeline, load_result, render_dashboard
    result = load_result("outputs")            # or run_pipeline(PipelineConfig())
    render_dashboard(result)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_OK = True
except ImportError:
    CATBOOST_OK = False

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

LR, XGB, CB = "Logistic regression", "XGBoost", "CatBoost"
MODEL_COLORS = {XGB: "#14213D", CB: "#4A90C2", LR: "#E0A526"}
SENTINEL = 365243           # "about 1,000 years" placeholder used in DAYS_* columns


# =========================================================================== #
# 0. CONFIGURATION
# =========================================================================== #
@dataclass
class PipelineConfig:
    parquet_dir: str = "data/parquet"
    output_dir: str = "outputs"
    target: str = "TARGET"
    id_col: str = "SK_ID_CURR"
    test_size: float = 0.20                 # hold-out share; never used for selection or tuning
    seed: int = 42

    # Feature selection thresholds (all fitted on training rows only)
    max_missing_pct: float = 95.0           # step 1: drop columns missing more than this
    n_bins: int = 10                        # step 2: decile bins for WOE/IV
    iv_min: float = 0.02                    # step 2: keep IV >= 0.02 (below = no predictive power)
    iv_leak: float = 0.50                   # step 2: IV above this is flagged for leakage review
    drop_leak: bool = False                 # step 2: drop flagged features instead of only flagging
    spearman_min: float = 0.01              # step 3: |Spearman| with TARGET
    mi_min: float = 0.001                   # step 3: mutual information (nats) - catches non-linear signal
    corr_max: float = 0.80                  # step 4: |rank correlation| above this = redundant pair
    selection_sample: int = 100_000         # rows used for Spearman/correlation (speed)
    # Step 5 business sense check
    business_exclude: list = field(default_factory=lambda: ["CODE_GENDER"])  # fair-lending: protected attribute
    business_force_include: list = field(default_factory=lambda: ["CC_AVG_UTILIZATION", "CC_MAX_DPD"])

    # Models and tuning
    models: tuple = (LR, XGB, CB)
    cv_folds: int = 5                       # stratified k-fold inside the training set
    n_iter: int = 12                        # random-search candidates per model
    tune_sample: int = 60_000               # training rows used inside the CV search (speed); final fit uses all
    class_balance: bool = False             # True re-weights defaults (AUC similar, probabilities uncalibrated)
    shap_sample: int = 2_000                # test rows explained with SHAP


Log = Callable[[str], None]


def _print_log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================================== #
# 1. DATA LOADING
# =========================================================================== #
# Standard table names; longer names first so "bureau_balance" wins over "bureau".
CANONICAL = ["HomeCredit_columns_description", "application_train", "application_test", "bureau_balance",
             "bureau", "previous_application", "POS_CASH_balance", "installments_payments", "credit_card_balance"]


def canonical_name(stem: str) -> str:
    """Map file names such as application_train_sample or POS_CASH_BALANCE to the standard name."""
    low = stem.lower()
    for name in CANONICAL:
        if low == name.lower() or low.startswith(name.lower() + "_") or low.startswith(name.lower() + "-"):
            return name
    return stem


def connect(parquet_dir: str) -> tuple[duckdb.DuckDBPyConnection, dict]:
    """One DuckDB view per Parquet file, named by its standard table name. Returns (connection, {table: columns})."""
    folder = Path(parquet_dir)
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files in {folder.resolve()}")
    con = duckdb.connect()
    tables = {}
    for f in files:
        name = canonical_name(f.stem)
        if name in tables:
            continue
        con.execute(f'CREATE OR REPLACE VIEW "{name}" AS SELECT * FROM read_parquet(\'{f.as_posix()}\')')
        try:
            tables[name] = set(con.execute(f'DESCRIBE "{name}"').df()["column_name"])
        except Exception:                                     # empty or unreadable file
            con.execute(f'DROP VIEW IF EXISTS "{name}"')
    if "application_train" not in tables:
        raise FileNotFoundError("application_train(.parquet) not found - it is the primary table.")
    return con, tables


# =========================================================================== #
# 2. DATA PROFILING AND QUALITY
# =========================================================================== #
def profile_tables(con, tables: dict) -> pd.DataFrame:
    """Row and column counts for every table."""
    rows = []
    for t, cols in tables.items():
        n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchall()[0][0]
        rows.append({"table": t, "rows": n, "columns": len(cols)})
    return pd.DataFrame(rows).sort_values("rows", ascending=False)


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Type, missing %, distinct count, range and 365243 placeholder count for each column."""
    out = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        out.append({
            "column": c, "type": "numeric" if num else "categorical",
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "distinct": int(s.nunique(dropna=True)),
            "min": float(s.min()) if num and s.notna().any() else None,
            "max": float(s.max()) if num and s.notna().any() else None,
            "placeholder_365243": int((s == SENTINEL).sum()) if num else 0,
            "top_value": None if num or s.dropna().empty else str(s.mode(dropna=True).iloc[0]),
        })
    return pd.DataFrame(out)


# =========================================================================== #
# 3. FEATURE ENGINEERING
# =========================================================================== #
# Applicant-level features: (SQL expression, alias, columns needed, definition)
DERIVED_FEATURES = [
    ("-DAYS_BIRTH / 365.25", "AGE_YEARS", ["DAYS_BIRTH"], "Applicant age in years."),
    (f"CASE WHEN DAYS_EMPLOYED = {SENTINEL} THEN NULL ELSE -DAYS_EMPLOYED / 365.25 END", "YEARS_EMPLOYED",
     ["DAYS_EMPLOYED"], "Years in current job; the 365243 placeholder becomes missing."),
    (f"CASE WHEN DAYS_EMPLOYED = {SENTINEL} THEN 1 ELSE 0 END", "FLAG_EMPLOYED_PLACEHOLDER", ["DAYS_EMPLOYED"],
     "1 if DAYS_EMPLOYED held 365243 (mostly pensioners / unemployed)."),
    ("AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL, 0)", "CREDIT_INCOME_RATIO", ["AMT_CREDIT", "AMT_INCOME_TOTAL"],
     "Loan amount / annual income."),
    ("AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)", "ANNUITY_INCOME_RATIO", ["AMT_ANNUITY", "AMT_INCOME_TOTAL"],
     "Annual repayment / income (payment burden)."),
    ("AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)", "CREDIT_ANNUITY_RATIO", ["AMT_CREDIT", "AMT_ANNUITY"],
     "Loan amount / annuity (proxy for term in years)."),
    ("AMT_GOODS_PRICE / NULLIF(AMT_CREDIT, 0)", "GOODS_CREDIT_RATIO", ["AMT_GOODS_PRICE", "AMT_CREDIT"],
     "Goods price / loan amount; below 1 means the loan exceeds the goods price."),
    ("AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)", "INCOME_PER_PERSON", ["AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"],
     "Income per family member."),
]

# Child-table aggregates, grouped to one row per SK_ID_CURR, then LEFT JOINed.
CHILD_AGGREGATES = {
    "bureau": [
        ("COUNT(*)", "BUR_N_LOANS", [], "Credits at other lenders reported to the bureau."),
        ("SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)", "BUR_N_ACTIVE", ["CREDIT_ACTIVE"],
         "Bureau credits still active."),
        ("SUM(AMT_CREDIT_SUM_DEBT)", "BUR_TOTAL_DEBT", ["AMT_CREDIT_SUM_DEBT"], "Total current bureau debt."),
        ("SUM(AMT_CREDIT_SUM_OVERDUE)", "BUR_TOTAL_OVERDUE", ["AMT_CREDIT_SUM_OVERDUE"],
         "Total amount overdue at other lenders."),
        ("MAX(CREDIT_DAY_OVERDUE)", "BUR_MAX_DAYS_OVERDUE", ["CREDIT_DAY_OVERDUE"],
         "Most days past due on any bureau credit."),
        ("SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0)", "BUR_DEBT_CREDIT_RATIO",
         ["AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM"], "Bureau debt / bureau credit amount."),
        ("-MAX(DAYS_CREDIT) / 365.25", "BUR_YEARS_SINCE_LAST_CREDIT", ["DAYS_CREDIT"],
         "Years since the most recent bureau credit."),
    ],
    "previous_application": [
        ("COUNT(*)", "PREV_N_APPS", [], "Previous applications with this lender."),
        ("AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0 END)", "PREV_REFUSED_RATE",
         ["NAME_CONTRACT_STATUS"], "Share of previous applications refused."),
        ("SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END)", "PREV_N_APPROVED",
         ["NAME_CONTRACT_STATUS"], "Previous applications approved."),
        ("AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))", "PREV_CREDIT_APPLICATION_RATIO",
         ["AMT_CREDIT", "AMT_APPLICATION"], "Average credit granted / amount applied for."),
    ],
    "credit_card_balance": [
        ("AVG(CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL END)",
         "CC_AVG_UTILIZATION", ["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"], "Average card balance / limit."),
        ("MAX(CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL END)",
         "CC_MAX_UTILIZATION", ["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"], "Highest monthly balance / limit."),
        ("MAX(SK_DPD)", "CC_MAX_DPD", ["SK_DPD"], "Most days past due on previous cards."),
    ],
}

CHILD_GRAIN = {
    "bureau": "One row per credit at other lenders",
    "bureau_balance": "One row per month per bureau credit (joined through bureau)",
    "previous_application": "One row per previous application",
    "credit_card_balance": "One row per month per previous card",
}


def engineer_features(con, tables: dict, cfg: PipelineConfig, log: Log = _print_log):
    """Build app_features: application_train + derived ratios + child aggregates (LEFT JOIN on SK_ID_CURR).
    Returns (DataFrame, feature dictionary, join summary)."""
    app_cols = tables["application_train"]
    dictionary, join_summary, ctes, joins = [], [], [], []

    derived = [(e, a, d) for e, a, need, d in DERIVED_FEATURES if set(need) <= app_cols]
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app_cols]
    if ext:   # mean of whichever external scores are present
        num = " + ".join(f"COALESCE({c}, 0)" for c in ext)
        den = " + ".join(f"CASE WHEN {c} IS NULL THEN 0 ELSE 1 END" for c in ext)
        derived.append((f"({num}) / NULLIF({den}, 0)", "EXT_SOURCE_MEAN", "Mean of available EXT_SOURCE scores."))
    for e, a, d in derived:
        dictionary.append({"feature": a, "source_table": "application_train", "join_key": "-",
                           "definition": d, "sql": e})

    for tbl, specs in CHILD_AGGREGATES.items():
        if tbl not in tables or cfg.id_col not in tables[tbl]:
            continue
        usable = [(e, a, d) for e, a, need, d in specs if set(need) <= tables[tbl]]
        if not usable:
            continue
        alias = f"agg_{tbl.lower()}"
        ctes.append(f'{alias} AS (SELECT {cfg.id_col}, ' + ", ".join(f"{e} AS {a}" for e, a, _ in usable)
                    + f' FROM "{tbl}" GROUP BY {cfg.id_col})')
        joins.append(f"LEFT JOIN {alias} USING ({cfg.id_col})")
        dictionary += [{"feature": a, "source_table": tbl, "join_key": cfg.id_col, "definition": d, "sql": e}
                       for e, a, d in usable]
        join_summary.append({"table": tbl, "grain": CHILD_GRAIN[tbl], "join": f"GROUP BY {cfg.id_col}, LEFT JOIN",
                             "features_added": len(usable), "first_feature": usable[0][1]})

    # bureau_balance links to bureau (SK_ID_BUREAU), so it is joined in two steps.
    if ("bureau_balance" in tables and "bureau" in tables and {"SK_ID_BUREAU", "STATUS"} <= tables["bureau_balance"]
            and {"SK_ID_BUREAU", cfg.id_col} <= tables["bureau"]):
        ctes.append(f"""agg_bureau_balance AS (
            SELECT b.{cfg.id_col},
                   AVG(CASE WHEN CAST(bb.STATUS AS VARCHAR) IN ('1','2','3','4','5') THEN 1.0 ELSE 0 END)
                       AS BB_LATE_MONTH_RATE,
                   COUNT(*) AS BB_N_MONTHS
            FROM "bureau_balance" bb JOIN "bureau" b USING (SK_ID_BUREAU)
            GROUP BY b.{cfg.id_col})""")
        joins.append(f"LEFT JOIN agg_bureau_balance USING ({cfg.id_col})")
        dictionary += [
            {"feature": "BB_LATE_MONTH_RATE", "source_table": "bureau_balance -> bureau", "join_key": "SK_ID_BUREAU, "
             + cfg.id_col, "definition": "Share of monthly bureau statuses 1-5 (days past due).", "sql": "see code"},
            {"feature": "BB_N_MONTHS", "source_table": "bureau_balance -> bureau", "join_key": "SK_ID_BUREAU, "
             + cfg.id_col, "definition": "Monthly bureau records across all bureau credits.", "sql": "COUNT(*)"}]
        join_summary.append({"table": "bureau_balance", "grain": CHILD_GRAIN["bureau_balance"],
                             "join": "JOIN bureau on SK_ID_BUREAU, GROUP BY SK_ID_CURR, LEFT JOIN",
                             "features_added": 2, "first_feature": "BB_N_MONTHS"})

    # Features that need the joined aggregates (credit history type).
    have = {d["feature"] for d in dictionary}
    post = []
    if "BUR_N_LOANS" in have:
        post.append(("CASE WHEN BUR_N_LOANS IS NULL THEN 1 ELSE 0 END", "FLAG_NO_BUREAU_HISTORY",
                     "1 if the applicant has no credit bureau record."))
    if "PREV_N_APPS" in have:
        post.append(("CASE WHEN PREV_N_APPS IS NULL THEN 1 ELSE 0 END", "FLAG_NO_PREVIOUS_HISTORY",
                     "1 if the applicant has no previous application with this lender."))
    if {"BUR_N_LOANS", "PREV_N_APPS"} <= have:
        post.append(("CASE WHEN BUR_N_LOANS IS NOT NULL AND PREV_N_APPS IS NOT NULL THEN 'Both' "
                     "WHEN BUR_N_LOANS IS NOT NULL THEN 'Bureau only' WHEN PREV_N_APPS IS NOT NULL "
                     "THEN 'Previous loans only' ELSE 'No history' END", "CREDIT_HISTORY_TYPE",
                     "Which credit history exists for the applicant (thin-file indicator)."))
    for e, a, d in post:
        dictionary.append({"feature": a, "source_table": "derived after join", "join_key": "-",
                           "definition": d, "sql": e})

    with_sql = ("WITH " + ", ".join(ctes)) if ctes else ""
    derived_sql = "".join(f", {e} AS {a}" for e, a, _ in derived)
    post_sql = "".join(f", {e} AS {a}" for e, a, _ in post)
    sql = (f"SELECT *{post_sql} FROM ({with_sql} SELECT *{derived_sql} "
           f"FROM \"application_train\" a {' '.join(joins)}) joined")
    df = con.execute(sql).df()

    n_app = con.execute('SELECT COUNT(*) FROM "application_train"').fetchall()[0][0]
    if len(df) != n_app:     # a LEFT JOIN on pre-aggregated tables must not add rows
        raise ValueError(f"Join changed the row count: {n_app} -> {len(df)}")
    js = pd.DataFrame(join_summary)
    if len(js):
        js["applicants_matched_pct"] = [round(float(df[f].notna().mean() * 100), 2) for f in js["first_feature"]]
    log(f"Feature engineering: {len(df):,} applicants, {df.shape[1]} columns "
        f"({len(dictionary)} engineered); row count unchanged by joins.")
    return df, pd.DataFrame(dictionary), js


# =========================================================================== #
# 4. TRANSFORMATION AND SPLIT
# =========================================================================== #
EXISTING_SENTINEL_FLAGS = {"DAYS_EMPLOYED": "FLAG_EMPLOYED_PLACEHOLDER"}


def is_cat(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s))


def transform_frame(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Model-ready raw frame: numeric -> float64 (nullable <NA> becomes NaN), text -> object with NaN.
    365243 in numeric columns -> missing, plus a Yes/No column COL_IS_365243 so the information is kept."""
    y = pd.to_numeric(df[cfg.target], errors="coerce").astype(int).to_numpy()
    X = pd.DataFrame(index=df.index)
    added = []
    for c in df.columns:
        if c in (cfg.target, cfg.id_col):
            continue
        s = df[c]
        if is_cat(s):
            X[c] = s.astype(object).where(s.notna(), np.nan).map(lambda v: v if v is np.nan else str(v))
            continue
        s = pd.to_numeric(s.astype(object).where(s.notna(), np.nan), errors="coerce").astype("float64")
        sent = s == SENTINEL
        if sent.any():
            s = s.where(~sent)
            if not (EXISTING_SENTINEL_FLAGS.get(c) in df.columns):
                X[f"{c}_IS_365243"] = np.where(sent, "Yes", "No").astype(object)
                added.append(f"{c}_IS_365243")
        X[c] = s
    return X, y, added


def split_data(y: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/test split (same default rate in both)."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=cfg.test_size, stratify=y, random_state=cfg.seed)
    return np.sort(tr), np.sort(te)


# =========================================================================== #
# 5. EXPLORATORY DATA ANALYSIS (tables; figures are in section 12)
# =========================================================================== #
def eda_summary(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, cfg: PipelineConfig) -> dict:
    """Target balance, missing values, numeric summary and a sample for distribution plots (training rows)."""
    Xtr = X.iloc[tr]
    miss = (Xtr.isna().mean() * 100).sort_values(ascending=False).rename("missing_pct").reset_index()
    miss.columns = ["feature", "missing_pct"]
    num = [c for c in Xtr.columns if not is_cat(Xtr[c])]
    desc = Xtr[num].describe(percentiles=[0.01, 0.5, 0.99]).T
    desc["skew"] = Xtr[num].skew()
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(len(tr), min(20_000, len(tr)), replace=False)
    sample = Xtr.iloc[pick].copy()
    sample[cfg.target] = y[tr][pick]
    return {"target_rate": float(y.mean()), "n_rows": len(y), "n_default": int(y.sum()),
            "missing": miss, "numeric_summary": desc.reset_index(names="feature"), "sample": sample}


# =========================================================================== #
# 6. FEATURE SELECTION (training rows only)
# =========================================================================== #
def fit_bin_spec(s: pd.Series, n_bins: int = 10, rare: float = 0.01):
    """Numeric: quantile bins. Categorical: categories under 1% grouped as Other. Missing = own bin (-1)."""
    if is_cat(s):
        share = s.value_counts(normalize=True, dropna=True)
        keep = [str(k) for k in share[share >= rare].index]
        return {"kind": "cat", "keep": keep,
                "labels": {**{i: k for i, k in enumerate(keep)}, len(keep): "Other", -1: "Missing"}}
    v = s.dropna().to_numpy(dtype=float)
    if v.size == 0:
        return None
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))
    if edges.size == 0:
        edges = np.array([np.median(v)])
    fmt = "{:,.4g}".format
    labels = {0: f"<= {fmt(edges[0])}", len(edges): f"> {fmt(edges[-1])}", -1: "Missing"}
    labels.update({i: f"{fmt(edges[i - 1])} to {fmt(edges[i])}" for i in range(1, len(edges))})
    return {"kind": "num", "edges": edges, "labels": labels}


def apply_bin_spec(s: pd.Series, spec: dict) -> np.ndarray:
    if spec["kind"] == "cat":
        lookup = {k: i for i, k in enumerate(spec["keep"])}
        codes = np.array([lookup.get(str(v), len(spec["keep"])) for v in s], dtype=int)
        codes[s.isna().to_numpy()] = -1
        return codes
    x = np.array(s, dtype=float)
    codes = np.searchsorted(spec["edges"], x, side="left").astype(int)
    codes[np.isnan(x)] = -1
    return codes


def woe_stats(codes: np.ndarray, y: np.ndarray):
    """Per bin: WOE = ln(%good / %bad) with 0.5 smoothing; IV = sum((%good - %bad) * WOE); mutual information."""
    t = pd.DataFrame({"b": codes, "y": y}).groupby("b")["y"].agg(n="size", bad="sum")
    t["good"] = t["n"] - t["bad"]
    k = len(t)
    dg = (t["good"] + 0.5) / (t["good"].sum() + 0.5 * k)
    db = (t["bad"] + 0.5) / (t["bad"].sum() + 0.5 * k)
    t["default_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(dg / db)
    t["iv_part"] = (dg - db) * t["woe"]
    n, p1 = t["n"].sum(), t["bad"].sum() / t["n"].sum()
    px_ = t["n"] / n
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(t["bad"] > 0, (t["bad"] / n) * np.log((t["bad"] / n) / (px_ * p1)), 0.0)
        b = np.where(t["good"] > 0, (t["good"] / n) * np.log((t["good"] / n) / (px_ * (1 - p1))), 0.0)
    return t, float(t["iv_part"].sum()), float(np.sum(a + b))


def woe_trend(t: pd.DataFrame) -> str:
    w = t.loc[t.index >= 0, "woe"].sort_index().to_numpy()
    if len(w) < 3:
        return "Too few bins"
    d = np.diff(w)
    return "Monotonic" if (d >= -1e-9).all() or (d <= 1e-9).all() else "Not monotonic (review)"


def select_features(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, added_flags: list[str],
                    cfg: PipelineConfig, log: Log = _print_log) -> dict:
    """Five-step funnel on training rows. Returns report, funnel, final list, WOE tables and redundancy pairs."""
    Xtr, ytr = X.iloc[tr], y[tr]
    rows = {c: {"feature": c, "type": "categorical" if is_cat(Xtr[c]) else "numeric",
                "added_365243_flag": c in added_flags, "dropped_at": "", "reason": ""} for c in X.columns}
    funnel = [("Candidates", len(rows))]

    # Step 1 - quality: constant or mostly-missing columns carry no usable signal.
    step1 = []
    for c in X.columns:
        miss = float(Xtr[c].isna().mean() * 100)
        rows[c]["missing_pct"] = round(miss, 2)
        if Xtr[c].nunique(dropna=True) <= 1:
            rows[c].update(dropped_at="1 Quality", reason="Constant (one value or empty)")
        elif miss > cfg.max_missing_pct:
            rows[c].update(dropped_at="1 Quality", reason=f"Over {cfg.max_missing_pct:.0f}% missing")
        else:
            step1.append(c)
    funnel.append(("1 Quality filter", len(step1)))

    # Step 2 - IV and WOE: predictive power on binned values (missing is its own bin).
    specs, tables, step2 = {}, {}, []
    for c in step1:
        spec = fit_bin_spec(Xtr[c], cfg.n_bins)
        if spec is None:
            rows[c].update(dropped_at="2 IV", reason="No values to bin")
            continue
        t, iv, mi = woe_stats(apply_bin_spec(Xtr[c], spec), ytr)
        t["bin"] = [spec["labels"].get(i, str(i)) for i in t.index]
        specs[c], tables[c] = spec, t
        rows[c].update(iv=round(iv, 4), mutual_info=round(mi, 5),
                       woe_trend=woe_trend(t) if spec["kind"] == "num" else "n/a (categories)",
                       iv_flag="Review: possible leakage" if iv > cfg.iv_leak else "")
        if iv < cfg.iv_min:
            rows[c].update(dropped_at="2 IV", reason=f"IV {iv:.3f} below {cfg.iv_min}")
        elif iv > cfg.iv_leak and cfg.drop_leak:
            rows[c].update(dropped_at="2 IV", reason=f"IV {iv:.2f} above {cfg.iv_leak} (leakage)")
        else:
            step2.append(c)
    funnel.append(("2 IV and WOE", len(step2)))

    # Step 3 - Spearman (monotonic link) OR mutual information (any shape, also categories).
    rng = np.random.default_rng(cfg.seed)
    pick = rng.choice(len(tr), min(cfg.selection_sample, len(tr)), replace=False)
    sample, ys = Xtr.iloc[pick], pd.Series(ytr[pick], index=Xtr.index[pick])
    num2 = [c for c in step2 if not is_cat(Xtr[c])]
    sp = sample[num2].rank().corrwith(ys.rank()) if num2 else pd.Series(dtype=float)
    step3 = []
    for c in step2:
        rho = sp.get(c, np.nan)
        rows[c]["spearman"] = round(float(rho), 4) if pd.notna(rho) else None
        if (pd.notna(rho) and abs(rho) >= cfg.spearman_min) or rows[c]["mutual_info"] >= cfg.mi_min:
            step3.append(c)
        else:
            rows[c].update(dropped_at="3 Spearman/MI",
                           reason=f"|Spearman| < {cfg.spearman_min} and MI < {cfg.mi_min}")
    funnel.append(("3 Spearman and mutual information", len(step3)))

    # Step 4 - redundancy: |rank correlation| > corr_max -> keep the higher-IV feature.
    # Business exclusions (case-insensitive) take no part in the redundancy contest, so excluding
    # EXT_SOURCE_MEAN does not leave EXT_SOURCE_1/2/3 dropped as "redundant" with a feature that is gone.
    excl = {e.strip().upper() for e in cfg.business_exclude}
    num3 = [c for c in step3 if not is_cat(Xtr[c]) and c.upper() not in excl]
    pairs = []
    corr = pd.DataFrame()
    if len(num3) > 1:
        corr = sample[num3].rank().corr()
        cm = corr.abs()
        upper = cm.where(np.triu(np.ones(cm.shape, dtype=bool), k=1)).stack()
        for (a, b), r in upper[upper > cfg.corr_max].sort_values(ascending=False).items():
            if rows[a]["dropped_at"] or rows[b]["dropped_at"]:
                continue
            if abs(rows[a]["iv"] - rows[b]["iv"]) < 1e-6:   # tie: keep the readable one (AGE_YEARS over DAYS_BIRTH)
                lose, win = (a, b) if a.startswith("DAYS_") and not b.startswith("DAYS_") else (b, a)
            else:
                lose, win = (a, b) if rows[a]["iv"] < rows[b]["iv"] else (b, a)
            rows[lose].update(dropped_at="4 Redundancy", reason=f"Correlation {r:.2f} with {win} (higher IV)")
            pairs.append({"kept": win, "dropped": lose, "correlation": round(float(r), 3),
                          "iv_kept": rows[win]["iv"], "iv_dropped": rows[lose]["iv"]})
    step4 = [c for c in step3 if not rows[c]["dropped_at"]]
    funnel.append(("4 Redundancy check", len(step4)))

    # Step 5 - business sense: remove protected / non-usable fields; keep fields the business needs.
    final = [c for c in step4 if c.upper() not in excl]
    for c in step4:
        if c.upper() in excl:
            rows[c].update(dropped_at="5 Business", reason="Excluded in business review (e.g. fair lending)")
    by_upper = {c.upper(): c for c in rows}
    for c in (by_upper.get(f.strip().upper()) for f in cfg.business_force_include):
        if c and c not in final and c in step1 and c.upper() not in excl:
            final.append(c)
            rows[c].update(dropped_at="", reason=f"Re-added in business review (was: {rows[c]['reason'] or 'kept'})")
    funnel.append(("5 Business sense check", len(final)))
    missing = [e for e in cfg.business_exclude if e.strip().upper() not in by_upper]
    if missing:
        log(f"Business exclude: not found among features (check spelling): {', '.join(missing)}")

    report = pd.DataFrame(rows.values())
    report["selected"] = report["feature"].isin(final)
    log("Feature selection: " + " -> ".join(f"{s}: {n}" for s, n in funnel))
    return {"report": report, "funnel": funnel, "final": final, "specs": specs, "tables": tables,
            "pairs": pd.DataFrame(pairs), "corr": corr}


# =========================================================================== #
# 7. PREPROCESSING PER MODEL
# =========================================================================== #
class ClipLogTransformer(BaseEstimator, TransformerMixin):
    """Winsorize each numeric column at training quantiles, then log1p strongly right-skewed non-negative
    columns. Stops a few huge incomes from squeezing everyone else into 0.00-0.01 after MinMax scaling."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99, skew_threshold: float = 2.0):
        self.lower, self.upper, self.skew_threshold = lower, upper, skew_threshold

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        A = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(A, self.lower, axis=0)
        self.hi_ = np.nanquantile(A, self.upper, axis=0)
        C = np.clip(A, self.lo_, self.hi_)
        skew = pd.DataFrame(C).skew().to_numpy()
        self.log_ = (np.nan_to_num(self.lo_, nan=-1) >= 0) & (np.nan_to_num(skew) > self.skew_threshold)
        return self

    def transform(self, X):
        A = np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
        A[:, self.log_] = np.log1p(A[:, self.log_])
        return A

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)


def lr_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Numeric: clip + log -> median impute (+ missing indicator) -> MinMax [0, 1].
    Categorical: 'Missing' fill -> one-hot (categories under 1% grouped as infrequent)."""
    num = Pipeline([("clip_log", ClipLogTransformer()),
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("minmax", MinMaxScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)], remainder="drop")


def prepare_for(model: str, X: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Model-specific view of the raw frame.
    LR: unchanged (its sklearn pipeline imputes, scales and encodes).
    XGBoost: categories as pandas Categorical with the training category list (unseen -> missing).
    CatBoost: categories as strings with 'Missing' (CatBoost cannot take NaN in category columns)."""
    X = X[state["features"]].copy()
    if model == XGB:
        for c in state["cat_cols"]:
            X[c] = pd.Categorical(X[c], categories=state["categories"][c])
    elif model == CB:
        for c in state["cat_cols"]:
            X[c] = X[c].where(X[c].notna(), "Missing").astype(str)
    return X


class CatBoostSK(ClassifierMixin, BaseEstimator):
    """Thin scikit-learn wrapper. CatBoostClassifier itself cannot be cloned by recent scikit-learn when
    cat_features is set, which breaks RandomizedSearchCV; this wrapper builds the model inside fit()."""

    def __init__(self, cat_features=None, iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                 random_strength=1.0, bagging_temperature=1.0, scale_pos_weight=1.0, random_seed=42,
                 thread_count=-1):
        self.cat_features, self.iterations, self.learning_rate, self.depth = cat_features, iterations, learning_rate, depth
        self.l2_leaf_reg, self.random_strength, self.bagging_temperature = l2_leaf_reg, random_strength, bagging_temperature
        self.scale_pos_weight, self.random_seed, self.thread_count = scale_pos_weight, random_seed, thread_count

    def fit(self, X, y):
        self.model_ = CatBoostClassifier(
            cat_features=list(self.cat_features) if self.cat_features else None, iterations=int(self.iterations),
            learning_rate=float(self.learning_rate), depth=int(self.depth), l2_leaf_reg=float(self.l2_leaf_reg),
            random_strength=float(self.random_strength), bagging_temperature=float(self.bagging_temperature),
            scale_pos_weight=float(self.scale_pos_weight), random_seed=self.random_seed,
            thread_count=self.thread_count, eval_metric="AUC", verbose=0, allow_writing_files=False)
        self.model_.fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


# =========================================================================== #
# 8. HYPERPARAMETER TUNING (stratified k-fold cross-validation)
# =========================================================================== #
def base_estimator(model: str, state: dict, cfg: PipelineConfig, spw: float):
    if model == LR:
        return Pipeline([("prep", lr_preprocessor(state["num_cols"], state["cat_cols"])),
                         ("clf", LogisticRegression(max_iter=3000, solver="lbfgs",
                                                    class_weight="balanced" if cfg.class_balance else None))])
    if model == XGB:
        return xgb.XGBClassifier(tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                                 eval_metric="auc", scale_pos_weight=spw, random_state=cfg.seed, n_jobs=-1)
    return CatBoostSK(cat_features=tuple(state["cat_cols"]), scale_pos_weight=spw, random_seed=cfg.seed)


SEARCH_SPACES = {
    LR: {"clf__C": loguniform(1e-3, 10)},
    XGB: {"n_estimators": randint(200, 800), "learning_rate": loguniform(0.02, 0.15),
          "max_depth": randint(3, 8), "min_child_weight": randint(1, 60), "subsample": uniform(0.6, 0.4),
          "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(0.5, 20), "gamma": uniform(0, 2)},
    CB: {"iterations": randint(300, 900), "learning_rate": loguniform(0.02, 0.15), "depth": randint(4, 9),
         "l2_leaf_reg": loguniform(1, 20), "random_strength": uniform(0, 2), "bagging_temperature": uniform(0, 1)},
}


def tune_model(model: str, X_tr: pd.DataFrame, y_tr: np.ndarray, state: dict, cfg: PipelineConfig,
               log: Log = _print_log) -> dict:
    """RandomizedSearchCV on (a stratified sample of) the training rows, scored by ROC AUC."""
    if len(y_tr) > cfg.tune_sample:
        idx, _ = train_test_split(np.arange(len(y_tr)), train_size=cfg.tune_sample, stratify=y_tr,
                                  random_state=cfg.seed)
    else:
        idx = np.arange(len(y_tr))
    Xs, ys = prepare_for(model, X_tr.iloc[idx], state), y_tr[idx]
    spw = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)) if cfg.class_balance else 1.0
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    search = RandomizedSearchCV(base_estimator(model, state, cfg, spw), SEARCH_SPACES[model],
                                n_iter=cfg.n_iter, scoring="roc_auc", cv=cv, refit=False,
                                random_state=cfg.seed, n_jobs=1, return_train_score=True, error_score="raise")
    t0 = time.time()
    search.fit(Xs, ys)
    cvr = pd.DataFrame(search.cv_results_)
    best = int(search.best_index_)
    params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    log(f"{model}: best CV AUC {cvr.loc[best, 'mean_test_score']:.4f} +/- {cvr.loc[best, 'std_test_score']:.4f} "
        f"({cfg.n_iter} candidates x {cfg.cv_folds} folds on {len(ys):,} rows, {time.time() - t0:.0f}s)")
    keep = ["rank_test_score", "mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time", "params"]
    table = cvr[keep].sort_values("rank_test_score").copy()
    table["params"] = table["params"].map(lambda d: json.dumps({k: (round(v, 4) if isinstance(v, float) else
                                                                    (v.item() if hasattr(v, "item") else v))
                                                                for k, v in d.items()}))
    return {"best_params": params, "cv_auc_mean": float(cvr.loc[best, "mean_test_score"]),
            "cv_auc_std": float(cvr.loc[best, "std_test_score"]),
            "cv_fold_auc": [float(cvr.loc[best, f"split{i}_test_score"]) for i in range(cfg.cv_folds)],
            "cv_table": table, "spw": spw, "tune_rows": len(ys)}


# =========================================================================== #
# 9. FINAL FIT AND EVALUATION
# =========================================================================== #
def fit_final(model: str, X_tr: pd.DataFrame, y_tr: np.ndarray, state: dict, cfg: PipelineConfig, tuned: dict):
    """Refit with the best parameters on the full training set."""
    est = base_estimator(model, state, cfg, tuned["spw"])
    est.set_params(**tuned["best_params"])
    est.fit(prepare_for(model, X_tr, state), y_tr)
    return est


def predict_proba(result: dict, model: str, X_raw: pd.DataFrame) -> np.ndarray:
    return result["models"][model].predict_proba(prepare_for(model, X_raw, result["state"]))[:, 1]


def score_metrics(y, p) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": float(np.max(tpr - fpr)),
            "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Log loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))}


def gains_table(y, p, n_bands: int = 10) -> pd.DataFrame:
    """Applicants ranked by predicted risk in equal bands (1 = riskiest)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["band"] = pd.qcut(d["p"].rank(method="first", ascending=False), n_bands, labels=range(1, n_bands + 1))
    t = d.groupby("band", observed=True).agg(applicants=("y", "size"), defaults=("y", "sum"),
                                             avg_predicted=("p", "mean"), min_score=("p", "min")).reset_index()
    t["default_rate"] = t["defaults"] / t["applicants"]
    t["cum_defaults_captured_pct"] = t["defaults"].cumsum() / t["defaults"].sum() * 100
    t["lift"] = t["default_rate"] / d["y"].mean()
    return t


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    return d.groupby("bin").agg(avg_predicted=("p", "mean"), actual_rate=("y", "mean"), n=("y", "size")).reset_index()


def threshold_summary(y, p, decline_pct: float) -> dict:
    """Decline the riskiest decline_pct% of applicants: what is caught and what is lost."""
    cut = np.quantile(p, 1 - decline_pct / 100)
    dec = p >= cut
    y = np.asarray(y)
    tp, fp = int((dec & (y == 1)).sum()), int((dec & (y == 0)).sum())
    fn, tn = int((~dec & (y == 1)).sum()), int((~dec & (y == 0)).sum())
    return {"cutoff": float(cut), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "defaults_caught": tp / max(tp + fn, 1), "good_declined": fp / max(fp + tn, 1),
            "approved_default_rate": fn / max(fn + tn, 1), "base_rate": float(y.mean())}


# =========================================================================== #
# 10. EXPLAINABILITY (SHAP for every model, partial dependence)
# =========================================================================== #
def _lr_feature_map(prep: ColumnTransformer, num_cols: list[str], cat_cols: list[str]) -> list[str]:
    """Original feature behind each transformed LR column (one-hot and missing-indicator columns map back)."""
    out = []
    for name in prep.get_feature_names_out():
        part, rest = name.split("__", 1)
        if part == "num":
            out.append(rest.replace("missingindicator_", "", 1))
        else:
            out.append(max((c for c in cat_cols if rest.startswith(c + "_")), key=len, default=rest))
    return out


def shap_values(result: dict, model: str, Xs_raw: pd.DataFrame, X_bg_raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-row contributions in log-odds, one column per original feature, plus the base value per row.
    XGBoost: TreeSHAP (pred_contribs). CatBoost: ShapValues. LR: exact linear SHAP coef * (x - mean(x))."""
    state, est = result["state"], result["models"][model]
    feats = state["features"]
    Xp = prepare_for(model, Xs_raw, state)
    if model == XGB:
        c = est.get_booster().predict(xgb.DMatrix(Xp, enable_categorical=True), pred_contribs=True)
        return pd.DataFrame(c[:, :-1], columns=feats, index=Xs_raw.index), c[:, -1]
    if model == CB:
        c = est.model_.get_feature_importance(Pool(Xp, cat_features=state["cat_cols"]), type="ShapValues")
        return pd.DataFrame(c[:, :-1], columns=feats, index=Xs_raw.index), c[:, -1]
    prep, clf = est.named_steps["prep"], est.named_steps["clf"]
    Z = prep.transform(Xp)
    mu = prep.transform(prepare_for(model, X_bg_raw, state)).mean(axis=0)
    contrib = (Z - mu) * clf.coef_[0]
    owners = _lr_feature_map(prep, state["num_cols"], state["cat_cols"])
    sv = pd.DataFrame(contrib, columns=owners, index=Xs_raw.index).T.groupby(level=0).sum().T
    base = float(clf.intercept_[0] + mu @ clf.coef_[0])
    return sv.reindex(columns=feats, fill_value=0.0), np.full(len(Xs_raw), base)


def lr_coefficients(result: dict) -> pd.DataFrame:
    est = result["models"].get(LR)
    if est is None:
        return pd.DataFrame()
    prep, clf = est.named_steps["prep"], est.named_steps["clf"]
    names = prep.get_feature_names_out()
    owners = _lr_feature_map(prep, result["state"]["num_cols"], result["state"]["cat_cols"])
    t = pd.DataFrame({"model_column": names, "feature": owners, "coefficient": clf.coef_[0]})
    t["odds_ratio_0_to_1"] = np.exp(t["coefficient"])          # inputs are MinMax-scaled to [0, 1]
    return t.sort_values("coefficient", key=abs, ascending=False)


def partial_dependence(result: dict, model: str, feature: str, n_rows: int = 500, grid_points: int = 20) -> pd.DataFrame:
    """Average predicted default when every sampled applicant is given each grid value of `feature`."""
    X = result["X_test_sample"]
    X = X.sample(min(n_rows, len(X)), random_state=0)
    s = X[feature]
    if feature in result["state"]["cat_cols"]:
        grid = list(s.dropna().value_counts().index[:15])
    else:
        v = s.dropna().to_numpy(dtype=float)
        grid = list(np.unique(np.quantile(v, np.linspace(0.02, 0.98, grid_points)))) if v.size else []
    rows = []
    for g in grid:
        Xg = X.copy()
        Xg[feature] = g
        p = predict_proba(result, model, Xg)
        rows.append({"value": g, "avg_predicted_default": float(p.mean())})
    return pd.DataFrame(rows)


# =========================================================================== #
# RUN EVERYTHING IN ORDER
# =========================================================================== #
def run_pipeline(cfg: PipelineConfig | None = None, log: Log = _print_log, save: bool = True) -> dict:
    cfg = cfg or PipelineConfig()
    t0 = time.time()
    models = [m for m in cfg.models if (m == LR) or (m == XGB and XGB_OK) or (m == CB and CATBOOST_OK)]
    skipped = [m for m in cfg.models if m not in models]
    if skipped:
        log(f"Not installed, skipped: {', '.join(skipped)}")

    # 1-2. Load and profile
    con, tables = connect(cfg.parquet_dir)
    table_profile = profile_tables(con, tables)
    log(f"Loaded {len(tables)} tables: {', '.join(tables)}")

    # 3. Feature engineering
    df, dictionary, join_summary = engineer_features(con, tables, cfg, log)
    column_profile = profile_columns(df)

    # 4. Transformation and split
    X, y, added = transform_frame(df, cfg)
    tr, te = split_data(y, cfg)
    log(f"Split: {len(tr):,} train / {len(te):,} test, default rate {y[tr].mean():.2%} / {y[te].mean():.2%}; "
        f"{len(added)} placeholder flag(s) added")

    # 5. EDA tables
    eda = eda_summary(X, y, tr, cfg)

    # 6. Feature selection
    sel = select_features(X, y, tr, added, cfg, log)
    feats = sel["final"]
    cat_cols = [c for c in feats if is_cat(X[c])]
    num_cols = [c for c in feats if c not in cat_cols]
    state = {"features": feats, "cat_cols": cat_cols, "num_cols": num_cols,
             "categories": {c: sorted(X[c].iloc[tr].dropna().unique().tolist()) for c in cat_cols}}
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y[tr], y[te]

    # 8-9. Tune, refit, evaluate
    result = {"config": asdict(cfg), "state": state, "models": {}, "tuning": {}, "metrics": {}, "p_test": {},
              "table_profile": table_profile, "column_profile": column_profile, "dictionary": dictionary,
              "join_summary": join_summary, "eda": eda, "selection": sel, "y_test": y_te,
              "ids_test": df[cfg.id_col].to_numpy()[te] if cfg.id_col in df else te,
              "sizes": {"train": len(tr), "test": len(te)}}
    for m in models:
        tuned = tune_model(m, X_tr, y_tr, state, cfg, log)
        est = fit_final(m, X_tr, y_tr, state, cfg, tuned)
        result["models"][m], result["tuning"][m] = est, tuned
        p_tr, p_te = predict_proba(result, m, X_tr), predict_proba(result, m, X_te)
        result["metrics"][m] = {"Train": score_metrics(y_tr, p_tr), "Test": score_metrics(y_te, p_te)}
        result["p_test"][m] = p_te
        log(f"{m}: train AUC {result['metrics'][m]['Train']['AUC']:.4f}, "
            f"test AUC {result['metrics'][m]['Test']['AUC']:.4f}")

    # 10. Explainability on a test sample
    rng = np.random.default_rng(cfg.seed)
    s_idx = rng.choice(len(te), min(cfg.shap_sample, len(te)), replace=False)
    Xs = X_te.iloc[s_idx]
    bg = X_tr.sample(min(5_000, len(X_tr)), random_state=cfg.seed)
    result["X_test_sample"], result["y_test_sample"] = Xs, y_te[s_idx]
    result["shap"], result["shap_base"] = {}, {}
    for m in result["models"]:
        result["shap"][m], result["shap_base"][m] = shap_values(result, m, Xs, bg)
    result["lr_coefficients"] = lr_coefficients(result)
    result["comparison"] = comparison_table(result)
    result["runtime_sec"] = round(time.time() - t0, 1)
    log(f"Done in {result['runtime_sec']}s")

    # 11. Save
    if save:
        save_result(result, cfg.output_dir, log)
    return result


def comparison_table(result: dict) -> pd.DataFrame:
    rows = []
    for m, mt in result["metrics"].items():
        t = result["tuning"][m]
        rows.append({"model": m, "cv_auc_mean": t["cv_auc_mean"], "cv_auc_std": t["cv_auc_std"],
                     "train_auc": mt["Train"]["AUC"], **{f"test_{k}": v for k, v in mt["Test"].items()},
                     "overfit_gap": mt["Train"]["AUC"] - mt["Test"]["AUC"],
                     "best_params": json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                for k, v in t["best_params"].items()})})
    return pd.DataFrame(rows).sort_values("test_AUC", ascending=False)


# =========================================================================== #
# 11. SAVING OUTPUTS
# =========================================================================== #
def save_result(result: dict, output_dir: str, log: Log = _print_log) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, out / "pipeline_result.joblib")
    result["selection"]["report"].to_csv(out / "feature_selection_report.csv", index=False)
    result["dictionary"].to_csv(out / "feature_dictionary.csv", index=False)
    result["comparison"].to_csv(out / "model_comparison.csv", index=False)
    pd.concat([t["cv_table"].assign(model=m) for m, t in result["tuning"].items()]).to_csv(
        out / "cv_results.csv", index=False)
    preds = pd.DataFrame({"id": result["ids_test"], "TARGET": result["y_test"],
                          **{f"p_{m.lower().replace(' ', '_')}": p for m, p in result["p_test"].items()}})
    preds.to_csv(out / "test_predictions.csv", index=False)
    imp = pd.concat([v.abs().mean().rename(m) for m, v in result["shap"].items()], axis=1)
    imp.rename_axis("feature").reset_index().to_csv(out / "shap_importance.csv", index=False)
    if len(result["lr_coefficients"]):
        result["lr_coefficients"].to_csv(out / "lr_coefficients.csv", index=False)
    log(f"Saved results to {out.resolve()}")


def load_result(output_dir: str = "outputs") -> dict:
    return joblib.load(Path(output_dir) / "pipeline_result.joblib")


# =========================================================================== #
# 12. PLOTS (Plotly figures)
# =========================================================================== #
def _px():
    import plotly.express as px
    import plotly.graph_objects as go
    return px, go


def fig_missing(result: dict, top: int = 30):
    px, _ = _px()
    m = result["eda"]["missing"].head(top).iloc[::-1]
    return px.bar(m, x="missing_pct", y="feature", orientation="h", height=650,
                  title=f"Most-missing columns (training rows, top {top})",
                  labels={"missing_pct": "% missing", "feature": ""}, color_discrete_sequence=["#4A90C2"])


def fig_distribution(result: dict, feature: str):
    """Histogram of a feature split by default / no default (training sample)."""
    px, _ = _px()
    s = result["eda"]["sample"]
    tgt = result["config"]["target"]
    d = s[[feature, tgt]].dropna().copy()
    d["outcome"] = np.where(d[tgt] == 1, "Default", "No default")
    if feature in result["state"]["cat_cols"] or is_cat(s[feature]):
        r = d.groupby(feature)[tgt].agg(["mean", "size"]).reset_index().sort_values("mean")
        return px.bar(r, x=feature, y="mean", text=r["size"], title=f"Default rate by {feature}",
                      labels={"mean": "Default rate"}, color_discrete_sequence=["#E0A526"])
    lo, hi = d[feature].quantile([0.01, 0.99])
    d = d[d[feature].between(lo, hi)]
    return px.histogram(d, x=feature, color="outcome", histnorm="probability density", barmode="overlay",
                        nbins=50, opacity=0.6, title=f"{feature}: distribution by outcome (1st-99th pct)",
                        color_discrete_map={"Default": "#C0392B", "No default": "#4A90C2"})


def fig_woe(result: dict, feature: str):
    """Default rate and WOE by bin - the chart behind the IV number."""
    _, go = _px()
    from plotly.subplots import make_subplots
    t = result["selection"]["tables"][feature].reset_index()
    t = pd.concat([t[t["b"] >= 0].sort_values("b"), t[t["b"] < 0]])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=t["bin"], y=t["default_rate"], name="Default rate", marker_color="#E0A526")
    fig.add_scatter(x=t["bin"], y=t["woe"], name="WOE", mode="lines+markers", line=dict(color="#14213D"),
                    secondary_y=True)
    row = result["selection"]["report"].set_index("feature").loc[feature]
    fig.update_layout(title=f"{feature}: IV {row['iv']:.3f}, {row.get('woe_trend', '')}", height=420,
                      legend=dict(orientation="h", y=-0.25))
    fig.update_yaxes(title_text="Default rate", tickformat=".0%", secondary_y=False)
    fig.update_yaxes(title_text="WOE = ln(%good / %bad)", secondary_y=True)
    return fig


def fig_iv(result: dict, top: int = 30):
    px, _ = _px()
    r = result["selection"]["report"].dropna(subset=["iv"]).sort_values("iv", ascending=False).head(top)
    r = r.assign(status=np.where(r["selected"], "Selected", "Dropped")).iloc[::-1]
    fig = px.bar(r, x="iv", y="feature", color="status", orientation="h", height=700,
                 color_discrete_map={"Selected": "#14213D", "Dropped": "#BBBBBB"},
                 title=f"Information value (top {top})", labels={"iv": "IV", "feature": ""})
    cfg = result["config"]
    fig.add_vline(x=cfg["iv_min"], line_dash="dash", annotation_text=f"min {cfg['iv_min']}")
    fig.add_vline(x=cfg["iv_leak"], line_dash="dot", line_color="red", annotation_text="leakage review")
    return fig


def fig_funnel(result: dict):
    _, go = _px()
    f = result["selection"]["funnel"]
    fig = go.Figure(go.Funnel(y=[s for s, _ in f], x=[n for _, n in f], textinfo="value",
                              marker={"color": ["#14213D"] + ["#E0A526"] * (len(f) - 2) + ["#4A90C2"]}))
    fig.update_layout(title="Feature selection funnel", height=420)
    return fig


def fig_corr(result: dict):
    px, _ = _px()
    c = result["selection"]["corr"]
    keep = [x for x in c.columns if x in result["state"]["features"]]
    return px.imshow(c.loc[keep, keep], color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=700,
                     title="Spearman correlation among selected numeric features")


def fig_roc(result: dict):
    _, go = _px()
    fig = go.Figure()
    for m, p in result["p_test"].items():
        fpr, tpr, _ = roc_curve(result["y_test"], p)
        fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=MODEL_COLORS[m], width=3),
                        name=f"{m} (AUC {result['metrics'][m]['Test']['AUC']:.3f})")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
    fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", height=450, legend=dict(orientation="h", y=-0.2))
    return fig


def fig_capture(result: dict):
    px, _ = _px()
    rows = []
    for m, p in result["p_test"].items():
        g = gains_table(result["y_test"], p)
        rows += [{"model": m, "riskiest": f"{k * 10}%", "caught": g.iloc[k - 1]["cum_defaults_captured_pct"] / 100}
                 for k in (1, 2, 3)]
    d = pd.DataFrame(rows)
    fig = px.bar(d, x="riskiest", y="caught", color="model", barmode="group", color_discrete_map=MODEL_COLORS,
                 text=d["caught"].map("{:.0%}".format), title="Share of defaults caught in the riskiest applicants",
                 labels={"riskiest": "Riskiest share of applicants", "caught": "Defaults caught"}, height=450)
    fig.update_yaxes(tickformat=".0%")
    return fig


def fig_calibration(result: dict):
    _, go = _px()
    fig = go.Figure()
    for m, p in result["p_test"].items():
        c = calibration_table(result["y_test"], p)
        fig.add_scatter(x=c["avg_predicted"], y=c["actual_rate"], mode="lines+markers", name=m,
                        line=dict(color=MODEL_COLORS[m]))
    mx = max(float(np.max(p)) for p in result["p_test"].values())
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color="grey"))
    fig.update_layout(title="Calibration: predicted vs actual default rate (deciles)", height=450,
                      xaxis_title="Average predicted", yaxis_title="Actual default rate")
    return fig


def fig_cv(result: dict):
    px, _ = _px()
    d = pd.DataFrame([{"model": m, "fold": i + 1, "AUC": a} for m, t in result["tuning"].items()
                      for i, a in enumerate(t["cv_fold_auc"])])
    return px.strip(d, x="model", y="AUC", color="model", color_discrete_map=MODEL_COLORS, height=400,
                    title="Cross-validation AUC per fold (best parameters)")


def fig_shap_bar(result: dict, model: str, top: int = 20):
    px, _ = _px()
    imp = result["shap"][model].abs().mean().sort_values(ascending=False).head(top).iloc[::-1]
    return px.bar(x=imp.values, y=imp.index, orientation="h", height=600, color_discrete_sequence=[MODEL_COLORS[model]],
                  title=f"{model}: mean |SHAP| (log-odds)", labels={"x": "Mean |SHAP|", "y": ""})


def fig_shap_beeswarm(result: dict, model: str, top: int = 15):
    """Each dot is an applicant: position = SHAP impact, colour = feature value (low blue -> high red)."""
    px, _ = _px()
    sv, X = result["shap"][model], result["X_test_sample"]
    feats = sv.abs().mean().sort_values(ascending=False).head(top).index[::-1]
    rows = []
    for f in feats:
        v = X[f]
        col = pd.Series(np.nan, index=v.index) if is_cat(v) else v.rank(pct=True)
        rows.append(pd.DataFrame({"feature": f, "shap": sv[f].to_numpy(), "value_pct": col.to_numpy()}))
    d = pd.concat(rows)
    fig = px.scatter(d, x="shap", y="feature", color="value_pct",
                     color_continuous_scale="RdBu_r", height=650, opacity=0.6,
                     title=f"{model}: SHAP summary (colour = feature value percentile; grey = category)")
    fig.add_vline(x=0, line_color="grey")
    return fig


def fig_waterfall(result: dict, model: str, row: int, top: int = 12):
    """One applicant: base value + each feature's push = predicted log-odds."""
    _, go = _px()
    sv = result["shap"][model].iloc[row]
    base = float(result["shap_base"][model][row])
    order = sv.abs().sort_values(ascending=False)
    main, rest = order.index[:top], order.index[top:]
    X = result["X_test_sample"].iloc[row]
    labels = [f"{f} = {X[f]:.4g}" if isinstance(X[f], (int, float, np.floating)) and pd.notna(X[f])
              else f"{f} = {X[f]}" for f in main]
    vals = [float(sv[f]) for f in main]
    if len(rest):
        labels.append(f"{len(rest)} other features")
        vals.append(float(sv[rest].sum()))
    total = base + sum(vals)
    fig = go.Figure(go.Waterfall(orientation="h", y=["Base (average)"] + labels + ["Prediction"],
                                 x=[base] + vals + [total], measure=["absolute"] + ["relative"] * len(vals) + ["total"],
                                 increasing={"marker": {"color": "#C0392B"}}, decreasing={"marker": {"color": "#1F7A6B"}},
                                 totals={"marker": {"color": "#14213D"}}))
    fig.update_layout(title=f"{model}: why this applicant scores {1 / (1 + np.exp(-total)):.1%} "
                            f"(log-odds; red raises risk)", height=550, yaxis=dict(autorange="reversed"))
    return fig


def fig_pdp(result: dict, model: str, feature: str):
    px, _ = _px()
    d = partial_dependence(result, model, feature)
    kind = px.bar if feature in result["state"]["cat_cols"] else px.line
    fig = kind(d, x="value", y="avg_predicted_default", title=f"{model}: partial dependence of {feature}",
               labels={"value": feature, "avg_predicted_default": "Average predicted default"}, height=420)
    fig.update_yaxes(tickformat=".1%")
    return fig


# =========================================================================== #
# 13. STREAMLIT VIEW
# =========================================================================== #
def render_dashboard(result: dict) -> None:
    """Tabs over a pipeline result. Call from any Streamlit page."""
    import streamlit as st
    cfg = result["config"]
    models = list(result["models"])
    tabs = st.tabs(["1 Data", "2 Feature engineering", "3 Exploration", "4 Feature selection",
                    "5 Train and tune", "6 Test and compare", "7 SHAP", "8 Decision threshold"])

    with tabs[0]:
        e = result["eda"]
        c = st.columns(4)
        c[0].metric("Applicants", f"{e['n_rows']:,}")
        c[1].metric("Defaults", f"{e['n_default']:,}")
        c[2].metric("Default rate", f"{e['target_rate']:.2%}")
        c[3].metric("Train / test", f"{result['sizes']['train']:,} / {result['sizes']['test']:,}")
        st.dataframe(result["table_profile"], hide_index=True, width="stretch")
        st.markdown("**Column profile (after feature engineering)**")
        st.dataframe(result["column_profile"], hide_index=True, width="stretch", height=380)

    with tabs[1]:
        st.markdown("Child tables are grouped to one row per applicant, then LEFT JOINed on SK_ID_CURR, "
                    "so the applicant row count never changes.")
        st.dataframe(result["join_summary"], hide_index=True, width="stretch")
        st.dataframe(result["dictionary"], hide_index=True, width="stretch", height=420)

    with tabs[2]:
        st.plotly_chart(fig_missing(result), width="stretch", key="pl_missing")
        cols = [c for c in result["eda"]["sample"].columns if c != cfg["target"]]
        default = result["state"]["features"][0] if result["state"]["features"] else cols[0]
        f = st.selectbox("Feature", cols, index=cols.index(default), key="pl_dist_f")
        st.plotly_chart(fig_distribution(result, f), width="stretch", key="pl_dist")
        st.markdown("**Numeric summary (training rows)**")
        st.dataframe(result["eda"]["numeric_summary"].round(3), hide_index=True, width="stretch", height=360)

    with tabs[3]:
        sel = result["selection"]
        a, b = st.columns(2)
        a.plotly_chart(fig_funnel(result), width="stretch", key="pl_funnel")
        b.plotly_chart(fig_iv(result), width="stretch", key="pl_iv")
        st.markdown("**Numbers for the slide:** " + " -> ".join(f"{s}: **{n}**" for s, n in sel["funnel"]))
        woe_feats = list(sel["tables"])
        f = st.selectbox("WOE chart for", woe_feats, key="pl_woe_f")
        st.plotly_chart(fig_woe(result, f), width="stretch", key="pl_woe")
        if len(sel["pairs"]):
            st.markdown("**Step 4 redundancy decisions**")
            st.dataframe(sel["pairs"], hide_index=True, width="stretch")
        if len(sel["corr"]):
            st.plotly_chart(fig_corr(result), width="stretch", key="pl_corr")
        st.markdown("**Every candidate and where it was dropped**")
        st.dataframe(sel["report"].sort_values(["selected", "iv"], ascending=[False, False]),
                     hide_index=True, width="stretch", height=420)

    with tabs[4]:
        st.markdown(f"Random search: **{cfg['n_iter']}** candidates per model, **{cfg['cv_folds']}-fold** "
                    f"stratified CV, scored by ROC AUC, on up to {cfg['tune_sample']:,} training rows. "
                    "The best parameters are refitted on the full training set.")
        st.plotly_chart(fig_cv(result), width="stretch", key="pl_cv")
        for m in models:
            t = result["tuning"][m]
            with st.expander(f"{m}: CV AUC {t['cv_auc_mean']:.4f} +/- {t['cv_auc_std']:.4f}"):
                st.json(t["best_params"])
                st.dataframe(t["cv_table"], hide_index=True, width="stretch")
        if len(result["lr_coefficients"]):
            st.markdown("**Logistic regression coefficients** (inputs MinMax-scaled to 0-1, so a coefficient is "
                        "the change in log-odds from the lowest to the highest clipped value)")
            st.dataframe(result["lr_coefficients"].round(4), hide_index=True, width="stretch", height=360)

    with tabs[5]:
        comp = result["comparison"]
        cols = st.columns(len(comp))
        for col, (_, r) in zip(cols, comp.iterrows()):
            col.metric(f"{r['model']} test AUC", f"{r['test_AUC']:.3f}", f"gap {r['overfit_gap']:+.3f} vs train",
                       delta_color="off")
        st.dataframe(comp.drop(columns="best_params").round(4), hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(fig_roc(result), width="stretch", key="pl_roc")
        b.plotly_chart(fig_capture(result), width="stretch", key="pl_cap")
        st.plotly_chart(fig_calibration(result), width="stretch", key="pl_cal")
        m = st.radio("Gains table for", models, horizontal=True, key="pl_gain_m")
        st.dataframe(gains_table(result["y_test"], result["p_test"][m]).round(4), hide_index=True, width="stretch")

    with tabs[6]:
        m = st.radio("Model", models, horizontal=True, key="pl_shap_m")
        a, b = st.columns(2)
        a.plotly_chart(fig_shap_bar(result, m), width="stretch", key="pl_shap_bar")
        b.plotly_chart(fig_shap_beeswarm(result, m), width="stretch", key="pl_shap_bee")
        p = predict_proba(result, m, result["X_test_sample"])
        pick = st.radio("Applicant", ["Highest risk", "Median risk", "Lowest risk"], horizontal=True, key="pl_wf")
        row = {"Highest risk": int(np.argmax(p)), "Lowest risk": int(np.argmin(p)),
               "Median risk": int(np.argsort(p)[len(p) // 2])}[pick]
        st.plotly_chart(fig_waterfall(result, m, row), width="stretch", key="pl_wf_fig")
        feats = list(result["shap"][m].abs().mean().sort_values(ascending=False).index)
        f = st.selectbox("Partial dependence for", feats, key="pl_pdp_f")
        st.plotly_chart(fig_pdp(result, m, f), width="stretch", key="pl_pdp")

    with tabs[7]:
        m = st.radio("Model", models, horizontal=True, key="pl_thr_m")
        pct = st.slider("Decline the riskiest % of applicants", 1, 50, 10, key="pl_thr_pct")
        s = threshold_summary(result["y_test"], result["p_test"][m], pct)
        c = st.columns(4)
        c[0].metric("Score cut-off", f"{s['cutoff']:.3f}")
        c[1].metric("Defaults caught", f"{s['defaults_caught']:.1%}")
        c[2].metric("Good applicants declined", f"{s['good_declined']:.1%}")
        c[3].metric("Approved default rate", f"{s['approved_default_rate']:.2%}", f"from {s['base_rate']:.2%}",
                    delta_color="off")
        st.dataframe(pd.DataFrame({"Predicted: decline": [s["tp"], s["fp"]], "Predicted: approve": [s["fn"], s["tn"]]},
                                  index=["Actual: default", "Actual: no default"]), width="stretch")


def streamlit_app() -> None:
    """Standalone UI: `streamlit run credit_risk_pipeline.py`."""
    import streamlit as st
    st.set_page_config(page_title="Credit risk pipeline", layout="wide")
    st.title("Credit risk: XGBoost, CatBoost and logistic regression")
    d = PipelineConfig()
    with st.sidebar:
        st.header("Settings")
        parquet_dir = st.text_input("Parquet folder", d.parquet_dir)
        output_dir = st.text_input("Output folder", d.output_dir)
        n_iter = st.number_input("Random-search candidates per model", 2, 100, d.n_iter)
        folds = st.number_input("CV folds", 2, 10, d.cv_folds)
        tune_sample = st.number_input("Rows used in CV search", 2_000, 400_000, d.tune_sample, step=10_000)
        iv_min = st.number_input("IV minimum", 0.0, 0.5, d.iv_min, 0.01)
        corr_max = st.slider("Redundancy threshold", 0.5, 0.99, d.corr_max, 0.01)
        excl = st.text_input("Business exclude (comma separated)", ",".join(d.business_exclude))
        force = st.text_input("Business force include", ",".join(d.business_force_include))
        run = st.button("Run pipeline", type="primary")
        load = st.button("Load last saved run")
    if run:
        cfg = PipelineConfig(parquet_dir=parquet_dir, output_dir=output_dir, n_iter=int(n_iter),
                             cv_folds=int(folds), tune_sample=int(tune_sample), iv_min=float(iv_min),
                             corr_max=float(corr_max),
                             business_exclude=[s.strip() for s in excl.split(",") if s.strip()],
                             business_force_include=[s.strip() for s in force.split(",") if s.strip()])
        with st.status("Running pipeline...", expanded=True) as status:
            st.session_state["pipeline_result"] = run_pipeline(cfg, log=st.write)
            status.update(label="Pipeline finished", state="complete")
    if load or ("pipeline_result" not in st.session_state and (Path(output_dir) / "pipeline_result.joblib").exists()):
        try:
            st.session_state["pipeline_result"] = load_result(output_dir)
        except Exception as err:
            st.error(f"Could not load saved results: {err}")
    res = st.session_state.get("pipeline_result")
    if res is None:
        st.info("Set the Parquet folder and click **Run pipeline** (or run the script from the command line first).")
        return
    render_dashboard(res)


# =========================================================================== #
# 14. COMMAND-LINE ENTRY POINT
# =========================================================================== #
def main() -> None:
    p = argparse.ArgumentParser(description="Credit risk pipeline: LR, XGBoost, CatBoost")
    p.add_argument("--parquet-dir", default="data/parquet")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--n-iter", type=int, default=12)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--tune-sample", type=int, default=60_000)
    p.add_argument("--fast", action="store_true", help="3 candidates, 3 folds, 10k tuning rows")
    a = p.parse_args()
    cfg = PipelineConfig(parquet_dir=a.parquet_dir, output_dir=a.output_dir, n_iter=a.n_iter,
                         cv_folds=a.cv_folds, tune_sample=a.tune_sample)
    if a.fast:
        cfg.n_iter, cfg.cv_folds, cfg.tune_sample = 3, 3, 10_000
    res = run_pipeline(cfg)
    print("\n" + res["comparison"].drop(columns="best_params").round(4).to_string(index=False))


def _in_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if __name__ == "__main__":
    if _in_streamlit():
        streamlit_app()
    else:
        main()