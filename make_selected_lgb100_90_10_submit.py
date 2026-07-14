"""
Run:
    python make_selected_lgb100_90_10_submit.py

Creates:
    candidate_submits_selected_lgb/blend_publicbase_selectedlgb100_90_10.csv
    candidate_submits_selected_lgb/selected_lgb100_90_10_report.json

What this script does:
    1. Reads train.csv, test.csv and sample_submission.csv with sep=';' and decimal=','.
    2. Builds the same feature matrix as the selected-LGB branch:
       block availability features + txn/bki zero imputation.
    3. Loads strict frozen-origin OOF prediction artifacts from:
       validation_preds_anchor_v2/
       validation_preds_multi_horizon/
    4. Trains an XGBoost selector on all strict OOF rows and keeps top-100 raw
       features plus the meta/direct-ratio block.
    5. Trains a 5-seed LightGBM MAE selected residual expert on all strict OOF rows.
    6. Builds test meta features from existing structural/anchor/residual submit
       artifacts and blends the selected endpoint 10% with the old public base.

Important: this file is self-contained with respect to project Python modules.
It does not import any local .py files. It still requires the data/artifact CSVs
listed above to exist next to the script, because the model is trained on strict
OOF base predictions and the final test meta features use prior-stage predictions.

No test labels are used.
"""
from __future__ import annotations

import json
import subprocess
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", message="Could not infer format")

# -----------------------------------------------------------------------------
# Paths / final candidate config
# -----------------------------------------------------------------------------
TRAIN_PATH = Path("train.csv")
TEST_PATH = Path("test.csv")
SAMPLE_PATH = Path("sample_submission.csv")

OUT = Path("candidate_submits_selected_lgb")
OUT.mkdir(exist_ok=True)

PUBLIC_BASE_PATH = Path("candidate_submits_full_feature_signed/blend_latestpublic_fullfeature_80_20.csv")
RESIDUAL_V3_PATH = Path("candidate_submits_residual_v3/submit_structural_residual_v3.csv")
TARGET_SUBMIT = OUT / "blend_publicbase_selectedlgb100_90_10.csv"
REPORT_PATH = OUT / "selected_lgb100_90_10_report.json"

TARGET_MIN = 20_000.0
TARGET_MAX = 1_500_000.0
CENTER = 84017.079961153

TOP_K_RAW_FEATURES = 100
SELECTED_WEIGHT = 0.10
SCHEDULE = [0.625, 0.75, 1.0, 1.0, 1.0]
LGB_SELECTED_SEEDS = [54101, 54102, 54103, 54104, 54105]

# Feature/candidate config copied from the validated pipeline.
CAT_COLS = [
    "gender",
    "adminarea",
    "addrref",
    "city_smart_name",
    "dp_address_unique_regions",
    "dp_ewb_last_organization",
]
DROP_COLS = ["first_salary_income"]
DROP_FOR_SINGLE = {"id", "target", "w", "dt"}

META_RAW = [
    "salary_6to12m_avg",
    "incomeValue",
    "dp_ils_avg_salary_1y",
    "dp_ils_avg_salary_2y",
    "dp_ils_avg_salary_3y",
    "dp_payoutincomedata_payout_avg_6_month",
    "dp_payoutincomedata_payout_avg_3_month",
    "dp_payoutincomedata_payout_avg_prev_year",
    "salary_median_in_gex_r1",
    "per_capita_income_rur_amt",
]
STAGES = [
    "center2_t050",
    "tail150",
    "tail200",
    "tail_mix",
    "tailmix_catboost",
    "structural_sources",
    "structural_final",
    "anchor_v2",
]
ORIGINS = {"2024-03-31": 0, "2024-04-30": 1, "2024-05-31": 2, "2024-06-30": 3}
H1 = {
    "2024-03-31": "2024-03-31",
    "2024-04-30": "2024-04-30",
    "2024-05-31": "2024-05-31",
    "2024-06-30": "2024-06-30",
}

# Structural tail component config required to recreate tail150/tail200 meta features.
STRUCTURAL_CFG = {
    "tail150": {"clf": 185, "reg": 245},
    "tail200": {"clf": 137, "reg": 220},
}

# Columns used for rank/log features are kept here for completeness; for this
# candidate only `variant='block'` is used, so rank features are not added.
RANK_COLS = [
    "incomeValue",
    "salary_6to12m_avg",
    "dp_ils_avg_salary_1y",
    "dp_ils_avg_salary_2y",
    "dp_ils_avg_salary_3y",
    "salary_median_in_gex_r1",
    "per_capita_income_rur_amt",
    "dp_payoutincomedata_payout_avg_3_month",
    "dp_payoutincomedata_payout_avg_6_month",
    "dp_payoutincomedata_payout_avg_prev_year",
    "avg_3m_all",
    "avg_6m_all",
    "turn_cur_cr_sum_v2",
    "turn_cur_db_sum_v2",
    "turn_cur_cr_avg_v2",
    "turn_cur_db_avg_v2",
    "avg_credit_turn_rur",
    "avg_debet_turn_rur",
    "hdb_bki_total_max_limit",
    "hdb_bki_total_cc_max_limit",
    "hdb_bki_total_pil_max_limit",
    "hdb_bki_active_cc_max_limit",
    "hdb_bki_active_pil_max_limit",
]
DIRECT_INCOME_COLS = [
    "incomeValue",
    "salary_6to12m_avg",
    "dp_ils_avg_salary_1y",
    "dp_ils_avg_salary_2y",
    "dp_ils_avg_salary_3y",
    "dp_payoutincomedata_payout_avg_3_month",
    "dp_payoutincomedata_payout_avg_6_month",
    "dp_payoutincomedata_payout_avg_prev_year",
]


# -----------------------------------------------------------------------------
# Generic utilities
# -----------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def show_gpu() -> None:
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        if result.stdout.strip():
            log("GPU: " + result.stdout.strip().replace("\n", " | "))
    except Exception:
        pass


def read_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", decimal=",", low_memory=False)


def to_float(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float32")
    return pd.to_numeric(s.astype("string").str.replace(",", ".", regex=False), errors="coerce").astype("float32")


def clip_pred(pred: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype="float64"), TARGET_MIN, TARGET_MAX)


def read_prediction(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required prediction file is missing: {path}")
    return pd.read_csv(path, sep=";").predict.to_numpy(float)


def assert_submit(path: Path) -> None:
    sample = pd.read_csv(SAMPLE_PATH, sep=";")
    submit = pd.read_csv(path, sep=";")
    assert list(submit.columns) == ["id", "predict"], submit.columns.tolist()
    assert len(submit) == len(sample), (len(submit), len(sample))
    assert submit.id.equals(sample.id), "submit id order differs from sample_submission.csv"
    assert np.isfinite(submit.predict.to_numpy(float)).all(), "non-finite predictions"


def save_submit(ids: pd.Series, pred: np.ndarray, path: Path) -> None:
    pred = clip_pred(pred)
    df = pd.DataFrame({"id": ids.to_numpy(), "predict": pred})
    df.to_csv(path, sep=";", index=False)
    assert_submit(path)
    log(f"Saved {path}: mean={df.predict.mean():.2f} std={df.predict.std():.2f}")


def lgb_base_params(n_estimators: int, seed: int = 7) -> dict:
    return {
        "objective": "mae",
        "n_estimators": n_estimators,
        "learning_rate": 0.025,
        "num_leaves": 95,
        "min_child_samples": 120,
        "colsample_bytree": 0.70,
        "reg_alpha": 0.10,
        "reg_lambda": 1.00,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "gpu",
        "gpu_use_dp": False,
        "max_bin": 255,
    }


def residual_stack_params(trees: int, seed: int, leaves: int, minchild: int) -> dict:
    p = lgb_base_params(trees, seed)
    p.update(
        random_state=seed,
        learning_rate=0.02,
        num_leaves=leaves,
        min_child_samples=minchild,
        colsample_bytree=0.75,
        objective="mae",
    )
    return p


def clf_params(k: int, seed: int, n_estimators: int = 2200) -> dict:
    return {
        "objective": "multiclass",
        "num_class": k,
        "n_estimators": n_estimators,
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.10,
        "reg_lambda": 1.00,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "gpu",
        "gpu_use_dp": False,
        "max_bin": 255,
    }


def reg_params(seed: int, n_estimators: int = 3500) -> dict:
    return {
        "objective": "mae",
        "n_estimators": n_estimators,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 60,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.10,
        "reg_lambda": 1.00,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "gpu",
        "gpu_use_dp": False,
        "max_bin": 255,
    }


# -----------------------------------------------------------------------------
# Feature engineering copied inline
# -----------------------------------------------------------------------------
def fit_category_values(train_df: pd.DataFrame, cat_cols: Iterable[str]) -> Dict[str, List[str]]:
    values: Dict[str, List[str]] = {}
    for col in cat_cols:
        if col not in train_df.columns:
            continue
        s = train_df[col].astype("string").fillna("__MISSING__")
        cats = sorted(s.unique().tolist())
        for special in ["__MISSING__", "__OTHER__"]:
            if special not in cats:
                cats.append(special)
        values[col] = cats
    return values


def encode_category(s: pd.Series, categories: List[str]) -> pd.Series:
    out = s.astype("string").fillna("__MISSING__")
    out = out.where(out.isin(set(categories)), "__OTHER__")
    return out.astype(pd.CategoricalDtype(categories=categories, ordered=False))


def make_features(df: pd.DataFrame, feature_cols: List[str], category_values: Dict[str, List[str]]) -> pd.DataFrame:
    data = {}
    numeric_cols: List[str] = []
    for col in feature_cols:
        if col in DROP_COLS or col not in df.columns:
            continue
        if col in category_values:
            data[col] = encode_category(df[col], category_values[col])
            continue
        if col == "dt":
            dt = pd.to_datetime(df[col], errors="coerce")
            data["dt_month"] = dt.dt.month.astype("float32")
            data["dt_ord"] = (dt.dt.year * 12 + dt.dt.month).astype("float32")
            numeric_cols.extend(["dt_month", "dt_ord"])
            continue
        if col == "period_last_act_ad":
            d = pd.to_datetime(df[col], errors="coerce")
            cur = pd.to_datetime(df["dt"], errors="coerce")
            age_months = ((cur.dt.year - d.dt.year) * 12 + (cur.dt.month - d.dt.month)).astype("float32")
            age_months[(d.dt.year < 1900) | (age_months < 0)] = np.nan
            data["period_last_act_ad_year"] = d.dt.year.astype("float32")
            data["period_last_act_ad_month"] = d.dt.month.astype("float32")
            data["period_last_act_ad_age_months"] = age_months
            numeric_cols.extend(["period_last_act_ad_year", "period_last_act_ad_month", "period_last_act_ad_age_months"])
            continue
        data[col] = to_float(df[col])
        numeric_cols.append(col)
    x = pd.DataFrame(data, index=df.index)
    x["row_missing_count"] = x[numeric_cols].isna().sum(axis=1).astype("float32")
    return x


def domain_for_col(col: str) -> str | None:
    c = col.lower()
    if col in {"target", "w", "id", "dt"}:
        return None
    if any(s in c for s in ["salary", "income", "payout", "profit_income"]):
        return "income_salary"
    if any(s in c for s in ["bki", "loan", "pil", "relend", "overdue", "micro", "max_limit", "outstand"]):
        return "credit_bki"
    if any(
        s in c
        for s in [
            "turn_",
            "cur_",
            "amount__",
            "cashflow",
            "transaction",
            "avg_3m",
            "avg_6m",
            "supermarket",
            "giper",
            "kafe",
            "clothing",
            "sbp",
            "perevod",
            "platezh",
        ]
    ):
        return "transactions"
    if any(s in c for s in ["mob", "voice", "sms", "data", "session", "cntregion", "cntblock", "lifetime", "univ"]):
        return "mobile_digital"
    if any(s in c for s in ["adminarea", "addrref", "city", "region", "geo", "per_capita", "age", "gender"]):
        return "geo_demo"
    if any(s in c for s in ["dp_ils", "dp_ewb", "employment", "employ", "seniority", "organization"]):
        return "employment"
    return "other"


def domain_columns(columns: Iterable[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for c in columns:
        d = domain_for_col(c)
        if d is not None:
            out.setdefault(d, []).append(c)
    return out


def add_block_missing_features(x: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    out = x.copy()
    domains = domain_columns([c for c in raw_df.columns if c not in DROP_FOR_SINGLE])
    raw_notna = raw_df.notna()
    for domain, cols in domains.items():
        cols = [c for c in cols if c in raw_df.columns]
        if not cols:
            continue
        present = raw_notna[cols]
        cnt = present.sum(axis=1).astype("float32")
        out[f"block_{domain}_available_count"] = cnt
        out[f"block_{domain}_missing_count"] = (len(cols) - cnt).astype("float32")
        out[f"block_{domain}_available_rate"] = (cnt / float(len(cols))).astype("float32")
        out[f"block_{domain}_any"] = (cnt > 0).astype("float32")

    direct_cols = [c for c in DIRECT_INCOME_COLS if c in raw_df.columns]
    direct_known = raw_notna[direct_cols].any(axis=1) if direct_cols else pd.Series(False, index=raw_df.index)
    bki_cnt = out.get("block_credit_bki_available_count", pd.Series(0, index=raw_df.index))
    tr_cnt = out.get("block_transactions_available_count", pd.Series(0, index=raw_df.index))
    emp_cnt = out.get("block_employment_available_count", pd.Series(0, index=raw_df.index))

    persona = np.full(len(raw_df), "sparse", dtype=object)
    persona[tr_cnt.to_numpy() >= np.nanquantile(tr_cnt, 0.65)] = "transaction_rich"
    persona[bki_cnt.to_numpy() >= np.nanquantile(bki_cnt, 0.65)] = "bki_rich"
    persona[emp_cnt.to_numpy() >= np.nanquantile(emp_cnt, 0.65)] = "employment_rich"
    persona[direct_known.to_numpy()] = "direct_income"
    cats = ["direct_income", "employment_rich", "bki_rich", "transaction_rich", "sparse"]
    out["data_availability_persona"] = pd.Series(persona, index=raw_df.index).astype(
        pd.CategoricalDtype(categories=cats, ordered=False)
    )
    return out


def add_rank_log_features(x: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    out = x.copy()
    dt = raw_df["dt"].astype(str) if "dt" in raw_df.columns else pd.Series("all", index=raw_df.index)
    for col in RANK_COLS:
        if col not in out.columns or str(out[col].dtype) == "category":
            continue
        s = out[col].astype("float64")
        out[f"{col}__rank_by_month"] = s.groupby(dt).rank(pct=True).astype("float32")
        out[f"{col}__log1p"] = np.log1p(s.clip(lower=0)).astype("float32")
    return out


def add_missing_flags(x: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = x.copy()
    for c in columns:
        if c in out.columns and str(out[c].dtype) != "category":
            out[f"{c}__is_missing"] = out[c].isna().astype("float32")
    return out


def shifted_missing_columns(x_train: pd.DataFrame, x_test: pd.DataFrame, top_n: int = 40) -> List[str]:
    diff = (x_test.isna().mean() - x_train.isna().mean()).abs().sort_values(ascending=False)
    return [c for c in diff.head(top_n).index if c in x_train.columns]


def build_features(train_df: pd.DataFrame, test_df: pd.DataFrame, variant: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Dict]:
    feature_cols = [c for c in train_df.columns if c not in DROP_FOR_SINGLE]
    cat_values = fit_category_values(train_df, CAT_COLS)
    x_train = make_features(train_df, feature_cols, cat_values)
    x_test = make_features(test_df, feature_cols, cat_values)
    meta: Dict = {}

    if "block" in variant or "data_plus" in variant:
        x_train = add_block_missing_features(x_train, train_df)
        x_test = add_block_missing_features(x_test, test_df)
    if "rank" in variant or "data_plus" in variant:
        x_train = add_rank_log_features(x_train, train_df)
        x_test = add_rank_log_features(x_test, test_df)
    if "missflags" in variant or "data_plus" in variant:
        cols = shifted_missing_columns(x_train, x_test, top_n=50)
        x_train = add_missing_flags(x_train, cols)
        x_test = add_missing_flags(x_test, cols)
        meta["missing_flag_columns"] = cols

    cat_cols = [c for c in x_train.columns if str(x_train[c].dtype) == "category"]
    return x_train, x_test, cat_cols, meta


def zero_cols(x: pd.DataFrame, mode: str) -> List[str]:
    cols = []
    for c in x.columns:
        if str(x[c].dtype) == "category":
            continue
        lc = c.lower()
        if mode == "none":
            continue
        if mode == "txn" and any(
            s in lc
            for s in ["amount__", "turn_", "transaction", "avg_3m", "avg_6m", "cashflow", "perevod", "platezh", "sbp", "supermarket", "kafe", "giper", "clothing"]
        ):
            cols.append(c)
        elif mode == "bki" and any(s in lc for s in ["bki", "loan", "pil", "cc_", "micro", "overdue", "outstand", "max_limit", "relend"]):
            cols.append(c)
        elif mode == "txn_bki" and any(
            s in lc
            for s in [
                "amount__",
                "turn_",
                "transaction",
                "avg_3m",
                "avg_6m",
                "cashflow",
                "perevod",
                "platezh",
                "sbp",
                "supermarket",
                "kafe",
                "giper",
                "clothing",
                "bki",
                "loan",
                "pil",
                "cc_",
                "micro",
                "overdue",
                "outstand",
                "max_limit",
                "relend",
            ]
        ):
            cols.append(c)
    return cols


def prepare(train_df: pd.DataFrame, test_df: pd.DataFrame, base_variant: str = "block", zero_mode: str = "txn_bki", flags: bool = False):
    xtr, xte, cats, meta = build_features(train_df, test_df, base_variant)
    cols = zero_cols(xtr, zero_mode)
    if flags:
        flag_cols = shifted_missing_columns(xtr, xte, top_n=80)
        xtr = add_missing_flags(xtr, flag_cols)
        xte = add_missing_flags(xte, flag_cols)
        cats = [c for c in xtr.columns if str(xtr[c].dtype) == "category"]
    for c in cols:
        if c in xtr.columns:
            xtr[c] = xtr[c].fillna(0).astype("float32")
        if c in xte.columns:
            xte[c] = xte[c].fillna(0).astype("float32")
    meta.update({"zero_mode": zero_mode, "zero_cols_count": len(cols), "flags": flags})
    return xtr, xte, cats, meta


# -----------------------------------------------------------------------------
# OOF/meta feature helpers copied inline
# -----------------------------------------------------------------------------
def columns_for(x: pd.DataFrame, mode: str) -> List[str]:
    pred = [c for c in x.columns if c.startswith("pred_") or c in ["tail_lift", "catboost_delta", "old_source_delta"]]
    if mode == "meta":
        block = [c for c in x.columns if c.startswith("block_")]
        return list(dict.fromkeys(pred + [c for c in META_RAW if c in x.columns] + block + ["row_missing_count"]))
    return list(x.columns)


def numeric(x: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    z = x[cols].copy()
    for c in cols:
        if str(z[c].dtype) == "category":
            z[c] = z[c].cat.codes.replace(-1, np.nan)
    return z.astype("float32")


def encode_target(y: np.ndarray, b: np.ndarray, variant: str) -> np.ndarray:
    r = y - b
    if variant == "log_ratio":
        return np.log(np.maximum(y, 1) / np.maximum(b, 1))
    if variant == "additive":
        return r / 100000
    if variant == "ratio":
        return y / np.maximum(b, 1) - 1
    if variant == "symmetric":
        return np.clip(r / np.maximum(y + b, 1), -0.95, 0.95)
    # signed_log
    return np.sign(r) * np.log1p(np.abs(r) / np.maximum(b, 1))


def decode_target(b: np.ndarray, q: np.ndarray, variant: str, shrink: float) -> np.ndarray:
    z = shrink * q
    if variant == "log_ratio":
        return clip_pred(b * np.exp(np.clip(z, -2, 2)))
    if variant == "additive":
        return clip_pred(b + z * 100000)
    if variant == "ratio":
        return clip_pred(b * np.maximum(1 + z, 0.1))
    if variant == "symmetric":
        z = np.clip(z, -0.8, 0.8)
        return clip_pred(b * (1 + z) / (1 - z))
    # signed_log
    return clip_pred(b * (1 + np.sign(z) * np.expm1(np.abs(z))))


def add_anchor_ratio_features(x: pd.DataFrame, base: np.ndarray) -> pd.DataFrame:
    z = x.copy()
    vals = []
    for c in META_RAW:
        if c not in z.columns:
            continue
        v = pd.to_numeric(z[c], errors="coerce").to_numpy(float)
        lr = np.log1p(np.maximum(v, 0)) - np.log1p(np.maximum(base, 0))
        z[f"anchor_lr_{c}"] = np.clip(lr, -5, 5).astype("float32")
        vals.append(v)
    if vals:
        a = np.column_stack(vals)
        z["anchor_known_count"] = np.isfinite(a).sum(axis=1).astype("float32")
        z["anchor_log_median_ratio"] = (np.nanmedian(np.log1p(np.maximum(a, 0)), axis=1) - np.log1p(base)).astype("float32")
        z["anchor_log_std"] = np.nanstd(np.log1p(np.maximum(a, 0)), axis=1).astype("float32")
    else:
        z["anchor_known_count"] = 0.0
        z["anchor_log_median_ratio"] = 0.0
        z["anchor_log_std"] = 0.0
    return z


def load_strict_multi_horizon_oof(raw: pd.DataFrame, x: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load strict frozen-origin OOF base predictions and align them with raw features."""
    parts = []
    xs = []
    ididx = pd.Series(raw.index, index=raw.id)

    for cutoff, origin_index in ORIGINS.items():
        valid_h1 = H1[cutoff]
        files: List[Tuple[Path, int, str]] = [(Path(f"validation_preds_anchor_v2/anchor_v2_{valid_h1}.csv"), 1, valid_h1)]
        for p in Path("validation_preds_multi_horizon").glob(f"anchor_v2_origin_{cutoff}_valid_*.csv"):
            head = pd.read_csv(p, nrows=1)
            files.append((p, int(head.horizon.iloc[0]), str(head.valid_month.iloc[0])))

        for p, horizon, valid_month in files:
            if not p.exists():
                raise FileNotFoundError(f"Missing OOF artifact: {p}")
            d = pd.read_csv(p)
            idx = ididx.loc[d.id].to_numpy()
            z = x.loc[idx].copy()
            z.index = np.arange(len(z))
            for c in STAGES:
                z[f"pred_{c}"] = d[c].to_numpy("float32")
            z["pred_log"] = np.log1p(d.anchor_v2).astype("float32")
            z["tail_lift"] = (d.tail_mix - d.center2_t050).astype("float32")
            z["catboost_delta"] = (d.tailmix_catboost - d.tail_mix).astype("float32")
            z["old_source_delta"] = (d.structural_sources - d.tailmix_catboost).astype("float32")
            z["forecast_horizon"] = horizon
            z["base_x_horizon"] = (d.anchor_v2 * horizon).astype("float32")
            z["tail_x_horizon"] = ((d.tail_mix - d.center2_t050) * horizon).astype("float32")

            meta = d[["id", "target", "w", "anchor_v2"]].copy()
            meta["origin"] = origin_index
            meta["horizon"] = horizon
            meta["target_month"] = valid_month
            parts.append(meta)
            xs.append(z)

    return pd.concat(parts, ignore_index=True), pd.concat(xs, ignore_index=True)


# -----------------------------------------------------------------------------
# Minimal structural tail helpers copied inline for tail150/tail200 test features
# -----------------------------------------------------------------------------
def fit_lgb_with_gpu_fallback(model_cls, params: dict, *fit_args, **fit_kwargs):
    model = model_cls(**params)
    try:
        model.fit(*fit_args, **fit_kwargs)
        return model
    except lgb.basic.LightGBMError as e:
        msg = str(e)
        if "cannot run on GPU" not in msg and "bin size" not in msg:
            raise
        log(f"LightGBM GPU fallback to CPU: {e}")
        p = dict(params)
        p.update(device_type="cpu", max_bin=511)
        model = model_cls(**p)
        model.fit(*fit_args, **fit_kwargs)
        return model


def fit_reg_fixed(x: pd.DataFrame, y: np.ndarray, w: np.ndarray, mask: np.ndarray, cats: List[str], seed: int, trees: int, params_extra: dict | None = None):
    p = reg_params(seed, trees)
    if params_extra:
        p.update(params_extra)
    return fit_lgb_with_gpu_fallback(
        lgb.LGBMRegressor,
        p,
        x.loc[mask],
        y[mask],
        sample_weight=w[mask],
        categorical_feature=cats,
    )


def binary_classifier(x: pd.DataFrame, label: np.ndarray, w: np.ndarray, cats: List[str], trees: int, seed: int):
    p = clf_params(2, seed, trees)
    p["objective"] = "binary"
    p.pop("num_class", None)
    return fit_lgb_with_gpu_fallback(
        lgb.LGBMClassifier,
        p,
        x,
        label,
        sample_weight=w,
        categorical_feature=cats,
    )


def tail_component(
    xtr: pd.DataFrame,
    xte: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cats: List[str],
    base: np.ndarray,
    threshold: float,
    clf_trees: int,
    reg_trees: int,
    gamma: float,
    min_base: float,
) -> np.ndarray:
    label = (y >= threshold).astype("int8")
    clf = binary_classifier(xtr, label, w, cats, clf_trees, int(threshold) // 1000)
    prob = clf.predict_proba(xte)[:, 1]
    mask = y >= threshold
    ly = np.log1p(y)
    reg = fit_reg_fixed(
        xtr,
        ly,
        w,
        mask,
        cats,
        800 + int(threshold) // 1000,
        reg_trees,
        {"objective": "regression_l2", "num_leaves": 47, "min_child_samples": 35, "learning_rate": 0.025},
    )
    tail_pred = clip_pred(np.expm1(reg.predict(xte)))
    return clip_pred(base + 0.50 * prob**gamma * (base >= min_base) * np.maximum(tail_pred - base, 0))


def make_structural_test_stage_predictions(raw: pd.DataFrame, xtr: pd.DataFrame, xte: pd.DataFrame, cats: List[str]) -> Dict[str, np.ndarray]:
    """Load existing structural stage predictions and recreate tail150/tail200."""
    y_raw = to_float(raw.target).to_numpy("float64")
    w_raw = to_float(raw.w).to_numpy("float64")

    center = read_prediction("candidate_submits_structural/submit_center2_t050.csv")
    tail150 = tail_component(
        xtr,
        xte,
        y_raw,
        w_raw,
        cats,
        center,
        150000,
        STRUCTURAL_CFG["tail150"]["clf"],
        STRUCTURAL_CFG["tail150"]["reg"],
        3,
        100000,
    )
    tail200 = tail_component(
        xtr,
        xte,
        y_raw,
        w_raw,
        cats,
        center,
        200000,
        STRUCTURAL_CFG["tail200"]["clf"],
        STRUCTURAL_CFG["tail200"]["reg"],
        2,
        150000,
    )

    return {
        "center2_t050": center,
        "tail150": tail150,
        "tail200": tail200,
        "tail_mix": read_prediction("candidate_submits_structural/submit_tailmix.csv"),
        "tailmix_catboost": read_prediction("candidate_submits_structural/submit_tailmix_catboost.csv"),
        "structural_sources": read_prediction("candidate_submits_structural/submit_structural_sources.csv"),
        "structural_final": read_prediction("candidate_submits_structural/submit_structural_final.csv"),
        "anchor_v2": read_prediction("candidate_submits_anchor_v2/submit_structural_anchor_v2.csv"),
    }


def build_test_meta_features(test: pd.DataFrame, xte: pd.DataFrame, stages: Dict[str, np.ndarray]) -> Tuple[pd.DataFrame, np.ndarray]:
    xt = xte.copy()
    for stage in STAGES:
        xt[f"pred_{stage}"] = stages[stage].astype("float32")
    xt["pred_log"] = np.log1p(stages["anchor_v2"]).astype("float32")
    xt["tail_lift"] = (stages["tail_mix"] - stages["center2_t050"]).astype("float32")
    xt["catboost_delta"] = (stages["tailmix_catboost"] - stages["tail_mix"]).astype("float32")
    xt["old_source_delta"] = (stages["structural_sources"] - stages["tailmix_catboost"]).astype("float32")

    test_months = test.dt.astype(str)
    unique_months = sorted(test_months.unique())
    horizon = np.array([unique_months.index(dt) + 1 for dt in test_months])
    xt["forecast_horizon"] = horizon
    xt["base_x_horizon"] = (stages["anchor_v2"] * horizon).astype("float32")
    xt["tail_x_horizon"] = ((stages["tail_mix"] - stages["center2_t050"]) * horizon).astype("float32")
    xt = add_anchor_ratio_features(xt, stages["anchor_v2"])
    return xt, horizon


# -----------------------------------------------------------------------------
# Main training/submission pipeline
# -----------------------------------------------------------------------------
def main() -> None:
    started = time.strftime("%F %T")
    show_gpu()

    log("Reading train/test")
    raw = read_table(TRAIN_PATH)
    test = read_table(TEST_PATH)

    log("Preparing target-free raw features")
    xtr, xte, cats, prep_meta = prepare(raw, test, "block", "txn_bki", False)

    log("Loading strict multi-horizon OOF frame")
    meta, X = load_strict_multi_horizon_oof(raw, xtr)
    base_anchor = meta.anchor_v2.to_numpy(float)
    X = add_anchor_ratio_features(X, base_anchor)

    direct_ratio_cols = [
        c
        for c in X.columns
        if c.startswith("anchor_lr_") and any(part in c for part in ["salary_6to12m", "dp_payout", "dp_ils"])
    ]
    base_cols = columns_for(X, "meta") + ["forecast_horizon", "base_x_horizon", "tail_x_horizon"] + direct_ratio_cols
    raw_cols = [
        c
        for c in X.columns
        if c not in base_cols
        and not c.startswith("anchor_lr_")
        and c not in ["anchor_known_count", "anchor_log_median_ratio", "anchor_log_std"]
    ]
    full_cols = list(dict.fromkeys(base_cols + raw_cols))

    y = meta.target.to_numpy(float)
    w = meta.w.to_numpy(float)
    signed_target = encode_target(y, base_anchor, "signed_log")

    log(f"Training XGBoost feature selector on OOF rows={len(meta)}, full_cols={len(full_cols)}")
    z_full = numeric(X, full_cols)
    selector = XGBRegressor(
        n_estimators=300,
        learning_rate=0.025,
        max_depth=5,
        min_child_weight=20,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_lambda=12,
        reg_alpha=0.2,
        objective="reg:absoluteerror",
        tree_method="hist",
        device="cuda",
        random_state=50101,
        n_jobs=-1,
    )
    selector.fit(z_full, signed_target, sample_weight=w)
    importances = pd.Series(selector.feature_importances_, index=full_cols)
    ranked_raw = [c for c in importances.sort_values(ascending=False).index if c in raw_cols]
    selected_cols = list(dict.fromkeys(base_cols + ranked_raw[:TOP_K_RAW_FEATURES]))
    selected_cats = [c for c in selected_cols if str(X[c].dtype) == "category"]
    log(f"Selected columns: base={len(base_cols)}, raw_topk={TOP_K_RAW_FEATURES}, total={len(selected_cols)}")

    log("Building test meta features")
    stages = make_structural_test_stage_predictions(raw, xtr, xte, cats)
    xt, horizon = build_test_meta_features(test, xte, stages)

    log("Training selected top-100 LightGBM expert")
    selected_preds = []
    for seed in LGB_SELECTED_SEEDS:
        model_params = residual_stack_params(300, seed, 127, 180)
        model_params.update(objective="mae", learning_rate=0.025, colsample_bytree=0.8)
        log(f"  seed={seed}")
        model = fit_lgb_with_gpu_fallback(
            lgb.LGBMRegressor,
            model_params,
            X[selected_cols],
            signed_target,
            sample_weight=w,
            categorical_feature=selected_cats,
        )
        latent_pred = model.predict(xt[selected_cols])
        selected_preds.append(decode_target(stages["anchor_v2"], latent_pred, "signed_log", 0.85))
    selected_lgb = np.mean(selected_preds, axis=0)

    log("Applying horizon schedule and 90/10 public-base blend")
    residual_v3 = read_prediction(RESIDUAL_V3_PATH)
    alpha_by_row = np.array([SCHEDULE[int(h) - 1] for h in horizon])
    selected_endpoint = (1.0 - alpha_by_row) * residual_v3 + alpha_by_row * selected_lgb

    public_base = read_prediction(PUBLIC_BASE_PATH)
    final_pred = (1.0 - SELECTED_WEIGHT) * public_base + SELECTED_WEIGHT * selected_endpoint
    save_submit(test.id, final_pred, TARGET_SUBMIT)

    report = {
        "created_at": started,
        "target_submit": str(TARGET_SUBMIT),
        "blend": {
            "public_base_path": str(PUBLIC_BASE_PATH),
            "public_base_weight": 1.0 - SELECTED_WEIGHT,
            "selected_endpoint_weight": SELECTED_WEIGHT,
        },
        "selected_endpoint": {
            "top_k_raw_features": TOP_K_RAW_FEATURES,
            "feature_selector": "xgboost_absoluteerror_depth5_300_seed50101",
            "model": "lightgbm_mae_leaves127_trees300_minchild180_5seeds",
            "signed_log_shrink": 0.85,
            "seeds": LGB_SELECTED_SEEDS,
            "schedule": SCHEDULE,
            "selected_raw_features": ranked_raw[:TOP_K_RAW_FEATURES],
        },
        "prep": prep_meta,
        "prediction": {
            "mean": float(np.mean(final_pred)),
            "std": float(np.std(final_pred)),
            "mae_diff_vs_public_base": float(np.mean(np.abs(final_pred - public_base))),
            "mae_diff_vs_endpoint": float(np.mean(np.abs(final_pred - selected_endpoint))),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
