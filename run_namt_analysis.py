from __future__ import annotations

import json
import math
import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from matplotlib.lines import Line2D
from miceforest import ImputationKernel
from scipy.stats import ks_2samp, t as student_t
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "analysis_config.json").read_text(encoding="utf-8"))

WORKBOOK = ROOT / CONFIG["input_file"]
CLEAN_SHEET = CONFIG["clean_sheet"]
VARIABLE_DICTIONARY_SHEET = CONFIG["variable_dictionary_sheet"]
RECORD_ID_COL = CONFIG["record_id_col"]
GROUP_COL = CONFIG["group_col"]
GROUP_LABEL_COL = CONFIG["group_label_col"]
OUTCOME_M1_COL = CONFIG["outcome_m1_col"]
OUTCOME_M2_COL = CONFIG["outcome_m2_col"]
MISSING_CODE = CONFIG["missing_code"]
RANDOM_STATE = int(CONFIG["random_state"])

CORRECTED_DATA_DIR = ROOT / "corrected_data"
OUTPUT_DIR = ROOT / "output"
IMPUTED_DIR = OUTPUT_DIR / "imputations"
FIGURE_DIR = OUTPUT_DIR
SUPPLEMENT_WORKBOOK = OUTPUT_DIR / "NAMT_supplement_tables.xlsx"
SUBMISSION_WORKBOOK = OUTPUT_DIR / "NAMT_submission_workbook.xlsx"

DIFFUSION_FILES = {
    "M1G1": {"100": "扩散100个-M1G1.csv", "500": "扩散500个-M1G1.csv"},
    "M1G2": {"100": "扩散100个-M1G2.csv", "500": "扩散500个-M1G2.csv"},
    "M2G1": {"100": "扩散100个-M2G1.csv", "500": "扩散500个-M2G1.csv"},
    "M2G23": {"100": "扩散100个-M2G2&3.csv", "500": "扩散500个-M2G2&3.csv"},
}


def load_diffusion_data(case_name: str, size: str) -> pd.DataFrame:
    csv_path = CORRECTED_DATA_DIR / DIFFUSION_FILES[case_name][size]
    if csv_path.exists():
        return pd.read_csv(csv_path)
    sheet_name = f"Diff{size}_{case_name}"
    return pd.read_excel(WORKBOOK, sheet_name=sheet_name)

CASE_TO_PANEL = {"M1G1": "a", "M1G2": "b", "M2G1": "c", "M2G23": "d"}
CASE_TO_DISPLAY = {key: value["display_name"] for key, value in CONFIG["cases"].items()}
CASE_ORDER = list(CONFIG["cases"].keys())

BLUE = "#496D89"
ORANGE = "#D58B36"
TEXT = "#2F3437"
GRID = "#D9DEE7"
LIGHT = "#F7F8FA"
WHITE = "#FFFFFF"
CASE_COLORS = {"M1G1": "#496D89", "M1G2": "#D58B36", "M2G1": "#7B719E", "M2G23": "#6FA9BC"}

TOP_K = 10

PLAIN_LABELS = {
    "a_scrn_wkdy_socmedia_bline": "Weekday social media use",
    "a_scrn_wkdy_vid_bline": "Weekday video use",
    "a_scrn_wkdy_games_bline": "Weekday gaming",
    "a_scrn_wknd_vid_bline": "Weekend video use",
    "a_aadis_obtain_parent_bline": "Substance access from parent",
    "a_aadis_lastuse_bline": "Recency of substance use",
    "a_aadis_reason_peers_bline": "Peer-related reason for substance use",
    "a_aadis_with_adults_bline": "Substance use with adults",
    "a_aadis_1stage_bline": "Substance-use stage",
    "a_aadis_with_alone_bline": "Substance use alone",
    "a_aadis_reasontotry_familyoffer_bline": "Family offer as reason to try substance use",
    "a_aadis_marj_bline": "Marijuana use",
    "a_aadis_freq_bline": "Substance-use frequency",
    "p_SUrules_alc_bline": "Parent alcohol rules",
    "p_apq_inconsistent_bline": "Inconsistent discipline",
    "p_apq_poor_monitor_bline": "Poor parental monitoring",
    "p_apq_involve_bline": "Parental involvement",
    "a_apq_corporal_bline": "Corporal discipline",
    "a_apq_dad_involve_bline": "Father involvement",
    "a_pmq_tot_bline": "Parent monitoring",
    "p_famhx_mhtreat_bline": "Family history of mental health treatment",
    "p_fecs_total_bline": "Parent-reported family conflict score",
    "a_fecs_tot_bline": "Self-reported family conflict score",
    "mothers_education_bline": "Maternal education",
    "p_promis_globalhealth_bline": "Parent-reported global health",
    "a_ippa_peer_trust_bline": "Peer trust",
    "a_ippa_peer_alienation_bline": "Peer alienation",
    "a_ippa_dad_communic_bline": "Father communication",
    "a_ippa_mom_communic_bline": "Mother communication",
    "sai_indivsports_bline": "Individual sports participation",
    "sai_teamsports_bline": "Team sports participation",
    "asr_aggressive_tscore_bline": "ASR aggressive problems",
    "asr_somatic_tscore_bline": "ASR somatic problems",
    "asr_obsessive_tscore_bline": "ASR obsessive problems",
    "asr_intrusive_tscore_bline": "ASR intrusive behavior",
    "asr_withdrawn_tscore_bline": "ASR withdrawn problems",
    "cbcl_somatic_tscore_bline": "CBCL somatic problems",
    "cbcl_internalizing_tscore_bline": "CBCL internalizing problems",
    "sdq_hyperactive_bline": "SDQ hyperactivity",
    "a_puberty_hair_bline": "Pubertal hair development",
    "a_puberty_breast_bline": "Pubertal breast development",
    "p_devhx_planned_bline": "Planned pregnancy",
    "p_devhx_momage_bline": "Maternal age at birth",
    "p_devhx_speechdev_bline": "Speech development history",
    "part_prof_bmi_bline": "Body mass index",
    "part_prof_ethnicity_bline": "Ethnicity",
    "part_prof_race_bline": "Race",
    "part_prof_income_bline": "Household income",
    "a_promis_sleep_disturb_bline": "Sleep disturbance",
    "a_promis_sleep_impair_bline": "Sleep-related impairment",
    "a_promis_phys_activity_bline": "Physical activity",
    "a_promis_mobility_bline": "Mobility",
    "sms_body_t1": "State mindfulness: body",
    "sms_total_t1": "State mindfulness: total",
    "a_kss_post_bline": "Post-session sleepiness",
    "p_ctq_sexabuse_bline": "CTQ sexual abuse score",
    "p_ctq_emoneg_bline": "CTQ emotional neglect score",
    "a_ctq_emoneg_bline": "CTQ emotional neglect score",
    "pmace_emoneglect_score_bline": "MACE emotional neglect score",
    "amace_peeremoabuse_bline": "Peer emotional abuse",
    "amace_parentphysmaltx_bline": "Parental physical maltreatment",
    "a_pssc_tot_bline": "Perceived stressors",
    "cog_fl_comp_national_percentile_age_adjusted_bline": "Fluid cognition percentile",
    "cog_fl_comp_fully_corrected_t_score_bline": "Fluid cognition T score",
    "cog_fl_comp_age_corrected_standard_score_bline": "Fluid cognition age-corrected standard score",
    "cog_tot_comp_fully_corrected_t_score_bline": "Total cognition T score",
    "cog_tot_comp_age_corrected_standard_score_bline": "Total cognition standard score",
    "cog_tot_comp_national_percentile_age_adjusted_bline": "Total cognition percentile",
    "cog_child_comp_fully_corrected_t_score_bline": "Crystallized cognition T score",
    "p_promis_anx_bline": "Parent-reported anxiety",
    "a_promis_anx_bline": "Self-reported anxiety",
    "a_promis_fam_relation_bline": "Family relationships",
    "a_promis_pos_affect_bline": "Positive affect",
    "a_promis_satisfact_bline": "Life satisfaction",
    "a_ders_aware_bline": "Emotional awareness difficulty",
    "a_ders_impulse_bline": "Impulse-control difficulty",
    "a_crsq_rumination_bline": "Rumination",
    "a_upps_posurge_sum_bline": "Positive urgency",
    "a_upps_senseek_sum_bline": "Sensation seeking",
    "a_bisbas_rr_bline": "BIS/BAS reward responsiveness",
    "p_crimesafety_tot_bline": "Parent-reported neighborhood crime and safety",
    "a_crimesafety_bline": "Self-reported neighborhood crime and safety",
    "a_scrn_wkdy_tot_bline": "Total weekday screen use",
}


@dataclass
class CaseArtifacts:
    case_name: str
    display_name: str
    outcome_col: str
    full_case: pd.DataFrame
    reduced_case: pd.DataFrame
    union_df: pd.DataFrame
    imputed_datasets: list[pd.DataFrame]
    top20_df: pd.DataFrame
    top15_df: pd.DataFrame
    ols_df: pd.DataFrame
    alpha_rows: list[dict[str, object]]


def configure_plotting(font_family: str) -> None:
    sns.set_theme(style="white")
    mpl.rcParams.update(
        {
            "font.family": font_family,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.edgecolor": TEXT,
            "axes.linewidth": 0.8,
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def reset_output_dirs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    IMPUTED_DIR.mkdir(exist_ok=True)
    patterns = [
        "missing_report.csv",
        "Clean_78_analysis.csv",
        "Union_*.csv",
        "Top20_*.csv",
        "Top15_*.csv",
        "OLS_Top15_*.csv",
        "final_penalties.csv",
        "cross_case_overlap.csv",
        "selected_variable_glossary.csv",
        "recurring_markers.csv",
        "diffusion_outcome_summary.csv",
        "master_summary.csv",
        "Figure2_Top10_ElasticNet.png",
        "Figure3_Top15_OLS_Rubin.png",
        "Figure4_Top10_DomainCounts.png",
        "Figure5_Diffusion.png",
        "NAMT_submission_workbook.xlsx",
        "NAMT_supplement_tables.xlsx",
        "NAMT_analysis_report.md",
        "union_sets.xlsx",
        "outcome_source_audit.csv",
        "screening_input_audit.csv",
    ]
    for pattern in patterns:
        for path in OUTPUT_DIR.glob(pattern):
            if path.is_file():
                path.unlink()
    for path in IMPUTED_DIR.glob("*.csv"):
        path.unlink()


def read_workbook_sheet(sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(WORKBOOK, sheet_name=sheet_name)


def load_baseline_variables() -> list[str]:
    variables = read_workbook_sheet(VARIABLE_DICTIONARY_SHEET)["Variable Name"].tolist()
    return [str(item) for item in variables]


def recode_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = df.copy()
    rows: list[dict[str, object]] = []
    for column in clean.columns:
        if column == RECORD_ID_COL:
            continue
        numeric = pd.to_numeric(clean[column], errors="coerce")
        exact_missing = numeric.eq(MISSING_CODE)
        exact_count = int(exact_missing.sum())
        missing_after = int(clean[column].isna().sum()) + exact_count
        if exact_count:
            clean.loc[exact_missing, column] = np.nan
        rows.append(
            {
                "variable": column,
                "exact_missing_code_count": exact_count,
                "missing_after_recode": int(clean[column].isna().sum()),
                "missing_pct_after_recode": float(clean[column].isna().mean()),
            }
        )
    report = pd.DataFrame(rows).sort_values(
        by=["exact_missing_code_count", "missing_after_recode", "variable"],
        ascending=[False, False, True],
    )
    return clean, report.reset_index(drop=True)


def _value_key(value: object) -> object:
    """Create a stable comparison key while treating missing values as equal."""
    if pd.isna(value):
        return "<NA>"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return round(float(value), 12)
    return str(value).strip()


def _row_keys(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return frame[columns].apply(lambda row: tuple(_value_key(value) for value in row), axis=1)


def _align_outcome_source(
    clean_df: pd.DataFrame,
    case_name: str,
    outcome_col: str,
    calculated: pd.Series,
) -> tuple[pd.Series, pd.DataFrame]:
    """Align stored case outcomes to participants, even when source sheets lack IDs."""
    case_cfg = CONFIG["cases"][case_name]
    target = clean_df.loc[clean_df[GROUP_COL].isin(case_cfg["group_codes"])].copy()
    source = read_workbook_sheet(case_cfg["outcome_source_sheet"]).copy()
    if outcome_col not in source.columns:
        raise ValueError(f"{case_name}: source sheet lacks outcome column {outcome_col}")
    if len(source) != len(target):
        raise ValueError(f"{case_name}: source n={len(source)} does not match target n={len(target)}")

    target = target.reset_index().rename(columns={"index": "clean_index"})
    if RECORD_ID_COL in source.columns:
        if source[RECORD_ID_COL].duplicated().any():
            raise ValueError(f"{case_name}: duplicate record_id values in outcome source")
        if target[RECORD_ID_COL].duplicated().any():
            raise ValueError(f"{case_name}: duplicate record_id values in clean data")
        target_ids = set(target[RECORD_ID_COL].astype(str))
        source_ids = set(source[RECORD_ID_COL].astype(str))
        if target_ids != source_ids:
            raise ValueError(f"{case_name}: outcome source IDs do not match the clean-data IDs")
        source_by_id = source.set_index(source[RECORD_ID_COL].astype(str))[outcome_col]
        target[outcome_col + "_source"] = target[RECORD_ID_COL].astype(str).map(source_by_id)
        alignment_method = "record_id"
    else:
        shared = [
            column
            for column in source.columns
            if column in target.columns and column not in {RECORD_ID_COL, outcome_col}
        ]
        if not shared:
            raise ValueError(f"{case_name}: no shared participant fields available for outcome alignment")
        source_values = source[shared].to_numpy(dtype=object)
        target_values = target[shared].to_numpy(dtype=object)
        matches = np.zeros((len(source_values), len(target_values)), dtype=int)
        for source_index, source_row in enumerate(source_values):
            for target_index, target_row in enumerate(target_values):
                comparable = np.array(
                    [not pd.isna(a) and not pd.isna(b) for a, b in zip(source_row, target_row)], dtype=bool
                )
                equal = np.array(
                    [_value_key(a) == _value_key(b) for a, b in zip(source_row, target_row)], dtype=bool
                )
                matches[source_index, target_index] = int((comparable & equal).sum())
        required_matches = max(1, min(20, len(shared) // 4))
        selected_targets = []
        for source_index in range(len(source_values)):
            best_score = int(matches[source_index].max())
            best_targets = np.flatnonzero(matches[source_index] == best_score).tolist()
            if best_score < required_matches or len(best_targets) != 1:
                raise ValueError(
                    f"{case_name}: participant alignment is ambiguous or under-supported; "
                    "add record_id to the source sheet"
                )
            selected_targets.append(best_targets[0])
        if len(set(selected_targets)) != len(selected_targets):
            raise ValueError(f"{case_name}: multiple source rows map to the same participant")
        aligned_values = pd.Series(index=target.index, dtype=float)
        for source_index, target_index in enumerate(selected_targets):
            aligned_values.iloc[target_index] = source[outcome_col].iloc[source_index]
        target[outcome_col + "_source"] = aligned_values.to_numpy()
        alignment_method = "shared_fields_similarity"

    if target[outcome_col + "_source"].isna().any():
        raise ValueError(f"{case_name}: aligned outcome contains missing values")
    audit = pd.DataFrame(
        {
            "case": case_name,
            RECORD_ID_COL: target[RECORD_ID_COL].tolist(),
            "outcome": outcome_col,
            "calculated_outcome": calculated.loc[target["clean_index"]].to_numpy(dtype=float),
            "source_outcome": target[outcome_col + "_source"].to_numpy(dtype=float),
            "difference_source_minus_calculated": target[outcome_col + "_source"].to_numpy(dtype=float)
            - calculated.loc[target["clean_index"]].to_numpy(dtype=float),
            "alignment_method": alignment_method,
        }
    )
    return target.set_index("clean_index")[outcome_col + "_source"], audit


def attach_outcomes(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = clean_df.copy().reset_index(drop=True)

    frame[OUTCOME_M1_COL] = frame[
        ["Run1_Focus.Describe", "Run2_Focus.Describe", "Run3_Focus.Describe"]
    ].mean(axis=1)
    frame[OUTCOME_M2_COL] = frame[["Observe_Focus.Describe", "Transfer_Focus.Describe"]].mean(axis=1)

    audit_frames = []
    for case_name, outcome_col in (("M1G1", OUTCOME_M1_COL), ("M1G2", OUTCOME_M1_COL),
                                   ("M2G1", OUTCOME_M2_COL), ("M2G23", OUTCOME_M2_COL)):
        aligned, audit = _align_outcome_source(frame, case_name, outcome_col, frame[outcome_col])
        frame.loc[aligned.index, outcome_col] = aligned.to_numpy()
        audit_frames.append(audit)

    return frame, pd.concat(audit_frames, ignore_index=True)


def build_case_datasets(clean_df: pd.DataFrame, baseline_variables: list[str]) -> dict[str, pd.DataFrame]:
    cases: dict[str, pd.DataFrame] = {}
    for case_name, case_cfg in CONFIG["cases"].items():
        group_codes = case_cfg["group_codes"]
        outcome_col = case_cfg["outcome"]
        subset = clean_df.loc[clean_df[GROUP_COL].isin(group_codes)].copy().reset_index(drop=True)
        expected_n = int(case_cfg["expected_n"])
        if len(subset) != expected_n:
            raise ValueError(f"{case_name}: expected n={expected_n}, observed n={len(subset)}")
        if subset[outcome_col].isna().any():
            raise ValueError(f"{case_name}: outcome column {outcome_col} contains missing values")

        full_case = subset[[RECORD_ID_COL, GROUP_COL, GROUP_LABEL_COL, *baseline_variables, outcome_col]].copy()
        cases[case_name] = full_case
    return cases


def is_numeric_series(series: pd.Series) -> bool:
    try:
        pd.to_numeric(series, errors="raise")
        return True
    except Exception:
        return False


def pearson_screen(case_df: pd.DataFrame, outcome_col: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    outcome = pd.to_numeric(case_df[outcome_col], errors="coerce")
    predictors = [col for col in case_df.columns if col not in {RECORD_ID_COL, GROUP_COL, GROUP_LABEL_COL, outcome_col}]
    for variable in predictors:
        x = pd.to_numeric(case_df[variable], errors="coerce")
        valid = x.notna() & outcome.notna()
        if valid.sum() < 3 or x[valid].nunique() <= 1:
            r_value = np.nan
        else:
            r_value = float(x[valid].corr(outcome[valid], method="pearson"))
        rows.append({"variable": variable, "pearson_r": r_value, "pearson_abs_r": abs(r_value) if pd.notna(r_value) else -np.inf})
    screen = pd.DataFrame(rows).sort_values(
        by=["pearson_abs_r", "variable"], ascending=[False, True]
    ).reset_index(drop=True)
    top_k = int(CONFIG["pearson_top_k"])
    screen = screen.head(top_k).copy()
    screen["pearson_rank"] = np.arange(1, len(screen) + 1)
    return screen[["variable", "pearson_rank", "pearson_r"]]


def xgboost_screen(case_df: pd.DataFrame, outcome_col: str) -> pd.DataFrame:
    predictors = [col for col in case_df.columns if col not in {RECORD_ID_COL, GROUP_COL, GROUP_LABEL_COL, outcome_col}]
    raw_numeric = {column: is_numeric_series(case_df[column]) for column in predictors}
    x = case_df[predictors].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(case_df[outcome_col], errors="coerce").to_numpy(dtype=float)

    audit = pd.DataFrame(
        {
            "case": case_df.attrs.get("case_name", "unknown"),
            "outcome": outcome_col,
            "variable": predictors,
            "raw_numeric": [raw_numeric[column] for column in predictors],
            "coerced_nan_count": [int(x[column].isna().sum()) for column in predictors],
            "all_missing_after_coercion": [bool(x[column].isna().all()) for column in predictors],
            "zero_variance_after_coercion": [bool(x[column].nunique(dropna=True) <= 1) for column in predictors],
        }
    )
    audit.to_csv(OUTPUT_DIR / "screening_input_audit.csv", mode="a", header=not (OUTPUT_DIR / "screening_input_audit.csv").exists(), index=False)
    numeric_columns = [column for column in predictors if raw_numeric[column]]
    dropped_columns = sorted(set(predictors) - set(numeric_columns))
    if dropped_columns:
        (OUTPUT_DIR / "screening_drop_log.txt").write_text(
            "Dropped non-numeric columns before XGBoost:\n" + "\n".join(dropped_columns),
            encoding="utf-8",
        )
        x = x[numeric_columns]

    model = XGBRegressor(**CONFIG["xgboost_params"])
    model.fit(x.to_numpy(dtype=float), y)
    importances = pd.DataFrame(
        {"variable": x.columns, "xgb_importance": model.feature_importances_.astype(float)}
    ).sort_values(by=["xgb_importance", "variable"], ascending=[False, True]).reset_index(drop=True)
    top_k = int(CONFIG["xgboost_top_k"])
    importances = importances.head(top_k).copy()
    importances["xgb_rank"] = np.arange(1, len(importances) + 1)
    return importances[["variable", "xgb_rank", "xgb_importance"]]


def build_union_table(pearson_df: pd.DataFrame, xgb_df: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(pearson_df, xgb_df, on="variable", how="outer")

    def source_label(row: pd.Series) -> str:
        in_pearson = pd.notna(row["pearson_rank"])
        in_xgb = pd.notna(row["xgb_rank"])
        if in_pearson and in_xgb:
            return "Pearson+XGBoost"
        if in_pearson:
            return "Pearson"
        return "XGBoost"

    merged["source"] = merged.apply(source_label, axis=1)
    merged["best_rank"] = merged[["pearson_rank", "xgb_rank"]].min(axis=1, skipna=True)
    merged = merged.sort_values(by=["best_rank", "variable"], ascending=[True, True]).reset_index(drop=True)
    return merged[["variable", "pearson_rank", "pearson_r", "xgb_rank", "xgb_importance", "source"]]


def impute_union_case(case_df: pd.DataFrame, union_variables: list[str], outcome_col: str) -> list[pd.DataFrame]:
    analysis_df = case_df[[*union_variables, outcome_col]].copy()
    kernel = ImputationKernel(
        data=analysis_df,
        num_datasets=int(CONFIG["mice_num_datasets"]),
        random_state=int(CONFIG["mice_random_state"]),
        mean_match_strategy="normal",
        mean_match_candidates=int(CONFIG["mice_pmm_k"]),
        save_all_iterations_data=False,
    )
    kernel.mice(iterations=int(CONFIG["mice_iterations"]), verbose=False)
    completed: list[pd.DataFrame] = []
    for index in range(int(CONFIG["mice_num_datasets"])):
        dataset = kernel.complete_data(dataset=index)
        if dataset.isna().any().any():
            raise ValueError("Imputation produced missing values")
        if (dataset.apply(pd.to_numeric, errors="coerce") == MISSING_CODE).any().any():
            raise ValueError("Imputation output still contains the missing-value code")
        completed.append(dataset)
    return completed


def penalty_grid() -> np.ndarray:
    grid_cfg = CONFIG["elastic_net_penalty_grid"]
    if grid_cfg["scale"] != "log":
        raise ValueError("Only log-scale Elastic Net penalty grids are supported")
    return np.geomspace(float(grid_cfg["alpha_min"]), float(grid_cfg["alpha_max"]), int(grid_cfg["n_steps"]))


def fit_elastic_net_once(x: pd.DataFrame, y: pd.Series, alpha: float) -> pd.Series:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x.to_numpy(dtype=float))
    model = ElasticNet(
        alpha=float(alpha),
        l1_ratio=float(CONFIG["elastic_net_l1_ratio"]),
        random_state=RANDOM_STATE,
        max_iter=200000,
    )
    model.fit(x_scaled, y.to_numpy(dtype=float))
    return pd.Series(model.coef_, index=x.columns, dtype=float)


def choose_penalty_and_coefficients(dataset: pd.DataFrame, outcome_col: str) -> tuple[float, int, pd.Series]:
    x = dataset.drop(columns=[outcome_col]).copy()
    y = dataset[outcome_col].copy()
    target = int(CONFIG["elastic_net_target_nonzero"])
    threshold = float(CONFIG["elastic_net_nonzero_threshold"])

    best_alpha = None
    best_nonzero = None
    best_coef = None
    best_distance = None

    for alpha in penalty_grid():
        coef = fit_elastic_net_once(x, y, float(alpha))
        nonzero = int((coef.abs() > threshold).sum())
        distance = abs(nonzero - target)
        if best_alpha is None:
            best_alpha, best_nonzero, best_coef, best_distance = float(alpha), nonzero, coef, distance
            continue
        if distance < best_distance:
            best_alpha, best_nonzero, best_coef, best_distance = float(alpha), nonzero, coef, distance
        elif distance == best_distance and nonzero <= best_nonzero and float(alpha) > float(best_alpha):
            best_alpha, best_nonzero, best_coef = float(alpha), nonzero, coef

    assert best_alpha is not None and best_coef is not None and best_nonzero is not None
    return best_alpha, best_nonzero, best_coef


def run_elastic_net_profile(
    case_name: str,
    imputed_datasets: list[pd.DataFrame],
    outcome_col: str,
) -> tuple[pd.DataFrame, list[dict[str, object]], list[pd.Series]]:
    coefficient_frames: list[pd.Series] = []
    penalty_rows: list[dict[str, object]] = []
    target = int(CONFIG["elastic_net_target_nonzero"])
    threshold = float(CONFIG["elastic_net_nonzero_threshold"])

    for index, dataset in enumerate(imputed_datasets, start=1):
        alpha, nonzero_count, coef = choose_penalty_and_coefficients(dataset, outcome_col)
        penalty_rows.append(
            {
                "case": case_name,
                "display_name": CASE_TO_DISPLAY[case_name],
                "imputation": index,
                "alpha": alpha,
                "nonzero_count": nonzero_count,
                "target_nonzero": target,
                "exact_target_hit": "yes" if nonzero_count == target else "no",
            }
        )
        coefficient_frames.append(coef)

    coefficient_matrix = pd.concat(coefficient_frames, axis=1)
    coefficient_matrix.columns = [f"imp_{i}" for i in range(1, len(imputed_datasets) + 1)]
    top20 = pd.DataFrame({"variable": coefficient_matrix.index})
    top20["mean_coefficient"] = coefficient_matrix.mean(axis=1).to_numpy()
    top20["mean_abs_coefficient"] = coefficient_matrix.abs().mean(axis=1).to_numpy()
    top20["appearance_count"] = (coefficient_matrix.abs() > threshold).sum(axis=1).to_numpy()
    top20["domain"] = top20["variable"].map(infer_domain)
    top20["plain_label"] = top20["variable"].map(plain_label)
    top20 = top20.sort_values(
        by=["mean_abs_coefficient", "appearance_count", "variable"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    top20 = top20.head(target).copy()
    top20.insert(0, "rank", np.arange(1, len(top20) + 1))
    return top20, penalty_rows, coefficient_frames


def average_absolute_correlations(imputed_datasets: list[pd.DataFrame], variables: list[str]) -> pd.DataFrame:
    matrices = []
    for dataset in imputed_datasets:
        corr = dataset[variables].corr().abs()
        matrices.append(corr)
    stacked = np.stack([matrix.to_numpy(dtype=float) for matrix in matrices], axis=0)
    mean_corr = stacked.mean(axis=0)
    return pd.DataFrame(mean_corr, index=variables, columns=variables)


def select_top15(top20_df: pd.DataFrame, imputed_datasets: list[pd.DataFrame]) -> pd.DataFrame:
    ranked_variables = top20_df["variable"].tolist()
    mean_abs_corr = average_absolute_correlations(imputed_datasets, ranked_variables)
    threshold = float(CONFIG["redundancy_threshold_abs_r"])

    selected: list[str] = []
    for variable in ranked_variables:
        keep = True
        for chosen in selected:
            if float(mean_abs_corr.loc[variable, chosen]) > threshold:
                keep = False
                break
        if keep:
            selected.append(variable)
        if len(selected) == 15:
            break

    if len(selected) < 15:
        raise ValueError("Top15 selection did not reach 15 nonredundant variables")

    top15 = top20_df.loc[top20_df["variable"].isin(selected)].copy()
    top15["selected_order"] = top15["variable"].map({var: idx + 1 for idx, var in enumerate(selected)})
    top15 = top15.sort_values(by="selected_order").reset_index(drop=True)
    top15["rank"] = np.arange(1, len(top15) + 1)
    return top15[["rank", "variable", "plain_label", "domain", "mean_coefficient", "mean_abs_coefficient", "appearance_count"]]


def fit_standardized_ols(dataset: pd.DataFrame, variables: list[str], outcome_col: str) -> tuple[pd.Series, pd.Series, int]:
    x = dataset[variables].to_numpy(dtype=float)
    y = dataset[outcome_col].to_numpy(dtype=float)
    xz = StandardScaler().fit_transform(x)
    yz = StandardScaler().fit_transform(y.reshape(-1, 1)).ravel()
    design = sm.add_constant(xz, has_constant="add")
    fit = sm.OLS(yz, design).fit()
    beta = pd.Series(fit.params[1:], index=variables, dtype=float)
    se = pd.Series(fit.bse[1:], index=variables, dtype=float)
    residual_df = int(fit.df_resid)
    return beta, se, residual_df


def rubins_rules_pool(
    betas: list[pd.Series],
    ses: list[pd.Series],
    n: int,
    p: int,
) -> pd.DataFrame:
    m = len(betas)
    beta_matrix = pd.concat(betas, axis=1)
    se_matrix = pd.concat(ses, axis=1)
    beta_matrix.columns = [f"imp_{i}" for i in range(1, m + 1)]
    se_matrix.columns = [f"imp_{i}" for i in range(1, m + 1)]

    rows = []
    for variable in beta_matrix.index:
        q = beta_matrix.loc[variable].to_numpy(dtype=float)
        u = np.square(se_matrix.loc[variable].to_numpy(dtype=float))
        qbar = float(q.mean())
        ubar = float(u.mean())
        b = float(q.var(ddof=1)) if m > 1 else 0.0
        total_var = float(ubar + (1 + 1 / m) * b)
        rubin_se = math.sqrt(total_var) if total_var > 0 else 0.0

        if b <= 0 or total_var <= 0:
            rubin_df = 1_000_000.0
        elif ubar == 0:
            rubin_df = float(m - 1)
        else:
            relative_increase = ((1 + 1 / m) * b) / ubar
            rubin_df = float((m - 1) * (1 + (1 / relative_increase)) ** 2)

        t_value = qbar / rubin_se if rubin_se > 0 else 0.0
        p_value = float(2 * student_t.sf(abs(t_value), df=rubin_df)) if rubin_se > 0 else 1.0
        critical = float(student_t.ppf(0.975, df=rubin_df)) if rubin_se > 0 else 0.0
        lower = qbar - critical * rubin_se
        upper = qbar + critical * rubin_se

        rows.append(
            {
                "variable": variable,
                "beta": qbar,
                "rubin_se": rubin_se,
                "lower95": lower,
                "upper95": upper,
                "t": t_value,
                "p": p_value,
                "rubin_df": rubin_df,
                "n": n,
                "residual_df": n - p - 1,
            }
        )

    pooled = pd.DataFrame(rows)
    pooled["abs_beta"] = pooled["beta"].abs()
    return pooled


def run_ols_profile(
    case_name: str,
    top15_df: pd.DataFrame,
    imputed_datasets: list[pd.DataFrame],
    outcome_col: str,
) -> pd.DataFrame:
    variables = top15_df["variable"].tolist()
    betas: list[pd.Series] = []
    ses: list[pd.Series] = []
    residual_df = None
    for dataset in imputed_datasets:
        beta, se, residual_df = fit_standardized_ols(dataset, variables, outcome_col)
        betas.append(beta)
        ses.append(se)

    pooled = rubins_rules_pool(betas, ses, n=len(imputed_datasets[0]), p=len(variables))
    pooled["plain_label"] = pooled["variable"].map(plain_label)
    pooled["domain"] = pooled["variable"].map(infer_domain)
    pooled["case"] = case_name
    pooled["direction"] = np.where(pooled["beta"] >= 0, "positive", "negative")
    pooled = pooled.merge(
        top15_df[["variable", "rank", "mean_coefficient", "mean_abs_coefficient", "appearance_count"]],
        on="variable",
        how="left",
    )
    pooled = pooled.sort_values(by="rank").reset_index(drop=True)
    return pooled[
        [
            "case",
            "rank",
            "variable",
            "plain_label",
            "domain",
            "beta",
            "rubin_se",
            "lower95",
            "upper95",
            "t",
            "p",
            "rubin_df",
            "n",
            "residual_df",
            "direction",
            "mean_coefficient",
            "mean_abs_coefficient",
            "appearance_count",
        ]
    ]


def wrap_label(text: str, width: int = 28) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def plain_label(variable: str) -> str:
    if variable in PLAIN_LABELS:
        return PLAIN_LABELS[variable]
    label = variable
    for prefix in ("a_", "p_", "asr_", "cbcl_", "cog_", "part_", "sms_", "sai_", "amace_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
            break
    for suffix in ("_bline", "_t1", "_tscore", "_score", "_sum", "_avg", "_tot"):
        if label.endswith(suffix):
            label = label[: -len(suffix)]
    label = label.replace("__", "_").replace("_", " ")
    label = label.replace("ctq", "CTQ").replace("cbcl", "CBCL").replace("asr", "ASR").replace("cog", "cognition")
    return label.strip().capitalize()


def infer_domain(variable: str) -> str:
    name = variable.lower()
    if any(key in name for key in ("scrn", "screen", "socmedia", "games", "vid")):
        return "Screen/media"
    if any(key in name for key in ("aadis", "delq", "surules", "alc", "marj", "substance", "tob", "drug")):
        return "Substance-related"
    if any(key in name for key in ("ctq", "amace", "maltx", "malt", "abuse", "neglect", "pssc")):
        return "Trauma/adversity"
    if any(key in name for key in ("devhx", "planned", "puberty")):
        return "Developmental history"
    if any(key in name for key in ("apq", "pmq", "famhx", "famrelation", "mother", "father", "mom", "dad", "education")):
        return "Parenting/family"
    if any(key in name for key in ("ippa", "peer", "sports", "team", "social", "alienation", "trust")):
        return "Peer/social"
    if any(key in name for key in ("race", "ethnicity", "income", "gender", "demographic")):
        return "Demographic/background"
    if any(key in name for key in ("sms_", "mindfulness", "mind_t1", "body_t1", "total_t1")):
        return "Mindfulness/self-regulation"
    if any(
        key in name
        for key in ("sleep", "kss", "body", "bmi", "birth", "globalhealth", "phys_activity", "somatic", "mobility")
    ):
        return "Sleep/body"
    if any(key in name for key in ("cog_", "cognition", "fluid", "crystal", "comp", "nihtb")):
        return "Cognition"
    if any(
        key in name
        for key in ("anx", "dep", "internal", "external", "obsessive", "withdrawn", "aggressive", "rumination", "ders", "upps", "hyper", "stress", "sluggish", "mind")
    ):
        return "Emotion/internalizing"
    return "Other"


def save_union_workbook(union_tables: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(OUTPUT_DIR / "union_sets.xlsx", engine="openpyxl") as writer:
        for case_name, table in union_tables.items():
            table.to_excel(writer, sheet_name=case_name, index=False)


def write_case_csvs(artifacts: CaseArtifacts) -> None:
    artifacts.full_case.to_csv(OUTPUT_DIR / f"Case_{artifacts.case_name}.csv", index=False)
    artifacts.reduced_case.to_csv(OUTPUT_DIR / f"CaseUnion_{artifacts.case_name}.csv", index=False)
    artifacts.union_df.to_csv(OUTPUT_DIR / f"Union_{artifacts.case_name}.csv", index=False)
    artifacts.top20_df.to_csv(OUTPUT_DIR / f"Top20_{artifacts.case_name}.csv", index=False)
    artifacts.top15_df.to_csv(OUTPUT_DIR / f"Top15_{artifacts.case_name}.csv", index=False)
    artifacts.ols_df.to_csv(OUTPUT_DIR / f"OLS_Top15_{artifacts.case_name}.csv", index=False)
    for idx, dataset in enumerate(artifacts.imputed_datasets, start=1):
        dataset.to_csv(IMPUTED_DIR / f"{artifacts.case_name}_imputed_{idx}.csv", index=False)


def generate_figure2(top20_tables: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.8), constrained_layout=False)
    axes = axes.flatten()

    for ax, case_name in zip(axes, CASE_ORDER):
        table = top20_tables[case_name].head(TOP_K).copy().sort_values(by="mean_abs_coefficient")
        colors = [BLUE if value >= 0 else ORANGE for value in table["mean_coefficient"]]
        label_width = 22 if case_name in {"M1G1", "M2G1"} else 18
        labels = [wrap_label(label, label_width) for label in table["plain_label"]]
        ax.barh(labels, table["mean_coefficient"], color=colors, edgecolor="none")
        ax.axvline(0, color="#8A95A5", linewidth=0.8)
        ax.grid(axis="x", linestyle="-", alpha=0.45)
        ax.set_xlabel("Mean standardized coefficient")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=7.6, pad=12)
        ax.text(
            -0.04,
            1.07,
            f"{CASE_TO_PANEL[case_name]}. {CASE_TO_DISPLAY[case_name]}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color=TEXT,
            fontfamily=CONFIG["font_family"],
            clip_on=False,
        )
        ax.xaxis.label.set_fontfamily(CONFIG["font_family"])
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(CONFIG["font_family"])
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles = [
        Line2D([0], [0], color=BLUE, lw=8, label="Positive"),
        Line2D([0], [0], color=ORANGE, lw=8, label="Negative"),
    ]
    legend = fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
    for text in legend.get_texts():
        text.set_fontfamily(CONFIG["font_family"])
    fig.subplots_adjust(left=0.24, right=0.98, top=0.97, bottom=0.1, wspace=0.82, hspace=0.50)
    fig.savefig(
        FIGURE_DIR / "Figure2_Top10_ElasticNet.png",
        dpi=int(CONFIG["figure_dpi"]),
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)


def generate_figure3(ols_tables: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 11.6), constrained_layout=False)
    axes = axes.flatten()
    for ax, case_name in zip(axes, CASE_ORDER):
        table = ols_tables[case_name].copy().sort_values(by="rank", ascending=False)
        y_positions = np.arange(len(table))
        colors = [BLUE if value >= 0 else ORANGE for value in table["beta"]]
        markers = ["o" if value >= 0 else "D" for value in table["beta"]]
        for y, beta, lower, upper, color, marker in zip(
            y_positions,
            table["beta"],
            table["lower95"],
            table["upper95"],
            colors,
            markers,
        ):
            ax.plot([lower, upper], [y, y], color=color, linewidth=1.25)
            ax.scatter(beta, y, color=color, s=26, marker=marker, zorder=3)
        ax.axvline(0, color="#8A95A5", linewidth=0.8, linestyle="--")
        ax.grid(axis="x", linestyle="-", alpha=0.45)
        ax.set_yticks(y_positions)
        label_width = 24 if case_name in {"M1G1", "M2G1"} else 18
        ax.set_yticklabels([wrap_label(label, label_width) for label in table["plain_label"]], fontsize=6.8)
        ax.set_xlabel("Standardized coefficient, beta (95% interval)")
        ax.set_ylabel("")
        ax.tick_params(axis="y", pad=12)
        ax.text(
            -0.04,
            1.07,
            f"{CASE_TO_PANEL[case_name]}. {CASE_TO_DISPLAY[case_name]}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color=TEXT,
            fontfamily=CONFIG["font_family"],
            clip_on=False,
        )
        ax.xaxis.label.set_fontfamily(CONFIG["font_family"])
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(CONFIG["font_family"])
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", lw=1.2, label="Positive"),
        Line2D([0], [0], color=ORANGE, marker="D", lw=1.2, label="Negative"),
    ]
    legend = fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
    for text in legend.get_texts():
        text.set_fontfamily(CONFIG["font_family"])
    fig.subplots_adjust(left=0.26, right=0.98, top=0.97, bottom=0.1, wspace=0.84, hspace=0.56)
    fig.savefig(
        FIGURE_DIR / "Figure3_Top15_OLS_Rubin.png",
        dpi=int(CONFIG["figure_dpi"]),
        bbox_inches="tight",
        pad_inches=0.22,
    )
    plt.close(fig)


def generate_figure4(top20_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    domains = []
    for case_name, table in top20_tables.items():
        counts = table.head(TOP_K)["domain"].value_counts()
        row = {"case": CASE_TO_DISPLAY[case_name]}
        for domain in sorted(
            set(table["domain"])
            | {
                "Screen/media",
                "Parenting/family",
                "Trauma/adversity",
                "Substance-related",
                "Peer/social",
                "Sleep/body",
                "Developmental history",
                "Cognition",
                "Mindfulness/self-regulation",
                "Demographic/background",
                "Emotion/internalizing",
                "Other",
            }
        ):
            row[domain] = int(counts.get(domain, 0))
        domains.append(row)
    domain_df = pd.DataFrame(domains).set_index("case")
    ordered_columns = [
        column
        for column in [
            "Screen/media",
            "Parenting/family",
            "Trauma/adversity",
            "Substance-related",
            "Peer/social",
            "Sleep/body",
            "Developmental history",
            "Cognition",
            "Mindfulness/self-regulation",
            "Demographic/background",
            "Emotion/internalizing",
            "Other",
        ]
        if column in domain_df.columns
    ]
    domain_df = domain_df[ordered_columns]

    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    sns.heatmap(domain_df, annot=True, fmt="d", cmap=sns.light_palette(BLUE, as_cmap=True), cbar=False, linewidths=0.8, linecolor=WHITE, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    short_domain_labels = {
        "Screen/media": "Screen/media",
        "Parenting/family": "Parenting/family",
        "Trauma/adversity": "Trauma/adversity",
        "Substance-related": "Substance-related",
        "Peer/social": "Peer/social",
        "Sleep/body": "Sleep/body",
        "Developmental history": "Developmental\nhistory",
        "Cognition": "Cognition",
        "Mindfulness/self-regulation": "Mindfulness/\nself-regulation",
        "Demographic/background": "Demographic/\nbackground",
        "Emotion/internalizing": "Emotion/\ninternalizing",
        "Other": "Other",
    }
    wrapped_domains = [short_domain_labels.get(column, column) for column in domain_df.columns]
    ax.set_xticklabels(wrapped_domains, rotation=38, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", labelsize=8, pad=5)
    ax.tick_params(axis="y", rotation=0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(CONFIG["font_family"])
    for text in ax.texts:
        text.set_fontfamily(CONFIG["font_family"])
    fig.subplots_adjust(left=0.10, right=0.995, top=0.97, bottom=0.37)
    fig.savefig(
        FIGURE_DIR / "Figure4_Top10_DomainCounts.png",
        dpi=int(CONFIG["figure_dpi"]),
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)
    return domain_df.reset_index().rename(columns={"case": "display_case"})


def generate_figure5(case_artifacts: dict[str, CaseArtifacts]) -> pd.DataFrame:
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.8), constrained_layout=False)
    axes = axes.flatten()
    line_map = {"Original": TEXT, "Diffusion 100": BLUE, "Diffusion 500": ORANGE}

    for ax, case_name in zip(axes, CASE_ORDER):
        outcome_col = CONFIG["cases"][case_name]["outcome"]
        original = case_artifacts[case_name].full_case[outcome_col].to_numpy(dtype=float)
        diff100_df = load_diffusion_data(case_name, "100")
        diff500_df = load_diffusion_data(case_name, "500")
        diff100 = pd.to_numeric(diff100_df[outcome_col], errors="coerce").to_numpy(dtype=float)
        diff500 = pd.to_numeric(diff500_df[outcome_col], errors="coerce").to_numpy(dtype=float)

        stats100 = ks_2samp(original, diff100)
        stats500 = ks_2samp(original, diff500)
        rows.append(
            {
                "case": case_name,
                "display_case": CASE_TO_DISPLAY[case_name],
                "original_mean": float(np.mean(original)),
                "original_sd": float(np.std(original, ddof=1)),
                "diffusion100_mean": float(np.mean(diff100)),
                "diffusion100_sd": float(np.std(diff100, ddof=1)),
                "ks_100_d": float(stats100.statistic),
                "ks_100_p": float(stats100.pvalue),
                "diffusion500_mean": float(np.mean(diff500)),
                "diffusion500_sd": float(np.std(diff500, ddof=1)),
                "ks_500_d": float(stats500.statistic),
                "ks_500_p": float(stats500.pvalue),
            }
        )

        sns.kdeplot(original, ax=ax, color=line_map["Original"], linewidth=1.8, label="Original")
        sns.kdeplot(diff100, ax=ax, color=line_map["Diffusion 100"], linewidth=1.4, label="Diffusion 100")
        sns.kdeplot(diff500, ax=ax, color=line_map["Diffusion 500"], linewidth=1.4, label="Diffusion 500")
        ax.grid(axis="y", linestyle="-", alpha=0.35)
        ax.set_xlabel("PCC outcome")
        ax.set_ylabel("Density")
        ax.text(
            -0.04,
            1.07,
            f"{CASE_TO_PANEL[case_name]}. {CASE_TO_DISPLAY[case_name]}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color=TEXT,
            fontfamily=CONFIG["font_family"],
            clip_on=False,
        )
        ax.xaxis.label.set_fontfamily(CONFIG["font_family"])
        ax.yaxis.label.set_fontfamily(CONFIG["font_family"])
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(CONFIG["font_family"])
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    handles = [
        Line2D([0], [0], color=TEXT, lw=1.8, label="Original"),
        Line2D([0], [0], color=BLUE, lw=1.4, label="Diffusion 100"),
        Line2D([0], [0], color=ORANGE, lw=1.4, label="Diffusion 500"),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.018),
        columnspacing=2.2,
        handlelength=2.4,
    )
    for text in legend.get_texts():
        text.set_fontfamily(CONFIG["font_family"])
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.14, wspace=0.30, hspace=0.48)
    fig.savefig(
        FIGURE_DIR / "Figure5_Diffusion.png",
        dpi=int(CONFIG["figure_dpi"]),
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)

    diffusion_df = pd.DataFrame(rows)
    diffusion_df.to_csv(OUTPUT_DIR / "diffusion_outcome_summary.csv", index=False)
    return diffusion_df


def build_cross_case_overlap(top20_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    all_variables = sorted({variable for table in top20_tables.values() for variable in table["variable"].tolist()})
    rows = []
    for variable in all_variables:
        coefficients = {}
        signs = []
        appearance = 0
        for case_name in CASE_ORDER:
            table = top20_tables[case_name]
            match = table.loc[table["variable"] == variable, "mean_coefficient"]
            coef = float(match.iloc[0]) if not match.empty else np.nan
            coefficients[case_name] = coef
            if not np.isnan(coef):
                appearance += 1
                signs.append(np.sign(coef))

        related_substance_marker = variable == "a_aadis_obtain_parent_bline" or variable == "a_aadis_reasontotry_familyoffer_bline"
        rows.append(
            {
                "variable": variable,
                "plain_label": plain_label(variable),
                "domain": infer_domain(variable),
                "M1G1_coefficient": coefficients["M1G1"],
                "M1G2_coefficient": coefficients["M1G2"],
                "M2G1_coefficient": coefficients["M2G1"],
                "M2G23_coefficient": coefficients["M2G23"],
                "appears_M1G1": int(not np.isnan(coefficients["M1G1"])),
                "appears_M1G2": int(not np.isnan(coefficients["M1G2"])),
                "appears_M2G1": int(not np.isnan(coefficients["M2G1"])),
                "appears_M2G23": int(not np.isnan(coefficients["M2G23"])),
                "n_cases_appearing": appearance,
                "consistent_direction_yes_no": "yes" if appearance >= 2 and len(set(signs)) == 1 else "no",
                "recurring_marker_flag": "yes" if appearance >= 2 else "no",
                "family_linked_substance_marker": "yes" if related_substance_marker else "no",
            }
        )

    overlap = pd.DataFrame(rows).sort_values(
        by=["n_cases_appearing", "variable"],
        ascending=[False, True],
    )
    overlap.to_csv(OUTPUT_DIR / "cross_case_overlap.csv", index=False)
    return overlap


def build_recurring_marker_tables(
    overlap_df: pd.DataFrame, case_artifacts: dict[str, CaseArtifacts]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    recurring = overlap_df.loc[overlap_df["n_cases_appearing"] >= 2].copy().reset_index(drop=True)
    recurring.to_csv(OUTPUT_DIR / "recurring_markers.csv", index=False)

    glossary_vars: set[str] = set(recurring["variable"].tolist())
    for case_name, artifacts in case_artifacts.items():
        glossary_vars.update(artifacts.top20_df.head(10)["variable"].tolist())
        glossary_vars.update(artifacts.ols_df["variable"].tolist())
    glossary_vars = set(sorted(glossary_vars))
    glossary = pd.DataFrame(
        {
            "variable": list(glossary_vars),
            "plain_label": [plain_label(variable) for variable in glossary_vars],
            "domain": [infer_domain(variable) for variable in glossary_vars],
        }
    )
    glossary = glossary.sort_values(by=["domain", "plain_label", "variable"]).reset_index(drop=True)
    glossary.to_csv(OUTPUT_DIR / "selected_variable_glossary.csv", index=False)
    return recurring, glossary


def build_master_summary(
    case_artifacts: dict[str, CaseArtifacts],
    diffusion_df: pd.DataFrame,
    penalties_df: pd.DataFrame,
) -> pd.DataFrame:
    diffusion_lookup = diffusion_df.set_index("case")
    rows = []
    for case_name in CASE_ORDER:
        artifacts = case_artifacts[case_name]
        penalty_subset = penalties_df.loc[penalties_df["case"] == case_name]
        rows.append(
            {
                "case": case_name,
                "display_case": CASE_TO_DISPLAY[case_name],
                "n": len(artifacts.full_case),
                "union_set_size": len(artifacts.union_df),
                "primary_l1_ratio": float(CONFIG["elastic_net_l1_ratio"]),
                "mean_alpha": float(penalty_subset["alpha"].mean()),
                "min_alpha": float(penalty_subset["alpha"].min()),
                "max_alpha": float(penalty_subset["alpha"].max()),
                "nonzero_range": f"{int(penalty_subset['nonzero_count'].min())}-{int(penalty_subset['nonzero_count'].max())}",
                "top5_variables": ", ".join(artifacts.top20_df.head(5)["variable"].tolist()),
                "ks_500_d": float(diffusion_lookup.loc[case_name, "ks_500_d"]),
                "ks_500_p": float(diffusion_lookup.loc[case_name, "ks_500_p"]),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "master_summary.csv", index=False)
    return summary


def write_workbooks(
    clean_with_outcomes: pd.DataFrame,
    outcome_audit_df: pd.DataFrame,
    baseline_variables: list[str],
    missing_report: pd.DataFrame,
    case_artifacts: dict[str, CaseArtifacts],
    diffusion_df: pd.DataFrame,
    overlap_df: pd.DataFrame,
    recurring_df: pd.DataFrame,
    glossary_df: pd.DataFrame,
    penalties_df: pd.DataFrame,
    master_summary_df: pd.DataFrame,
    domain_counts_df: pd.DataFrame,
) -> None:
    variable_df = pd.DataFrame({"Variable Name": baseline_variables})
    with pd.ExcelWriter(SUBMISSION_WORKBOOK, engine="openpyxl") as writer:
        clean_with_outcomes.to_excel(writer, sheet_name="Clean_78", index=False)
        outcome_audit_df.to_excel(writer, sheet_name="Outcome_audit", index=False)
        variable_df.to_excel(writer, sheet_name="Variable_dictionary", index=False)
        missing_report.to_excel(writer, sheet_name="Missing_report", index=False)

        for case_name in CASE_ORDER:
            artifacts = case_artifacts[case_name]
            artifacts.full_case.to_excel(writer, sheet_name=f"Case_{case_name}"[:31], index=False)
            artifacts.reduced_case.to_excel(writer, sheet_name=f"CaseUnion_{case_name}"[:31], index=False)
            artifacts.union_df.to_excel(writer, sheet_name=f"Union_{case_name}"[:31], index=False)
            artifacts.top20_df.to_excel(writer, sheet_name=f"Top20_{case_name}"[:31], index=False)
            artifacts.top15_df.to_excel(writer, sheet_name=f"Top15_{case_name}"[:31], index=False)
            artifacts.ols_df.to_excel(writer, sheet_name=f"OLS_{case_name}"[:31], index=False)
            for idx, dataset in enumerate(artifacts.imputed_datasets, start=1):
                dataset.to_excel(writer, sheet_name=f"{case_name}_imp{idx}"[:31], index=False)

        for case_name in CASE_ORDER:
            diff100 = load_diffusion_data(case_name, "100")
            diff500 = load_diffusion_data(case_name, "500")
            diff100.to_excel(writer, sheet_name=f"Diff100_{case_name}"[:31], index=False)
            diff500.to_excel(writer, sheet_name=f"Diff500_{case_name}"[:31], index=False)

        diffusion_df.to_excel(writer, sheet_name="Audit_diffusion", index=False)
        overlap_df.to_excel(writer, sheet_name="Audit_overlap", index=False)
        recurring_df.to_excel(writer, sheet_name="Recurring_markers", index=False)
        glossary_df.to_excel(writer, sheet_name="Glossary", index=False)
        penalties_df.to_excel(writer, sheet_name="Final_penalties", index=False)
        master_summary_df.to_excel(writer, sheet_name="Master_summary", index=False)
        domain_counts_df.to_excel(writer, sheet_name="Domain_counts", index=False)

    with pd.ExcelWriter(SUPPLEMENT_WORKBOOK, engine="openpyxl") as writer:
        penalties_df.to_excel(writer, sheet_name="Penalties", index=False)
        diffusion_df.to_excel(writer, sheet_name="Diffusion", index=False)
        overlap_df.to_excel(writer, sheet_name="Overlap", index=False)
        recurring_df.to_excel(writer, sheet_name="Recurring_markers", index=False)
        glossary_df.to_excel(writer, sheet_name="Glossary", index=False)
        for case_name in CASE_ORDER:
            artifacts = case_artifacts[case_name]
            artifacts.union_df.to_excel(writer, sheet_name=f"Union_{case_name}"[:31], index=False)
            artifacts.top20_df.to_excel(writer, sheet_name=f"Top20_{case_name}"[:31], index=False)
            artifacts.top15_df.to_excel(writer, sheet_name=f"Top15_{case_name}"[:31], index=False)
            artifacts.ols_df.to_excel(writer, sheet_name=f"OLS_{case_name}"[:31], index=False)

    for workbook_path in (SUBMISSION_WORKBOOK, SUPPLEMENT_WORKBOOK):
        workbook = openpyxl.load_workbook(workbook_path)
        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.columns:
                lengths = [len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells[:100]]
                width = min(max(max(lengths) + 2, 10), 34)
                worksheet.column_dimensions[column_cells[0].column_letter].width = width
        workbook.save(workbook_path)


def write_analysis_report(
    case_artifacts: dict[str, CaseArtifacts],
    penalties_df: pd.DataFrame,
    diffusion_df: pd.DataFrame,
) -> None:
    lines = [
        "# NAMT analysis report",
        "",
        f"Input workbook: `{WORKBOOK.name}`",
        f"Clean sheet: `{CLEAN_SHEET}`",
        "",
        "## Case checks",
    ]
    for case_name in CASE_ORDER:
        artifacts = case_artifacts[case_name]
        lines.append(
            f"- {case_name} ({CASE_TO_DISPLAY[case_name]}): n = {len(artifacts.full_case)}, union set = {len(artifacts.union_df)}, Top20 = {len(artifacts.top20_df)}, Top15 = {len(artifacts.top15_df)}"
        )

    lines.extend(["", "## Elastic Net penalties"])
    for row in penalties_df.itertuples():
        lines.append(
            f"- {row.case}, imputation {row.imputation}: alpha = {row.alpha:.8f}, nonzero = {row.nonzero_count}, exact target hit = {row.exact_target_hit}"
        )

    lines.extend(["", "## Diffusion outcome fidelity"])
    for row in diffusion_df.itertuples():
        lines.append(
            f"- {row.case}: KS500 D = {row.ks_500_d:.3f}, p = {row.ks_500_p:.4f}, original mean = {row.original_mean:.3f}, diffusion500 mean = {row.diffusion500_mean:.3f}"
        )

    (OUTPUT_DIR / "NAMT_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def build_case_artifacts(clean_df: pd.DataFrame, baseline_variables: list[str]) -> dict[str, CaseArtifacts]:
    case_frames = build_case_datasets(clean_df, baseline_variables)
    union_tables: dict[str, pd.DataFrame] = {}
    artifacts_map: dict[str, CaseArtifacts] = {}

    for case_name in CASE_ORDER:
        full_case = case_frames[case_name]
        outcome_col = str(CONFIG["cases"][case_name]["outcome"])
        pearson_df = pearson_screen(full_case, outcome_col)
        xgb_df = xgboost_screen(full_case, outcome_col)
        union_df = build_union_table(pearson_df, xgb_df)
        union_variables = union_df["variable"].tolist()
        reduced_case = full_case[[RECORD_ID_COL, GROUP_COL, GROUP_LABEL_COL, *union_variables, outcome_col]].copy()
        full_case.attrs["case_name"] = case_name
        reduced_case.attrs["case_name"] = case_name
        imputed_datasets = impute_union_case(reduced_case.drop(columns=[RECORD_ID_COL, GROUP_COL, GROUP_LABEL_COL]), union_variables, outcome_col)
        top20_df, alpha_rows, _ = run_elastic_net_profile(case_name, imputed_datasets, outcome_col)
        top15_df = select_top15(top20_df, imputed_datasets)
        ols_df = run_ols_profile(case_name, top15_df, imputed_datasets, outcome_col)

        artifacts = CaseArtifacts(
            case_name=case_name,
            display_name=CASE_TO_DISPLAY[case_name],
            outcome_col=outcome_col,
            full_case=full_case,
            reduced_case=reduced_case,
            union_df=union_df,
            imputed_datasets=imputed_datasets,
            top20_df=top20_df,
            top15_df=top15_df,
            ols_df=ols_df,
            alpha_rows=alpha_rows,
        )
        write_case_csvs(artifacts)
        union_tables[case_name] = union_df
        artifacts_map[case_name] = artifacts

    save_union_workbook(union_tables)
    return artifacts_map


def main() -> None:
    reset_output_dirs()
    configure_plotting(CONFIG["font_family"])

    clean_df = read_workbook_sheet(CLEAN_SHEET)
    clean_df, missing_report = recode_missing(clean_df)
    clean_df, outcome_audit_df = attach_outcomes(clean_df)
    outcome_audit_df.to_csv(OUTPUT_DIR / "outcome_source_audit.csv", index=False)
    clean_df.to_csv(OUTPUT_DIR / "Clean_78_analysis.csv", index=False)
    missing_report.to_csv(OUTPUT_DIR / "missing_report.csv", index=False)

    baseline_variables = load_baseline_variables()
    case_artifacts = build_case_artifacts(clean_df, baseline_variables)

    top20_tables = {case_name: artifacts.top20_df for case_name, artifacts in case_artifacts.items()}
    ols_tables = {case_name: artifacts.ols_df for case_name, artifacts in case_artifacts.items()}
    penalties_df = pd.DataFrame([row for artifacts in case_artifacts.values() for row in artifacts.alpha_rows])
    penalties_df.to_csv(OUTPUT_DIR / "final_penalties.csv", index=False)

    generate_figure2(top20_tables)
    generate_figure3(ols_tables)
    domain_counts_df = generate_figure4(top20_tables)
    diffusion_df = generate_figure5(case_artifacts)
    overlap_df = build_cross_case_overlap(top20_tables)
    recurring_df, glossary_df = build_recurring_marker_tables(overlap_df, case_artifacts)
    master_summary_df = build_master_summary(case_artifacts, diffusion_df, penalties_df)

    write_workbooks(
        clean_with_outcomes=clean_df,
        outcome_audit_df=outcome_audit_df,
        baseline_variables=baseline_variables,
        missing_report=missing_report,
        case_artifacts=case_artifacts,
        diffusion_df=diffusion_df,
        overlap_df=overlap_df,
        recurring_df=recurring_df,
        glossary_df=glossary_df,
        penalties_df=penalties_df,
        master_summary_df=master_summary_df,
        domain_counts_df=domain_counts_df,
    )
    write_analysis_report(case_artifacts, penalties_df, diffusion_df)

    print(f"Analysis outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

