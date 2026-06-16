"""
Evaluate performance of nnU-Net models on Jessa test set

This script:
1. Loads the summaries of test information for 3 different models on Jessa test set of 20 cases
2. Makes a dataframe with performance information for all cases and models, 
with detailed info for pancreatic lesion and DSC info for all 13 structures
3. Makes results tables with DSC info to export to LaTex
4. Produces graphs for detailed look at lesion segmentation:
boxplots of lesion DSC, scatterplot of lesion DSC vs lesion volume (voxels), 
violin plots of lesion volume errors, Bland-Altman plots for lesion segmentation
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# =============================================================================
# SETTINGS
# =============================================================================

RESULTS_DIR = Path("Results_Jessa")
RESULTS_DIR.mkdir(exist_ok=True)

METADATA_FILE = os.path.join(  # File with info on type of surgery and cancer indication
    RESULTS_DIR,
    "CT_metadata_add.csv"
)

SUMMARY_FILES = {
    "Lesion_Fold0": "lesion_test_summary_fold0_jessa.json",
    "Lesion_Ensemble": "lesion_test_summary_ensemble_jessa.json",
    "LesionPlus_Fold0": "lesionplus_test_summary_fold0_jessa.json",
}


CLASS_NAMES = {
    "3": "aorta",
    "5": "celiac_artery",
    "7": "common_bile_duct",
    "8": "duodenum",
    "18": "pancreas_body",
    "19": "pancreas_head",
    "20": "pancreas_tail",
    "21": "pancreatic_duct",
    "22": "postcava",
    "24": "spleen",
    "26": "superior_mesenteric_artery",
    "27": "veins",
    "28": "pancreatic_lesion"
}

MODELS = list(SUMMARY_FILES.keys())

# helper function for formatting
def format_mean_sd(mean_val, sd_val):
    return f"{mean_val:.2f} ({sd_val:.3f})"


# =============================================================================
# LOAD JSON FILES
# =============================================================================

summaries = {}

for model_name, filename in SUMMARY_FILES.items():
    path = os.path.join(RESULTS_DIR, filename)

    with open(path, "r") as f:
        summaries[model_name] = json.load(f)

print(f"Loaded {len(summaries)} summary files.")


# =============================================================================
# PER-CASE DATAFRAME
# =============================================================================

case_rows = []

for model_name, summary in summaries.items():

    cases = summary["metric_per_case"]

    for case_idx, case in enumerate(cases):

        # ---------------------------------------------------------------------
        # Extract filename information
        # ---------------------------------------------------------------------

        reference_file = os.path.basename(
            case["reference_file"]
        )

        filename = reference_file.replace(".nii.gz", "")

        scan_id = filename # For Jessa dataset: CAPS1090.nii.gz -> CAPS1090

        # ---------------------------------------------------------------------
        # Lesion metrics
        # ---------------------------------------------------------------------

        lesion = case["metrics"].get("28", {})  # because class 28 is pancreatic_lesion

        lesion_dice = lesion.get("Dice", np.nan)
        lesion_iou = lesion.get("IoU", np.nan)

        lesion_tp = lesion.get("TP", np.nan)
        lesion_fp = lesion.get("FP", np.nan)
        lesion_fn = lesion.get("FN", np.nan)

        n_pred = lesion.get("n_pred", np.nan)
        n_ref = lesion.get("n_ref", np.nan)

        if pd.notna(n_ref) and n_ref > 0:
            lesion_ve = (n_pred - n_ref) / n_ref
            lesion_absve = abs(n_pred - n_ref) / n_ref
        else:
            lesion_ve = np.nan
            lesion_absve = np.nan

        # ---------------------------------------------------------------------
        # Main row
        # ---------------------------------------------------------------------

        row = {
            "Model": model_name,
            "Case": case_idx + 1,
            "Scan_ID": scan_id,
            "Reference_File": case["reference_file"],
            "Prediction_File": case["prediction_file"],

            "Lesion_DSC": lesion_dice,
            "Lesion_IoU": lesion_iou,

            "Lesion_TP": lesion_tp,
            "Lesion_FP": lesion_fp,
            "Lesion_FN": lesion_fn,

            "Lesion_n_pred": n_pred,
            "Lesion_n_ref": n_ref,

            "Lesion_VE": lesion_ve,
            "Lesion_AbsVE": lesion_absve,

            "Lesion_Volume_Voxels": n_ref
        }

        # ---------------------------------------------------------------------
        # Add DSC for all structures
        # ---------------------------------------------------------------------

        for cls, structure in CLASS_NAMES.items():

            metrics = case["metrics"].get(cls, {})

            row[f"{structure}_DSC"] = (
                metrics.get("Dice", np.nan)
            )

            n_pred_cls = metrics.get("n_pred", np.nan)
            n_ref_cls = metrics.get("n_ref", np.nan)

            if pd.notna(n_ref_cls) and n_ref_cls > 0:
                ve = (n_pred_cls - n_ref_cls) / n_ref_cls
            else:
                ve = np.nan

            row[f"{structure}_VE"] = ve

        case_rows.append(row)

all_cases_jessa_df = pd.DataFrame(case_rows)


# ---------------------------------------------
# ADD METADATA (TypeSurgery, Indication)
# ---------------------------------------------

metadata_df = pd.read_csv(METADATA_FILE)

metadata_df = metadata_df.rename(
    columns={
        "ScanID": "Scan_ID"
    }
)

all_cases_jessa_df = all_cases_jessa_df.merge(
    metadata_df,
    on="Scan_ID",
    how="left"
)

# ---------------------------------------------
# EXCLUDE CASES WITH INCORRECT REFERENCE MASK
# ---------------------------------------------

all_cases_jessa_df = all_cases_jessa_df[
    all_cases_jessa_df["Scan_ID"] != "CAPS1350"
].copy()

print(
    "Excluded CAPS1350 due to segmentation export error."
)

all_cases_jessa_df = all_cases_jessa_df[
    all_cases_jessa_df["Scan_ID"] != "CAPS1540"
].copy()

print(
    "Excluded CAPS1540 due to error in ground truth lesion."
)

all_cases_jessa_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "all_cases_jessa.csv"
    ),
    index=False
)

print("Saved all_cases_jessa.csv")



# =============================================================================
# CASE CATEGORY FOR PLOTS
# =============================================================================

def classify_case(row):

    if row["Lesion_n_ref"] == 0:
        return "No lesion"

    if row["Indication"] == 0:
        return "PDAC"

    if row["Indication"] == 1:
        return "pNET"

    return "Other"

all_cases_jessa_df["Case_Type"] = (
    all_cases_jessa_df
    .apply(classify_case, axis=1)
)

CASE_COLORS = {
    "PDAC": "#d62728",
    "pNET": "#1f77b4",
    "No lesion": "#2ca02c",
    "Other": "#7f7f7f"
}

# Check how many cases in each category
cohort_summary = (
    all_cases_jessa_df
    .drop_duplicates("Scan_ID")
    .groupby("Case_Type")
    .size()
)

print(cohort_summary)

# Result
# Case_Type
# No lesion    3
# Other        5
# PDAC         5
# pNET         5

# =============================================================================
# OVERALL STATISTICS DATAFRAME - mean over models - just for info; not reported
# =============================================================================

overall_rows = []

for model_name, summary in summaries.items():

    foreground_dsc = summary["foreground_mean"]["Dice"]

    lesion_stats = summary["mean"]["28"]

    lesion_dsc = lesion_stats["Dice"]
    lesion_iou = lesion_stats["IoU"]

    model_cases = all_cases_jessa_df[
        all_cases_jessa_df["Model"] == model_name
    ]

    mean_ve = model_cases["Lesion_VE"].mean()
    mean_absve = model_cases["Lesion_AbsVE"].mean()

    dsc_13 = []

    for cls in CLASS_NAMES:
        dsc_13.append(
            summary["mean"][cls]["Dice"]
        )

    mean_dsc_13 = np.nanmean(dsc_13)

    overall_rows.append({
        "Model": model_name,
        "Foreground_DSC": foreground_dsc,
        "Mean_DSC_13": mean_dsc_13,
        "Lesion_DSC": lesion_dsc,
        "Lesion_IoU": lesion_iou,
        "Mean_Lesion_VE": mean_ve,
        "Mean_Lesion_AbsVE": mean_absve
    })

overall_df = pd.DataFrame(overall_rows)

overall_df.to_csv(
    os.path.join(RESULTS_DIR, "overall_stats.csv"),
    index=False
)

print("Saved overall_stats.csv")

# Look at celiac artery volume error
celiac_summary = (
    all_cases_jessa_df
    .groupby("Model")["celiac_artery_VE"]
    .agg(["mean", "std", "median"])
)

print(celiac_summary)

# Result
#                       mean       std    median
# Model                                         
# LesionPlus_Fold0  1.248768  0.867601  1.265568
# Lesion_Ensemble   1.257812  0.906918  1.213331
# Lesion_Fold0      1.242242  0.877840  1.182934

# =============================================================================
# 13 STRUCTURES TABLES
# =============================================================================

# -------------------------
# Main manuscript table
# -------------------------

table13_main = pd.DataFrame(
    index=[
        f"{structure.replace('_', ' ').title()} ({cls})"
        for cls, structure in CLASS_NAMES.items()
    ]
)

for model_name in MODELS:

    summary = summaries[model_name]

    model_cases = all_cases_jessa_df[
        all_cases_jessa_df["Model"] == model_name
    ]

    column = []

    for cls, structure_name in CLASS_NAMES.items():

        mean_dsc = summary["mean"][cls]["Dice"]

        sd_dsc = model_cases[
            f"{structure_name}_DSC"
        ].std()

        column.append(
            format_mean_sd(mean_dsc, sd_dsc)
        )

    table13_main[model_name] = column

# rename columns
table13_main.columns = [
    "Lesion Fold 0",
    "Lesion Ensemble",
    "LesionPlus Fold 0"
]

# add summary rows

mean13_row = []

for model_name in MODELS:

    dscs = [
        summaries[model_name]["mean"][cls]["Dice"]
        for cls in CLASS_NAMES
    ]

    mean13_row.append(
        f"{np.nanmean(dscs):.2f}"
    )

table13_main.loc["Mean DSC (13 structures)"] = mean13_row


# export latex

with open(
    os.path.join(
        RESULTS_DIR,
        "dsc_13_main.tex"
    ),
    "w"
) as f:

    f.write(
        table13_main.to_latex(
            escape=False,
            column_format="lccc"
        )
    )

print("Saved dsc_13_main.tex")


# =============================================================================
# BOXPLOT of DSC for pancreatic lesion 
# =============================================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=all_cases_jessa_df,
    x="Model",
    y="Lesion_DSC",
    color="lightblue"
)

sns.stripplot(
    data=all_cases_jessa_df,
    x="Model",
    y="Lesion_DSC",
    hue="Case_Type",
    palette=CASE_COLORS,
    dodge=False,
    jitter=0.2,
    alpha=0.8
)

plt.legend(
    title="Case Type",
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False
)

plt.xlabel(
    "Model",
    fontsize=14
)

plt.ylabel(
    "Lesion DSC",
    fontsize=14
)

plt.xticks(
    rotation=45,
    fontsize=12
)

plt.yticks(
    fontsize=12
)

plt.tight_layout()
plt.subplots_adjust(right=0.80)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "lesion_dsc_boxplot_Jessa.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved lesion_dsc_boxplot.png")


# =============================================================================
# DSC VS LESION VOLUME
# =============================================================================

MARKERS = {
    "Lesion Fold 0": "o",
    "Lesion Ensemble": "s",
    "LesionPlus Fold 0": "^"
}

main_df = all_cases_jessa_df[
    all_cases_jessa_df["Model"].isin(MODELS)
].copy()

main_df["Model"] = main_df["Model"].replace({
    "Lesion_Fold0": "Lesion Fold 0",
    "Lesion_Ensemble": "Lesion Ensemble",
    "LesionPlus_Fold0": "LesionPlus Fold 0"
})

plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=main_df,
    x="Lesion_Volume_Voxels",
    y="Lesion_DSC",
    hue="Case_Type",
    style="Model",
    markers=MARKERS,
    palette=CASE_COLORS,
    s=80
)

plt.xscale("log")

plt.xlabel(
    "Lesion volume (voxels)",
    fontsize=14
)

plt.ylabel(
    "Lesion DSC",
    fontsize=14
)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.legend(
    title="Model",
    fontsize=11,
    title_fontsize=12
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "lesion_volume_vs_dsc_Jessa.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved lesion_volume_vs_dsc_Jessa.png")


# ==============================================
# Pancreatic lesion performance
# ==============================================
# How many cases have DSC=0 for each model?
zero_counts = (
    all_cases_jessa_df
    .groupby("Model")["Lesion_DSC"]
    .apply(lambda x: (x == 0).sum())
    .reset_index(name="N_DSC_0")
)

print(zero_counts)
# Result:
#      Model              N_DSC_0
# 0  LesionPlus_Fold0       10
# 1   Lesion_Ensemble       11
# 2      Lesion_Fold0       12


# =============================================================================
# VOLUME ERROR VIOLIN PLOTS
# =============================================================================

plot_df = all_cases_jessa_df[
    all_cases_jessa_df["Model"].isin(MODELS)
].copy()

plot_df["Model"] = plot_df["Model"].replace({
    "Lesion_Fold0": "Lesion Fold 0",
    "Lesion_Ensemble": "Lesion Ensemble",
    "LesionPlus_Fold0": "LesionPlus Fold 0"
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)


# SIGNED VOLUME ERROR
# =============================================================================

sns.violinplot(
    data=plot_df,
    x="Model",
    y="Lesion_VE",
    ax=axes[0],
    cut=0,
    color="lightblue",
    inner="quartile"
)

sns.stripplot(
    data=plot_df,
    x="Model",
    y="Lesion_VE",
    hue="Case_Type",
    palette=CASE_COLORS,
    jitter=0.2,
    size=4,
    ax=axes[0]
)

axes[0].axhline(
    0,
    linestyle="--"
)

axes[0].set_title(
    "Signed volume error",
    fontsize=15
)

axes[0].set_ylabel(
    "Volume error",
    fontsize=14
)

axes[0].set_xlabel(
    "",
    fontsize=14
)

axes[0].set_ylim(-1, 3)

axes[0].tick_params(
    axis="both",
    labelsize=12
)


# ABSOLUTE VOLUME ERROR
# =============================================================================

sns.violinplot(
    data=plot_df,
    x="Model",
    y="Lesion_AbsVE",
    ax=axes[1],
    cut=0,
    color="lightblue",
    inner="quartile"
)

sns.stripplot(
    data=plot_df,
    x="Model",
    y="Lesion_AbsVE",
    hue="Case_Type",
    palette=CASE_COLORS,
    jitter=0.2,
    size=4,
    ax=axes[1]
)


axes[1].set_title(
    "Absolute volume error",
    fontsize=15
)

axes[1].set_ylabel(
    "Absolute volume error",
    fontsize=14
)

axes[1].set_xlabel(
    "",
    fontsize=14
)

axes[1].set_ylim(0, 3)

axes[1].tick_params(
    axis="both",
    labelsize=12
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "volume_error_violinplots.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# =============================================================================
# BLAND-ALTMAN PLOT
# =============================================================================
# cases without tumor correctly predicted as no tumor will be silently dropped
# because their mean volume is zero and we use a log scale on the x-axis


display_names = {
    "Lesion_Fold0": "Lesion Fold 0",
    "Lesion_Ensemble": "Lesion Ensemble",
    "LesionPlus_Fold0": "LesionPlus Fold 0"
}

CASE_MARKERS = {
    "PDAC": "o",
    "pNET": "^",
    "No lesion": "s",
    "Other": "D"
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 6),
    sharey=True
)

for ax, model in zip(axes, MODELS):

    df = all_cases_jessa_df[
        all_cases_jessa_df["Model"] == model
    ].copy()

    mean_volume = (
        df["Lesion_n_ref"] +
        df["Lesion_n_pred"]
    ) / 2

    volume_difference = (
        df["Lesion_n_pred"] -
        df["Lesion_n_ref"]
    )

    # -------------------------------------------------------------------------
    # Bias and limits of agreement
    # -------------------------------------------------------------------------

    bias = volume_difference.mean()

    sd = volume_difference.std()

    loa_upper = bias + 1.96 * sd
    loa_lower = bias - 1.96 * sd

    # -------------------------------------------------------------------------
    # Scatter plot
    # -------------------------------------------------------------------------

    for case_type, color in CASE_COLORS.items():

        subset = df[df["Case_Type"] == case_type]

        if len(subset) == 0:
            continue

        mean_volume_subset = (
            subset["Lesion_n_ref"] +
            subset["Lesion_n_pred"]
        ) / 2

        volume_difference_subset = (
            subset["Lesion_n_pred"] -
            subset["Lesion_n_ref"]
        )

        point_size = 70 if case_type == "No lesion" else 40

        ax.scatter(
            mean_volume_subset,
            volume_difference_subset,
            color=color,
            marker=CASE_MARKERS[case_type],
            alpha=0.7,
            s=point_size,
            label=case_type
        )

    # -------------------------------------------------------------------------
    # Bland-Altman lines
    # -------------------------------------------------------------------------

    ax.axhline(
        bias,
        linestyle="--",
        linewidth=2
    )

    ax.axhline(
        loa_upper,
        linestyle=":",
        linewidth=2
    )

    ax.axhline(
        loa_lower,
        linestyle=":",
        linewidth=2
    )

    # -------------------------------------------------------------------------
    # Axes formatting
    # -------------------------------------------------------------------------

    ax.set_xscale("log")

    ax.set_title(
        display_names[model],
        fontsize=16
    )

    ax.set_xlabel(
        "Mean lesion volume (voxels)",
        fontsize=15
    )

    ax.tick_params(
        axis="both",
        labelsize=12
    )

    # -------------------------------------------------------------------------
    # Text box with summary statistics
    # -------------------------------------------------------------------------

    ax.text(
        0.03,
        0.97,
        (
            f"Bias = {bias:.0f}\n"
            f"LoA = [{loa_lower:.0f}, {loa_upper:.0f}]"
        ),
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=13,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8
        )
    )

# -------------------------------------------------------------------------
# Shared y-axis label
# -------------------------------------------------------------------------

axes[0].set_ylabel(
    "Predicted - reference volume (voxels)",
    fontsize=15
)

# -------------------------------------------------------------------------
# Single legend below figure
# -------------------------------------------------------------------------

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=4,
    fontsize=14,
    frameon=False
)

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "bland_altman_volume_Jessa.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved bland_altman_volume.png")

# Look at large positive or negative values in Bland-Altman, for Lesion_Ensemble
#----------------------------------------------------------
# Look at the cases with largest positive Bland-Altman differences
ensemble_df = all_cases_jessa_df[
    all_cases_jessa_df["Model"] == "Lesion_Ensemble"
]

ensemble_df["BA_Difference"] = (
    ensemble_df["Lesion_n_pred"]
    - ensemble_df["Lesion_n_ref"]
)

ensemble_df.sort_values(
    "BA_Difference",
    ascending=False
)[
    [
        "Scan_ID",
        "Lesion_n_ref",
        "Lesion_n_pred",
        "BA_Difference",
        "Lesion_VE",
        "Lesion_DSC"
    ]
].head(10)

# Largest negative 
ensemble_df.sort_values(
    "BA_Difference"
)[
    [
        "Scan_ID",
        "Lesion_n_ref",
        "Lesion_n_pred",
        "BA_Difference",
        "Lesion_VE",
        "Lesion_DSC"
    ]
].head(10)

# ========================================================
# Horizontal boxplot of signed VE
#=========================================================
# Reshape to long format
ve_columns = [
    f"{structure}_VE"
    for structure in CLASS_NAMES.values()
]

ve_long = all_cases_jessa_df.melt(
    id_vars=["Model"],
    value_vars=ve_columns,
    var_name="Structure",
    value_name="VE"
)

ve_long["Structure"] = (
    ve_long["Structure"]
    .str.replace("_VE", "")
    .str.replace("_", " ")
    .str.title()
)
# Version 1: only Lesion Ensemble model
#========================================================
ensemble_long = ve_long[
    ve_long["Model"] == "Lesion_Ensemble"
]

plt.figure(figsize=(8, 8))

sns.boxplot(
    data=ensemble_long,
    y="Structure",
    x="VE",
    orient="h",
    color="lightblue"
)

plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel(
    "Signed relative volume error"
)

plt.ylabel("")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "volume_error_boxplots_ensemble.png"
    ),
    dpi=300
)



# Version 2: all three models
#======================================================
plt.figure(figsize=(10, 8))

sns.boxplot(
    data=ve_long,
    y="Structure",
    x="VE",
    hue="Model",
    orient="h"
)


plt.axvline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel(
    "Signed relative volume error", fontsize=14
)

plt.ylabel("")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "volume_error_boxplots_all_models.png"
    ),
    dpi=300
)

# Quick overview of median per structure per model
ve_columns = [
    f"{structure}_VE"
    for structure in CLASS_NAMES.values()
]

median_ve_table = (
    all_cases_jessa_df
    .groupby("Model")[ve_columns]
    .median()
    .T
)

median_ve_table = median_ve_table.round(2)

print(median_ve_table)
# ========================================================
# Supplementary table with data for each case for Lesion Ensemble model
# ========================================================
ensemble_df = all_cases_jessa_df[
    all_cases_jessa_df["Model"] == "Lesion_Ensemble"
].copy()

supp_table = ensemble_df[
    [
        "Scan_ID",
        "Indication",
        "Lesion_DSC",
        "Lesion_VE",
        "pancreatic_duct_DSC",
        "pancreatic_duct_VE",
        "common_bile_duct_DSC",
        "common_bile_duct_VE"
    ]
].copy()

# Round to two decimals
metric_cols = [
    "Lesion_DSC",
    "Lesion_VE",
    "pancreatic_duct_DSC",
    "pancreatic_duct_VE",
    "common_bile_duct_DSC",
    "common_bile_duct_VE"
]

supp_table[metric_cols] = (
    supp_table[metric_cols]
    .round(2)
)

# Explain indication labels
INDICATION_MAP = {
    0: "PDAC",
    1: "pNET",
    2: "Pancreatitis",
    3: "SPEN",
    4: "Duodenal mal.",
    5: "IPMN"
}

supp_table["Indication"] = (
    supp_table["Indication"]
    .map(INDICATION_MAP)
)



supp_table = supp_table.rename(
    columns={
        "Scan_ID": "Scan ID",
        "Lesion_DSC": "Lesion DSC",
        "Lesion_VE": "Lesion VE",
        "pancreatic_duct_DSC": "Pancreatic duct DSC",
        "pancreatic_duct_VE": "Pancreatic duct VE",
        "common_bile_duct_DSC": "CBD DSC",
        "common_bile_duct_VE": "CBD VE"
    }
)
# Make sure order is what we want
supp_table = supp_table[
    [
        "Scan ID",
        "Indication",
        "Lesion DSC",
        "Lesion VE",
        "Pancreatic duct DSC",
        "Pancreatic duct VE",
        "CBD DSC",
        "CBD VE"
    ]
]

# Export to LaTex

latex_table = supp_table.to_latex(
    index=False,
    na_rep="--",
    float_format="%.2f",
    escape=False
)

with open(
    os.path.join(
        RESULTS_DIR,
        "supplementary_case_table.tex"
    ),
    "w",
    encoding="utf-8"
) as f:
    f.write(latex_table)

print("Saved supplementary_case_table.tex")

# ========================================================
# Supplementary table with data for each case for Lesion Fold 0 model
# ========================================================
foldzero_df = all_cases_jessa_df[
    all_cases_jessa_df["Model"] == "Lesion_Fold0"
].copy()

supp_table = foldzero_df[
    [
        "Scan_ID",
        "Indication",
        "Lesion_DSC",
        "Lesion_VE",
        "pancreatic_duct_DSC",
        "pancreatic_duct_VE",
        "common_bile_duct_DSC",
        "common_bile_duct_VE"
    ]
].copy()

# Round to two decimals
metric_cols = [
    "Lesion_DSC",
    "Lesion_VE",
    "pancreatic_duct_DSC",
    "pancreatic_duct_VE",
    "common_bile_duct_DSC",
    "common_bile_duct_VE"
]

supp_table[metric_cols] = (
    supp_table[metric_cols]
    .round(2)
)

# Explain indication labels
INDICATION_MAP = {
    0: "PDAC",
    1: "pNET",
    2: "Pancreatitis",
    3: "SPEN",
    4: "Duodenal mal.",
    5: "IPMN"
}

supp_table["Indication"] = (
    supp_table["Indication"]
    .map(INDICATION_MAP)
)



supp_table = supp_table.rename(
    columns={
        "Scan_ID": "Scan ID",
        "Lesion_DSC": "Lesion DSC",
        "Lesion_VE": "Lesion VE",
        "pancreatic_duct_DSC": "Pancreatic duct DSC",
        "pancreatic_duct_VE": "Pancreatic duct VE",
        "common_bile_duct_DSC": "CBD DSC",
        "common_bile_duct_VE": "CBD VE"
    }
)
# Make sure order is what we want
supp_table = supp_table[
    [
        "Scan ID",
        "Indication",
        "Lesion DSC",
        "Lesion VE",
        "Pancreatic duct DSC",
        "Pancreatic duct VE",
        "CBD DSC",
        "CBD VE"
    ]
]

# Export to LaTex

latex_table = supp_table.to_latex(
    index=False,
    na_rep="--",
    float_format="%.2f",
    escape=False
)

with open(
    os.path.join(
        RESULTS_DIR,
        "supplementary_case_table_fold0.tex"
    ),
    "w",
    encoding="utf-8"
) as f:
    f.write(latex_table)

print("Saved supplementary_case_table_fold0.tex")

# ========================================================
# Supplementary table with data for each case for LesionPlus Fold 0 model
# ========================================================
plus_df = all_cases_jessa_df[
    all_cases_jessa_df["Model"] == "LesionPlus_Fold0"
].copy()

supp_table = plus_df[
    [
        "Scan_ID",
        "Indication",
        "Lesion_DSC",
        "Lesion_VE",
        "pancreatic_duct_DSC",
        "pancreatic_duct_VE",
        "common_bile_duct_DSC",
        "common_bile_duct_VE"
    ]
].copy()

# Round to two decimals
metric_cols = [
    "Lesion_DSC",
    "Lesion_VE",
    "pancreatic_duct_DSC",
    "pancreatic_duct_VE",
    "common_bile_duct_DSC",
    "common_bile_duct_VE"
]

supp_table[metric_cols] = (
    supp_table[metric_cols]
    .round(2)
)

# Explain indication labels
INDICATION_MAP = {
    0: "PDAC",
    1: "pNET",
    2: "Pancreatitis",
    3: "SPEN",
    4: "Duodenal mal.",
    5: "IPMN"
}

supp_table["Indication"] = (
    supp_table["Indication"]
    .map(INDICATION_MAP)
)



supp_table = supp_table.rename(
    columns={
        "Scan_ID": "Scan ID",
        "Lesion_DSC": "Lesion DSC",
        "Lesion_VE": "Lesion VE",
        "pancreatic_duct_DSC": "Pancreatic duct DSC",
        "pancreatic_duct_VE": "Pancreatic duct VE",
        "common_bile_duct_DSC": "CBD DSC",
        "common_bile_duct_VE": "CBD VE"
    }
)
# Make sure order is what we want
supp_table = supp_table[
    [
        "Scan ID",
        "Indication",
        "Lesion DSC",
        "Lesion VE",
        "Pancreatic duct DSC",
        "Pancreatic duct VE",
        "CBD DSC",
        "CBD VE"
    ]
]

# Export to LaTex

latex_table = supp_table.to_latex(
    index=False,
    na_rep="--",
    float_format="%.2f",
    escape=False
)

with open(
    os.path.join(
        RESULTS_DIR,
        "supplementary_case_table_plus.tex"
    ),
    "w",
    encoding="utf-8"
) as f:
    f.write(latex_table)

print("Saved supplementary_case_table_plus.tex")
