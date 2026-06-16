"""
Evaluate performance of nnU-Net models on PanTS test set

This script:
1. Loads the summaries of test information for different models on PanTS test set of 151 cases
2. Makes a dataframe with performance information for all cases and models, 
with detailed info for pancreatic lesion and DSC info for all structures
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
import re
from pathlib import Path

# =============================================================================
# SETTINGS
# =============================================================================
OUTPUT_DIR = Path("results")
RESULTS_DIR = Path("Results_Jessa")
RESULTS_DIR.mkdir(exist_ok=True)

SUMMARY_FILES = {
    "Lesion_Fold0": "lesion_test_summary_fold0.json",
    "Lesion_Fold1": "lesion_test_summary_fold1.json",
    "Lesion_Fold2": "lesion_test_summary_fold2.json",
    "Lesion_Fold3": "lesion_test_summary_fold3.json",
    "Lesion_Fold4": "lesion_test_summary_fold4.json",
    "Lesion_Ensemble": "lesion_test_summary_ensemble.json",
    "LesionPlus_Fold0": "lesionplus_test_summary_fold0.json",
}

ALL_CLASSES = {
    "1": "adrenal_gland_left",
    "2": "adrenal_gland_right",
    "3": "aorta",
    "4": "bladder",
    "5": "celiac_artery",
    "6": "colon",
    "7": "common_bile_duct",
    "8": "duodenum",
    "9": "femur_left",
    "10": "femur_right",
    "11": "gall_bladder",
    "12": "kidney_left",
    "13": "kidney_right",
    "14": "liver",
    "15": "lung_left",
    "16": "lung_right",
    "17": "pancreas",
    "18": "pancreas_body",
    "19": "pancreas_head",
    "20": "pancreas_tail",
    "21": "pancreatic_duct",
    "22": "postcava",
    "23": "prostate",
    "24": "spleen",
    "25": "stomach",
    "26": "superior_mesenteric_artery",
    "27": "veins",
    "28": "pancreatic_lesion"
}

# Specify classes of interest for this study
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

OTHER_CLASSES = {
    k: v
    for k, v in ALL_CLASSES.items()
    if k not in CLASS_NAMES
}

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

        filename = reference_file.replace(
            ".nii.gz",
            ""
        )

        dataset = filename.split("_")[0]

        match = re.search(
            r'_(\d{8})',
            filename
        )

        scan_id = (
            int(match.group(1))
            if match else np.nan
        )

        # ---------------------------------------------------------------------
        # Lesion metrics
        # ---------------------------------------------------------------------

        lesion = case["metrics"].get("28", {})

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
            "Dataset": dataset,
            "Scan_ID": scan_id,
            "Filename": filename,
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

        for cls, structure in ALL_CLASSES.items():

            row[f"{structure}_DSC"] = (
                case["metrics"]
                .get(cls, {})
                .get("Dice", np.nan)
            )

        case_rows.append(row)

all_cases_df = pd.DataFrame(case_rows)

all_cases_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "all_cases.csv"
    ),
    index=False
)

print("Saved all_cases.csv")

# =============================================================================
# OVERALL STATISTICS DATAFRAME - mean over models - just for info; not reported
# =============================================================================

overall_rows = []

for model_name, summary in summaries.items():

    foreground_dsc = summary["foreground_mean"]["Dice"]

    lesion_stats = summary["mean"]["28"]

    lesion_dsc = lesion_stats["Dice"]
    lesion_iou = lesion_stats["IoU"]

    model_cases = all_cases_df[
        all_cases_df["Model"] == model_name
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


# =============================================================================
# 13 STRUCTURES TABLES
# =============================================================================

# -------------------------
# Main manuscript table
# -------------------------

MAIN_MODELS = [
    "Lesion_Fold0",
    "Lesion_Ensemble",
    "LesionPlus_Fold0"
]

table13_main = pd.DataFrame(
    index=[
        f"{structure.replace('_', ' ').title()} ({cls})"
        for cls, structure in CLASS_NAMES.items()
    ]
)

for model_name in MAIN_MODELS:

    summary = summaries[model_name]

    model_cases = all_cases_df[
        all_cases_df["Model"] == model_name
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

for model_name in MAIN_MODELS:

    dscs = [
        summaries[model_name]["mean"][cls]["Dice"]
        for cls in CLASS_NAMES
    ]

    mean13_row.append(
        f"{np.nanmean(dscs):.2f}"
    )

table13_main.loc["Mean DSC (13 structures)"] = mean13_row

fg_row = []

for model_name in MAIN_MODELS:
    fg_row.append(
        f"{summaries[model_name]['foreground_mean']['Dice']:.2f}"
    )

table13_main.loc["Foreground DSC"] = fg_row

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


# -------------------------
# Supplementary table
# -------------------------

SUPP_MODELS = [
    "Lesion_Fold0",
    "Lesion_Fold1",
    "Lesion_Fold2",
    "Lesion_Fold3",
    "Lesion_Fold4"
]

table13_supp = pd.DataFrame(
    index=[
        f"{structure.replace('_', ' ').title()} ({cls})"
        for cls, structure in CLASS_NAMES.items()
    ]
)

for model_name in SUPP_MODELS:

    summary = summaries[model_name]

    model_cases = all_cases_df[
        all_cases_df["Model"] == model_name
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

    table13_supp[model_name] = column

table13_supp.columns = [
    "Fold 0",
    "Fold 1",
    "Fold 2",
    "Fold 3",
    "Fold 4"
]

# add summary rows

mean13_row = []

for model_name in SUPP_MODELS:

    dscs = [
        summaries[model_name]["mean"][cls]["Dice"]
        for cls in CLASS_NAMES
    ]

    mean13_row.append(
        f"{np.nanmean(dscs):.2f}"
    )

table13_supp.loc["Mean DSC (13 structures)"] = mean13_row

fg_row = []

for model_name in SUPP_MODELS:
    fg_row.append(
        f"{summaries[model_name]['foreground_mean']['Dice']:.2f}"
    )

table13_supp.loc["Foreground DSC"] = fg_row

# export latex

with open(
    os.path.join(
        RESULTS_DIR,
        "dsc_13_supplement.tex"
    ),
    "w"
) as f:

    f.write(
        table13_supp.to_latex(
            escape=False,
            column_format="lccccc"
        )
    )

print("Saved dsc_13_supplement.tex")

# =============================================================================
# OTHER STRUCTURES TABLE (15 structures not in primary analysis)
# =============================================================================

DISPLAY_NAMES_OTHER = {
    "1": "Adrenal gland left",
    "2": "Adrenal gland right",
    "4": "Bladder",
    "6": "Colon",
    "9": "Femur left",
    "10": "Femur right",
    "11": "Gall bladder",
    "12": "Kidney left",
    "13": "Kidney right",
    "14": "Liver",
    "15": "Lung left",
    "16": "Lung right",
    "17": "Pancreas",
    "23": "Prostate",
    "25": "Stomach"
}

MAIN_MODELS = [
    "Lesion_Fold0",
    "Lesion_Ensemble",
    "LesionPlus_Fold0"
]

other_table = pd.DataFrame(
    index=[
        f"{DISPLAY_NAMES_OTHER[cls]} ({cls})"
        for cls in OTHER_CLASSES
    ]
)

for model_name in MAIN_MODELS:

    summary = summaries[model_name]

    model_cases = all_cases_df[
        all_cases_df["Model"] == model_name
    ]

    column = []

    for cls, structure_name in OTHER_CLASSES.items():

        mean_dsc = summary["mean"][cls]["Dice"]

        sd_dsc = model_cases[
            f"{structure_name}_DSC"
        ].std()

        column.append(
            format_mean_sd(mean_dsc, sd_dsc)
        )

    other_table[model_name] = column

# nicer column names

other_table.columns = [
    "Lesion Fold 0",
    "Lesion Ensemble",
    "LesionPlus Fold 0"
]

# export latex

with open(
    os.path.join(
        RESULTS_DIR,
        "dsc_other_structures.tex"
    ),
    "w"
) as f:

    f.write(
        other_table.to_latex(
            escape=False,
            column_format="lccc"
        )
    )

print("Saved dsc_other_structures.tex")

# =============================================================================
# BOXPLOT of DSC for pancreatic lesion 
# =============================================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=all_cases_df,
    x="Model",
    y="Lesion_DSC",
    color="lightblue"
)

sns.stripplot(
    data=all_cases_df,
    x="Model",
    y="Lesion_DSC",
    color="black",
    alpha=0.5,
    jitter=0.2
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

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "lesion_dsc_boxplot.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved lesion_dsc_boxplot.png")

# =============================================================================
# DSC VS LESION VOLUME - ALL MODELS
# =============================================================================

plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=all_cases_df,
    x="Lesion_Volume_Voxels",
    y="Lesion_DSC",
    hue="Model",
    alpha=0.7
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
        "lesion_volume_vs_dsc_all_models.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved lesion_volume_vs_dsc_all_models.png")


# =============================================================================
# DSC VS LESION VOLUME - MAIN MODELS ONLY
# =============================================================================

main_models = [
    "Lesion_Fold0",
    "Lesion_Ensemble",
    "LesionPlus_Fold0"
]

main_df = all_cases_df[
    all_cases_df["Model"].isin(main_models)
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
    hue="Model",
    alpha=0.7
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
        "lesion_volume_vs_dsc_main_models.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved lesion_volume_vs_dsc_main_models.png")


# ==============================================
# Pancreatic lesion performance
# ==============================================
# How many cases have DSC=0 for each model?
zero_counts = (
    all_cases_df
    .groupby("Model")["pancreatic_lesion_DSC"]
    .apply(lambda x: (x == 0).sum())
    .reset_index(name="N_DSC_0")
)

print(zero_counts)
# Result:
#               Model  N_DSC_0
# 0  LesionPlus_Fold0       32
# 1   Lesion_Ensemble       31
# 2      Lesion_Fold0       30
# 3      Lesion_Fold1       29
# 4      Lesion_Fold2       33
# 5      Lesion_Fold3       31
# 6      Lesion_Fold4       30

# Which scans are those?
for model in all_cases_df["Model"].unique():

    ids = (
        all_cases_df[
            (all_cases_df["Model"] == model)
            &
            (all_cases_df["pancreatic_lesion_DSC"] == 0)
        ]["Scan_ID"]
        .tolist()
    )

    print(f"\n{model}")
    print(ids)

# Are these the same scans?
# Create a set of failed cases per model

zero_sets = {}

for model in all_cases_df["Model"].unique():

    zero_sets[model] = set(
        all_cases_df[
            (all_cases_df["Model"] == model)
            &
            (all_cases_df["pancreatic_lesion_DSC"] == 0)
        ]["Scan_ID"]
    )

# Find the intersection
common_failures = set.intersection(*zero_sets.values())

print("Cases with DSC=0 for ALL models:")
print(sorted(common_failures))
# Result: [9027, 9084, 9135, 9157, 9169, 9180, 9181, 9192, 9290, 9299, 9321, 9325, 9370, 9506, 9523, 9584, 9605, 9622, 9659, 9760, 9765, 9768, 9818, 9824, 9868, 9882, 9885]
print("Number of common failures:")
print(len(common_failures))  # Result: 27

# Make dataframe to investigate these cases
common_failures_df = all_cases_df[
    all_cases_df["Scan_ID"].isin(common_failures)
]

common_failures_df[
    [
        "Model",
        "Scan_ID",
        "Lesion_DSC",
        "Lesion_TP",
        "Lesion_FP",
        "Lesion_FN",
        "Lesion_n_pred",
        "Lesion_n_ref"
    ]
].sort_values(["Scan_ID", "Model"])

common_failures_df["Failure_Type"] = np.where(
    common_failures_df["Lesion_n_pred"] == 0,
    "No lesion predicted",
    "Lesion predicted in wrong location"
)

# Read in tumor_df to check tumor sizes
tumor_df = pd.read_csv(
    OUTPUT_DIR / "tumor_df_with_masks.csv"
)
tumor_df["Scan_ID"] = (
    tumor_df["PanTS ID"]
    .str.extract(r'(\d+)$')[0]
    .astype(int)
)

test_df = tumor_df[
    tumor_df["Scan_ID"] >= 9000
].copy()

test_df["CommonFailure"] = (
    test_df["Scan_ID"].isin(common_failures)
)

test_df.groupby(
    "CommonFailure"
)["lesion_volume_mm3_mask"].describe()
# Tumors smaller in the failed group

test_df.groupby(
    "CommonFailure"
)["ct phase"].describe()
# No difference in contrast phase (24 out of 27 failed cases are venous contrast phase)

test_df.groupby(
    "CommonFailure"
)["lesion_voxels_mask"].describe()


# =============================================================================
# VOLUME ERROR VIOLIN PLOTS
# =============================================================================

main_models = [
    "Lesion_Fold0",
    "Lesion_Ensemble",
    "LesionPlus_Fold0"
]

plot_df = all_cases_df[
    all_cases_df["Model"].isin(main_models)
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
    color="black",
    alpha=0.5,
    size=3,
    jitter=0.2,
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

axes[0].set_ylim(-1, 10)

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
    color="black",
    alpha=0.5,
    size=3,
    jitter=0.2,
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

axes[1].set_ylim(0, 10)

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

print("Saved volume_error_violinplots.png")

#-------------------------------------------------------
# Inspect volume error outliers individually
outliers = all_cases_df[
    all_cases_df["Lesion_AbsVE"] > 10
].copy()

outliers[
    [
        "Model",
        "Scan_ID",
        "Lesion_DSC",
        "Lesion_VE",
        "Lesion_AbsVE",
        "Lesion_n_pred",
        "Lesion_n_ref"
    ]
].sort_values(
    "Lesion_AbsVE",
    ascending=False
)
# Need to look in 3D Slicer at results for scan 9010, 9768, 9818 that have very oversegmented lesions

# =============================================================================
# BLAND-ALTMAN PLOT
# =============================================================================

main_models = [
    "Lesion_Fold0",
    "Lesion_Ensemble",
    "LesionPlus_Fold0"
]

display_names = {
    "Lesion_Fold0": "Lesion Fold 0",
    "Lesion_Ensemble": "Lesion Ensemble",
    "LesionPlus_Fold0": "LesionPlus Fold 0"
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 6),
    sharey=True
)

for ax, model in zip(axes, main_models):

    df = all_cases_df[
        all_cases_df["Model"] == model
    ]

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

    ax.scatter(
        mean_volume,
        volume_difference,
        alpha=0.6,
        s=25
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
        0.03,
        (
            f"Bias = {bias:.0f}\n"
            f"LoA = [{loa_lower:.0f}, {loa_upper:.0f}]"
        ),
        transform=ax.transAxes,
        verticalalignment="bottom",
        fontsize=13,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8
        )
    )

axes[0].set_ylabel(
    "Predicted - reference volume (voxels)",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "bland_altman_volume.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved bland_altman_volume.png")

# Look at large positive or negative values in Bland-Altman, for Lesion_Ensemble
#----------------------------------------------------------
# Look at the cases with largest positive Bland-Altman differences
ensemble_df = all_cases_df[
    all_cases_df["Model"] == "Lesion_Ensemble"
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

# Largets negative 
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
