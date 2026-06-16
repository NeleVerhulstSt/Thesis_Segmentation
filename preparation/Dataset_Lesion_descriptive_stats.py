'''Revise and summarize metadata for Dataset200_Lesion'''

import pandas as pd
import nibabel as nib
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


# Change this path to your local PanTS installation
PANTS_ROOT = Path("/path/to/PanTS/data")

# Save all generated files to a local results folder
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Load dataframe
# ------------------------------------------------------------

tumor_df = pd.read_csv(
    OUTPUT_DIR / "tumor_df_with_masks.csv"
)

# ------------------------------------------------------------
# Calculate pancreas volume directly from pancreas masks
# ------------------------------------------------------------

# original PanTS label roots

label_roots = [
    PANTS_ROOT / "LabelTr",
    PANTS_ROOT / "LabelTe"
]

results_pancreas = []

for pants_id in tumor_df["PanTS ID"]:

    pancreas_mask_found = False

    # search both LabelTr and LabelTe
    for root in label_roots:

        pancreas_mask_file = (
            root /
            pants_id /
            "segmentations" /
            "pancreas.nii.gz"
        )

        if pancreas_mask_file.exists():

            pancreas_mask_found = True
            # load mask
            img = nib.load(pancreas_mask_file)
            mask = img.get_fdata()
            # count pancreas voxels
            pancreas_voxels = np.sum(mask > 0)
            # voxel volume (mm³)
            voxel_volume_mm3 = np.prod(img.header.get_zooms())
            # total pancreas volume
            pancreas_volume_mm3 = (
                pancreas_voxels * voxel_volume_mm3
            )
            results_pancreas.append({
                "PanTS ID": pants_id,
                "pancreas_voxels_mask": int(pancreas_voxels),
                "pancreas_volume_mm3_mask": pancreas_volume_mm3
            })
            break

    # no pancreas mask found
    if not pancreas_mask_found:

        results_pancreas.append({
            "PanTS ID": pants_id,
            "pancreas_voxels_mask": np.nan,
            "pancreas_volume_mm3_mask": np.nan
        })


# Create dataframe
results_pancreas_df = pd.DataFrame(results_pancreas)

# Merge into tumor_df
tumor_df = tumor_df.merge(
    results_pancreas_df,
    on="PanTS ID",
    how="left"
)


# -------------------------------------------------------------
# # Dataset200_Lesion metadata frame with train and test split
# -------------------------------------------------------------

# Remove columns that were extracted from structured reports in metadata so some rows were shifted

print(tumor_df.columns.tolist())

columns_to_remove = [
    "report_clean",
    "pancreas_volume_cc",
    "pancreas_hu",
    "tumor_volume_cc",
    "tumor_hu",
    "pan_lesion_no",
    "pancreas_enlarged",
    "tumor_volume_mm3"
]

tumor_df = tumor_df.drop(columns=columns_to_remove)


# keep only scans with lesion volume >= 30 mm³
lesion_df = tumor_df[
    tumor_df["lesion_volume_mm3_mask"] >= 30
].copy()

# extract numeric part of PanTS ID
lesion_df["pants_number"] = (
    lesion_df["PanTS ID"]
    .str.replace("PanTS_", "", regex=False)
    .astype(int)
)

# assign split
lesion_df["split"] = np.where(
    lesion_df["pants_number"] <= 9000,
    "train",
    "test"
)

# remove column that is no longer needed
lesion_df = lesion_df.drop(columns="pants_number")

# check the counts for train and test
lesion_df["split"].value_counts()

# --------------------------------------------
# Descriptive statistics
# --------------------------------------------
# For patient's sex

sex_counts = pd.crosstab(
    lesion_df["sex"].fillna("Missing"),
    lesion_df["split"]
)

sex_perc = pd.crosstab(
    lesion_df["sex"].fillna("Missing"),
    lesion_df["split"],
    normalize="columns"
) * 100

for col in sex_counts.columns:
    sex_counts[col] = (
        sex_counts[col].astype(str)
        + " ("
        + sex_perc[col].round(1).astype(str)
        + ")"
    )

sex_counts

# For CT-phase
phase_counts = pd.crosstab(
    lesion_df["ct phase"].fillna("Missing"),
    lesion_df["split"]
)

phase_perc = pd.crosstab(
    lesion_df["ct phase"].fillna("Missing"),
    lesion_df["split"],
    normalize="columns"
) * 100

for col in phase_counts.columns:
    phase_counts[col] = (
        phase_counts[col].astype(str)
        + " ("
        + phase_perc[col].round(1).astype(str)
        + ")"
    )

phase_counts

# Compute median and IQR for description table
def median_iqr(series):

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    return (
        f"{series.median():.2f} "
        f"({q1:.2f}, {q3:.2f})"
    )

# In-plane spacing
lesion_df.groupby("split")["inplane_spacing_mm"].apply(median_iqr)

# Slice thickness
lesion_df.groupby("split")["slice_thickness_mm"].apply(median_iqr)

# Pancreas volume
lesion_df.groupby("split")["pancreas_volume_mm3_mask"].apply(median_iqr)

# Tumor volume
lesion_df.groupby("split")["lesion_volume_mm3_mask"].apply(median_iqr)


# Mean and SD for age
def mean_sd(series, decimals=1):

    return (
        f"{series.mean():.{decimals}f} "
        f"({series.std():.{decimals}f})"
    )

lesion_df.groupby("split")["age"].apply(mean_sd)


# ------------------------------------------------------
# Make histograms of tumor size and number of voxels
# ------------------------------------------------------


# Split data
train_df = lesion_df[lesion_df["split"] == "train"]
test_df = lesion_df[lesion_df["split"] == "test"]

# Common x-axis limits
max_volume = lesion_df["lesion_volume_mm3_mask"].max()
max_voxels = lesion_df["total_voxels"].max()

# Log-spaced bins for lesion volume
volume_min = lesion_df["lesion_volume_mm3_mask"].min()
volume_bins = np.logspace(
    np.log10(volume_min),
    np.log10(max_volume),
    30
)

# Linear bins for total voxels
voxel_bins = np.linspace(
    0,
    max_voxels,
    30
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8)
)

# -------------------------
# Train set
# -------------------------

axes[0, 0].hist(
    train_df["lesion_volume_mm3_mask"],
    bins=volume_bins
)
axes[0, 0].set_xscale("log")
axes[0, 0].set_title("Train set")
axes[0, 0].set_ylabel("Count")
axes[0, 0].set_xlabel("Lesion volume (mm³)", fontsize=14)

axes[0, 1].hist(
    train_df["total_voxels"],
    bins=voxel_bins
)
axes[0, 1].set_title("Train set")
axes[0, 1].set_ylabel("Count")
axes[0, 1].set_xlabel("Total voxels", fontsize=14)

# -------------------------
# Test set
# -------------------------

axes[1, 0].hist(
    test_df["lesion_volume_mm3_mask"],
    bins=volume_bins
)
axes[1, 0].set_xscale("log")
axes[1, 0].set_title("Test set")
axes[1, 0].set_ylabel("Count")
axes[1, 0].set_xlabel("Lesion volume (mm³)", fontsize=14)

axes[1, 1].hist(
    test_df["total_voxels"],
    bins=voxel_bins
)
axes[1, 1].set_title("Test set")
axes[1, 1].set_ylabel("Count")
axes[1, 1].set_xlabel("Total voxels", fontsize=14)

plt.tight_layout()
plt.show()

# save adjusted dataframe

lesion_df.to_csv(
    OUTPUT_DIR / "lesion_df_for_descr.csv",
    index=False
)