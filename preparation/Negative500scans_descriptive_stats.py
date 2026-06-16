'''Revise and summarize metadata for 500 tumor-negative scans added in Dataset300_Lesion'''

import pandas as pd
import nibabel as nib
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import ast

# Change this path to your local PanTS installation
PANTS_ROOT = Path("/path/to/PanTS/data")

# Save all generated files to a local results folder
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataframe

negative_df = pd.read_csv(
    OUTPUT_DIR / "negative500scans_df.csv"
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

for pants_id in negative_df["PanTS ID"]:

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
negative_df = negative_df.merge(
    results_pancreas_df,
    on="PanTS ID",
    how="left"
)




# --------------------------------------------
# Descriptive statistics
# --------------------------------------------

# Sex

sex_counts = negative_df["sex"].fillna("Missing").value_counts()

sex_perc = (
    negative_df["sex"]
    .fillna("Missing")
    .value_counts(normalize=True)
    * 100
)

sex_table = pd.DataFrame({
    "Count (%)": [
        f"{sex_counts[idx]} ({sex_perc[idx]:.1f})"
        for idx in sex_counts.index
    ]
}, index=sex_counts.index)

sex_table

# CT phase

phase_counts = negative_df["ct phase"].fillna("Missing").value_counts()

phase_perc = (
    negative_df["ct phase"]
    .fillna("Missing")
    .value_counts(normalize=True)
    * 100
)

phase_table = pd.DataFrame({
    "Count (%)": [
        f"{phase_counts[idx]} ({phase_perc[idx]:.1f})"
        for idx in phase_counts.index
    ]
}, index=phase_counts.index)

phase_table

# Age
def mean_sd(series, decimals=1):

    return (
        f"{series.mean():.{decimals}f} "
        f"({series.std():.{decimals}f})"
    )

print(
    "Age:",
    mean_sd(negative_df["age"])
)

# Median and IQR

def median_iqr(series):

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    return (
        f"{series.median():.2f} "
        f"({q1:.2f}, {q3:.2f})"
    )

print(
    "In-plane spacing:",
    median_iqr(negative_df["inplane_spacing_mm"])
)

print(
    "Slice thickness:",
    median_iqr(negative_df["slice_thickness_mm"])
)

print(
    "Pancreas volume:",
    median_iqr(negative_df["pancreas_volume_mm3_mask"])
)

# ---------------------------------------------------
# Calculate total voxels
# --------------------------------------------------


# Convert shape string to tuple
negative_df["shape_tuple"] = (
    negative_df["shape"]
    .apply(ast.literal_eval)
)

# Extract dimensions
negative_df["dim_x"] = (
    negative_df["shape_tuple"]
    .apply(lambda x: x[0])
)

negative_df["dim_y"] = (
    negative_df["shape_tuple"]
    .apply(lambda x: x[1])
)

negative_df["dim_z"] = (
    negative_df["shape_tuple"]
    .apply(lambda x: x[2])
)

# Compute total voxel count
negative_df["total_voxels"] = (
    negative_df["dim_x"]
    * negative_df["dim_y"]
    * negative_df["dim_z"]
)


# ----------------------------------------------------
# Histograms
# --------------------------------------------------

max_pancreas_volume = (
    negative_df["pancreas_volume_mm3_mask"].max()
)

max_voxels = (
    negative_df["total_voxels"].max()
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4)
)

axes[0].hist(
    negative_df["pancreas_volume_mm3_mask"],
    bins=30
)

axes[0].set_xlabel(
    "Pancreas volume (mm³)",
    fontsize=14
)
axes[0].set_ylabel("Count")

axes[1].hist(
    negative_df["total_voxels"],
    bins=np.linspace(
        0,
        max_voxels,
        30
    )
)

axes[1].set_xlabel(
    "Total voxels",
    fontsize=14
)
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.show()

#--------------------------------------
# Overwrite saved csv file so added data are included (pancreas volume, total voxels)

negative_df.to_csv(
    OUTPUT_DIR / "negative500scans_df.csv",
    index=False
)

