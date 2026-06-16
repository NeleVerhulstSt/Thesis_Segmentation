'''
Starting from the metadata file provided as part of PanTS, this script
1. Adds more metadata, extracted from ground-truth masks (e.g. lesion volume)
2. Summarizes metadata
3. Generates tumor_df with metadata of tumor-positive scans
'''


from decimal import HAVE_THREADS
import pandas as pd
import re
import ast
import nibabel as nib
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import ast

metadata = pd.read_excel("metadata.xlsx")  # This is the metadatafile of PanTS that is publicly available
print(metadata.columns.tolist())

# Change this path to your local PanTS installation
PANTS_ROOT = Path("/path/to/PanTS/data")

# Save all generated files to a local results folder
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Calculate lesion volume directly from original PanTS masks
# ------------------------------------------------------------


# original PanTS label folders
mask_dirs = [
    PANTS_ROOT / "LabelTr",
    PANTS_ROOT / "LabelTe"
]

results_lesions = []

# loop through training and test folders
for mask_root in mask_dirs:

    # each case is a folder like:
    # PanTS_00002304
    for case_dir in mask_root.glob("PanTS_*"):

        mask_file = case_dir / "combined_labels.nii.gz"

        # skip if mask missing
        if not mask_file.exists():
            continue

        # load NIfTI image
        img = nib.load(mask_file)

        # voxel array
        mask = img.get_fdata()

        # count pancreatic lesion voxels (class 28)
        lesion_voxels = np.sum(mask == 28)

        # voxel volume in mm³
        voxel_volume_mm3 = np.prod(img.header.get_zooms())

        # total lesion volume
        lesion_volume_mm3 = lesion_voxels * voxel_volume_mm3

        # extract PanTS ID directly from folder name
        pants_id = case_dir.name

        results_lesions.append({
            "PanTS ID": pants_id,
            "lesion_voxels_mask": int(lesion_voxels),
            "lesion_volume_mm3_mask": lesion_volume_mm3,
            "has_lesion_mask": lesion_voxels > 0
        })

# dataframe with mask-derived lesion information
results_lesions_df = pd.DataFrame(results_lesions)


# Merge with metadata
metadata_with_masks = metadata.merge(
    results_lesions_df,
    on="PanTS ID",
    how="left"
)

# Check if there are cases with tumor==0 and a mask for a lesion

metadata_with_masks[
    (metadata_with_masks["tumor?"] == 0) &
    (metadata_with_masks["has_lesion_mask"] == True)
][[
    "PanTS ID",
    "tumor?",
    "lesion_voxels_mask",
    "lesion_volume_mm3_mask"
]]
# Result: none

# Check if there are cases with tumor==1 and no lesion mask
metadata_with_masks[
    (metadata_with_masks["tumor?"] == 1) &
    (metadata_with_masks["has_lesion_mask"] == False)
][[
    "PanTS ID",
    "tumor?",
    "lesion_voxels_mask"
]]
# Result: 44 scans


# -------------------------------------------------------
# Extract data from structured reports about tumor and pancreas
# -------------------------------------------------------
# Note: this analysis shows that there is a problem with the structured reports:
# for the first scans it seems correct, but from somewhere around row 2300 the reports are shifted one row up
# So do not use these and instead, calculate volumes directly from masks 


# Clean up _x000D_ tokens in reports that are Excel line-break artifacts
metadata_with_masks = metadata_with_masks.copy()

metadata_with_masks["report_clean"] = (
    metadata_with_masks["structured report"]
    .str.replace("_x000D_", "", regex=False)
)
# Look at some examples
metadata_with_masks["report_clean"].iloc[0]
metadata_with_masks["report_clean"].iloc[765]

# Check how many reports are missing
metadata_with_masks["report_clean"].isna().sum()  # result: just 1 missing

missing_reports_ids = metadata_with_masks.loc[
    metadata_with_masks["report_clean"].isna(),
    "PanTS ID"
].tolist()

missing_reports_ids  # Result: ['PanTS_00009901']

# Functions to extract properties from structured reports

# Function to extract pancreas volume with regex
def extract_pancreas_volume(text):

    if pd.isna(text):
        return None

    match = re.search(
        r"Pancreas:\s.*?volume:\s*([\d\.]+)\s*cc",
        text,
        re.DOTALL
    )

    if match:
        return float(match.group(1))

    return None

# Function to extract tumor volume with regrex
# Some scans have more than 1 pancreas lesion (so then use total volume)

def extract_tumor_volume(text):

    if pd.isna(text):
        return None

    # Prefer total tumor burden
    total_match = re.search(
        r"Total volume of all pancreas masses:\s*([\d\.]+)\s*cc",
        text
    )

    if total_match:
        return float(total_match.group(1))

    # Otherwise first lesion
    lesion_match = re.search(
        r"Pancreas lesion 1:.*?Volume:\s*([\d\.]+)\s*cc",
        text,
        re.DOTALL
    )

    if lesion_match:
        return float(lesion_match.group(1))

    return None

# Function to extract Pancreas HU with regrex
def extract_pancreas_hu(text):
    
    if pd.isna(text):
        return None
    
    match = re.search(
        r"Pancreas:.*?Mean HU value:\s*([\d\.]+)",
        text,
        re.DOTALL
    )
    
    if match:
        return float(match.group(1))
    
    return None


# Function to extract Tumor HU with regex 
# (just using HU of lesion 1, can use data of paper if we want to consider all of them)
def extract_tumor_hu(text):

    if pd.isna(text):
        return None

    match = re.search(
        r"Pancreas lesion 1:.*?HU value is\s*([\d\.]+)",
        text,
        re.DOTALL
    )

    if match:
        return float(match.group(1))

    return None

# Function to count the number of pancreas lesions in the report
def extract_pan_lesion_no(text):

    if pd.isna(text):
        return 0

    matches = re.findall(
        r"Pancreas lesion \d+:",
        text
    )

    return len(matches)

# Function to check if the report mentions the pancreas is enlarged
def extract_pancreas_enlarged(text):

    if pd.isna(text):
        return None

    return int(
        "Pancreas is enlarged" in text
    )

# Apply extractions
metadata_with_masks["pancreas_volume_cc"] = (
    metadata_with_masks["report_clean"]
    .apply(extract_pancreas_volume)
)

metadata_with_masks["pancreas_hu"] = (
    metadata_with_masks["report_clean"]
    .apply(extract_pancreas_hu)
)

metadata_with_masks["tumor_volume_cc"] = (
    metadata_with_masks["report_clean"]
    .apply(extract_tumor_volume)
)

metadata_with_masks["tumor_hu"] = (
    metadata_with_masks["report_clean"]
    .apply(extract_tumor_hu)
)

metadata_with_masks["pan_lesion_no"] = (
    metadata_with_masks["report_clean"]
    .apply(extract_pan_lesion_no)
)

metadata_with_masks["pancreas_enlarged"] = (
    metadata_with_masks["report_clean"]
    .apply(extract_pancreas_enlarged)
)


# Inspect distribution of number of pancreas lesions
metadata_with_masks["pan_lesion_no"].value_counts().sort_index()
# Result: (scans with at least one tumor: 1013) -> 64 less than 1077
# pan_lesion_no
0    8888
1     867
2     117
3      21
4       5
5       2
6       1


# ------------------------------------------------------------
# Check percentages of scans with enlarged pancreas
# ------------------------------------------------------------

# overall percentage
overall_enlarged_pct = (
    metadata_with_masks["pancreas_enlarged"]
    .mean() * 100
)

# tumor? == 0
enlarged_pct_tumor0 = (
    metadata_with_masks.loc[
        metadata_with_masks["tumor?"] == 0,
        "pancreas_enlarged"
    ]
    .mean() * 100
)

# tumor? == 1
enlarged_pct_tumor1 = (
    metadata_with_masks.loc[
        metadata_with_masks["tumor?"] == 1,
        "pancreas_enlarged"
    ]
    .mean() * 100
)

print(f"Overall enlarged pancreas: {overall_enlarged_pct:.1f}%") # Result: 30.5%
print(f"Tumor? = 0: {enlarged_pct_tumor0:.1f}%")  # Result: 30.2%
print(f"Tumor? = 1: {enlarged_pct_tumor1:.1f}%")  # Result: 33.0%

# End of things extracted from problematic structured reports
#=======================================================================================

# -------------------------------------------------------------------
# Put spacing variables in separate columns, based on spacing column
#--------------------------------------------------------------------

# Convert spacing strings into tuples
metadata_with_masks["spacing_tuple"] = (
    metadata_with_masks["spacing"]
    .apply(ast.literal_eval)
)
# Extract spacing variables
metadata_with_masks["inplane_spacing_mm"] = (
    metadata_with_masks["spacing_tuple"]
    .apply(lambda x: x[0])
)
metadata_with_masks["slice_thickness_mm"] = (
    metadata_with_masks["spacing_tuple"]
    .apply(lambda x: x[2])
)


#=======================================
# Make separate dataframe with tumor?==1 for description of subset
#========================================

tumor_df = metadata_with_masks[
    metadata_with_masks["tumor?"] == 1
].copy()

# Compute median and IQR for description table
def median_iqr(series):

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    return (
        f"{series.median():.2f} "
        f"({q1:.2f}, {q3:.2f})"
    )

median_iqr(tumor_df["inplane_spacing_mm"])
# Result: '0.79 (0.74, 0.90)'
median_iqr(tumor_df["slice_thickness_mm"])
# Result: '2.50 (1.00, 2.50)'

#---------------------------------------------------------------------------------


# Use lesion volume (based on masks) for stats

median_iqr(tumor_df["lesion_volume_mm3_mask"])
# Result: '4441.42 (1361.68, 11175.09)'

# ---------------------------------------------------
# Very small and small lesion masks (< 30 mm³)
# ---------------------------------------------------

small_lesions = tumor_df[
    tumor_df["lesion_volume_mm3_mask"] < 30
]

print("Number of scans with lesion_volume_mm3_mask < 30 mm³:")
print(len(small_lesions))
# 50

print("\nPanTS IDs:")
print(small_lesions["PanTS ID"].tolist())
# ['PanTS_00000044', 'PanTS_00000118', 'PanTS_00000291', 'PanTS_00000676', 'PanTS_00000678', 'PanTS_00000837', 'PanTS_00000876', 'PanTS_00002259', 'PanTS_00002320', 'PanTS_00002350', 'PanTS_00002537', 'PanTS_00002581', 'PanTS_00002622', 'PanTS_00002806', 'PanTS_00002996', 'PanTS_00003059', 'PanTS_00003092', 'PanTS_00003142', 'PanTS_00003168', 'PanTS_00003361', 'PanTS_00003467', 'PanTS_00003770', 'PanTS_00003961', 'PanTS_00004288', 'PanTS_00004495', 'PanTS_00004583', 'PanTS_00004812', 'PanTS_00004831', 'PanTS_00005043', 'PanTS_00005348', 'PanTS_00005638', 'PanTS_00005667', 'PanTS_00005693', 'PanTS_00005836', 'PanTS_00005948', 'PanTS_00006001', 'PanTS_00006005', 'PanTS_00006383', 'PanTS_00006389', 'PanTS_00006622', 'PanTS_00007037', 'PanTS_00007177', 'PanTS_00007191', 'PanTS_00007219', 'PanTS_00007241', 'PanTS_00007898', 'PanTS_00007933', 'PanTS_00007947', 'PanTS_00008070', 'PanTS_00008676']

small_lesions = tumor_df[
    tumor_df["lesion_volume_mm3_mask"] < 100
]

print("Number of scans with lesion_volume_mm3_mask < 100 mm³:")
print(len(small_lesions))
# Result: 61

# ---------------------------------------------------
# Very large lesion masks (> 100 cm³ = 100000 mm³)
# ---------------------------------------------------

large_lesions = tumor_df[
    tumor_df["lesion_volume_mm3_mask"] > 100000
]

print("Number of scans with lesion_volume_mm3_mask > 100 cm³:")
print(len(large_lesions))
# 10

print("\nPanTS IDs:")
print(large_lesions["PanTS ID"].tolist())

# ['PanTS_00000246', 'PanTS_00001183', 'PanTS_00002720', 'PanTS_00005420', 'PanTS_00006982', 'PanTS_00007757', 'PanTS_00008301', 'PanTS_00008892', 'PanTS_00009367', 'PanTS_00009726']

# ---------------------------------------------------
# Histograms of lesion_volume_mm3_mask
# ---------------------------------------------------

# all tumor-positive scans

plt.figure(figsize=(8, 5))

plt.hist(
    tumor_df["lesion_volume_mm3_mask"].dropna(),
    bins=50
)
plt.xlabel("Lesion volume (mm³)")
plt.ylabel("Number of scans")
plt.title("Distribution of lesion mask volumes")


# All tumor-positive scans, log scale

plt.figure(figsize=(8, 5))
plt.hist(
    tumor_df["lesion_volume_mm3_mask"].dropna(),
    bins=50
)
plt.xscale("log")
plt.xlabel("Lesion volume (mm³, log scale)")
plt.ylabel("Number of scans")
plt.title("Distribution of lesion mask volumes (log scale)")

# Tumor-positive scans with lesion < 300 mm3

plt.figure(figsize=(8, 5))

plt.hist(
    tumor_df.loc[
        tumor_df["lesion_volume_mm3_mask"] < 300,
        "lesion_volume_mm3_mask"
    ].dropna(),
    bins=30
)

plt.xlabel("Lesion volume (mm³)")
plt.ylabel("Number of scans")
plt.title("Lesion volumes < 300 mm³")


# Tumor-positive scans with lesion 300 to 30000 mm3

plt.figure(figsize=(8, 5))

plt.hist(
    tumor_df.loc[
        (
            tumor_df["lesion_volume_mm3_mask"] >= 300
        ) &
        (
            tumor_df["lesion_volume_mm3_mask"] <= 30000
        ),
        "lesion_volume_mm3_mask"
    ].dropna(),
    bins=40
)

plt.xlabel("Lesion volume (mm³)")
plt.ylabel("Number of scans")
plt.title("Lesion volumes between 300 and 30,000 mm³")


# Tumor-positive scans with lesion > 30000 mm3

plt.figure(figsize=(8, 5))

plt.hist(
    tumor_df.loc[
        tumor_df["lesion_volume_mm3_mask"] > 30000,
        "lesion_volume_mm3_mask"
    ].dropna(),
    bins=30
)

plt.xlabel("Lesion volume (mm³)")
plt.ylabel("Number of scans")
plt.title("Lesion volumes > 30,000 mm³")

# ---------------------------------------------------
# Scatterplot:
# mask-derived volume vs report-derived tumor volume
# ---------------------------------------------------

plt.figure(figsize=(7, 7))

plt.scatter(
    tumor_df["tumor_volume_mm3"],
    tumor_df["lesion_volume_mm3_mask"],
    alpha=0.6
)

plt.xlabel("Tumor volume from structured report (mm³)")
plt.ylabel("Tumor volume from segmentation mask (mm³)")
plt.title("Mask-derived vs report-derived tumor volume")

# ---------------------------------------------------
# Log-log scatterplot 
# ---------------------------------------------------

plt.figure(figsize=(7, 7))

plt.scatter(
    tumor_df["tumor_volume_mm3"],
    tumor_df["lesion_volume_mm3_mask"],
    alpha=0.6
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Tumor volume from structured report (mm³)")
plt.ylabel("Tumor volume from segmentation mask (mm³)")
plt.title("Mask-derived vs report-derived tumor volume (log-log)")


#-----------------------------------------------------------
# Analysis of scan size
#------------------------------------------------------------

# Convert shape string to tuple
tumor_df["shape_tuple"] = tumor_df["shape"].apply(ast.literal_eval)

# Extract dimensions
tumor_df["dim_x"] = tumor_df["shape_tuple"].apply(lambda x: x[0])
tumor_df["dim_y"] = tumor_df["shape_tuple"].apply(lambda x: x[1])
tumor_df["dim_z"] = tumor_df["shape_tuple"].apply(lambda x: x[2])

# Compute total voxel count
tumor_df["total_voxels"] = (
    tumor_df["dim_x"] *
    tumor_df["dim_y"] *
    tumor_df["dim_z"]
)

# Compute physical scan dimensions
tumor_df["physical_x_mm"] = (
    tumor_df["dim_x"] *
    tumor_df["inplane_spacing_mm"]
)

tumor_df["physical_y_mm"] = (
    tumor_df["dim_y"] *
    tumor_df["inplane_spacing_mm"]
)

tumor_df["physical_z_mm"] = (
    tumor_df["dim_z"] *
    tumor_df["slice_thickness_mm"]
)


# Histogram of voxel counts

plt.figure(figsize=(8,5))
plt.hist(
    tumor_df["total_voxels"],
    bins=50
)

plt.xlabel("Total voxels")
plt.ylabel("Number of scans")
plt.title("Scan voxel count distribution")

# There are 7 very large scans in tumor_df with >100,000,000 voxels, mostly from one center (University Hospital Tubingen)


# Adjust units of tumor volume and move columns so "tumor_volume_mm3" and "lesion_volume_mm3_mask" are next to each other

tumor_df["tumor_volume_mm3"] = (
    tumor_df["tumor_volume_cc"] * 1000
)

# desired column order
new_order = [
    'PanTS ID',
    'shape',
    'spacing',
    'ct phase',
    'sex',
    'age',
    'manufacturer',
    'manufacturer model',
    'study type',
    'site',
    'site detail',
    'site nationality',
    'study year',
    'tumor?',
    'structured report',
    'shape_tuple',
    'dim_x',
    'dim_y',
    'dim_z',
    'total_voxels',
    'spacing_tuple',
    'inplane_spacing_mm',
    'slice_thickness_mm',
    'report_clean',
    'pancreas_volume_cc',
    'pancreas_hu',
    'tumor_volume_cc',
    'tumor_hu',
    'pan_lesion_no',
    'pancreas_enlarged',
    'tumor_volume_mm3',
    'lesion_volume_mm3_mask', 
    'lesion_voxels_mask',
    'has_lesion_mask',
]

tumor_df = tumor_df[new_order]


# Export metadata_with_masks and tumor_df to CSV
tumor_df.to_csv(
    OUTPUT_DIR / "tumor_df_with_masks.csv",
    index=False
)

metadata_with_masks.to_csv(
    OUTPUT_DIR / "metadata_df_with_masks.csv",
    index=False
)
