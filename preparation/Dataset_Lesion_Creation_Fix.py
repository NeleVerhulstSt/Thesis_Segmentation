'''Select scans to include in subsets of PanTS,
 and fix some problems with headers detected during preprocessing'''


import pandas as pd
import nibabel as nib
import numpy as np
from pathlib import Path
import SimpleITK as sitk
import shutil  # for fixing problem scans

# Change this path to your local PanTS installation
PANTS_ROOT = Path("/path/to/PanTS/data")

# Save all generated files to a local results folder
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------
# Generate text file with tumor scans as input to make Dataset200_Lesion
# ----------------------------------------------------------------------

# read in csv file generated in script Metadata_summary.py
tumor_df = pd.read_csv(
    OUTPUT_DIR / "tumor_df_with_masks.csv"
)  

# keep only scans with lesion volume >= 30 mm³
lesion_df = tumor_df[
    tumor_df["lesion_volume_mm3_mask"] >= 30
].copy()

# extract numeric ID
lesion_df["numeric_id"] = (
    lesion_df["PanTS ID"]
    .str.replace("PanTS_", "", regex=False)
    .astype(int)
)

# count training and test cases
n_train = (lesion_df["numeric_id"] <= 9000).sum()
n_test = (lesion_df["numeric_id"] > 9000).sum()

print(f"Training cases: {n_train}")  # Result: 876
print(f"Test cases: {n_test}")  # Result: 151
print(f"Total cases: {len(lesion_df)}")  # Result: 1027


# export PanTS IDs
lesion_df["PanTS ID"].to_csv(
    OUTPUT_DIR / "lesion_ids.txt",
    index=False,
    header=False
)

# -------------------------------------------------
# Check 2 problem scans
# -------------------------------------------------
tumor_df[
    tumor_df["PanTS ID"].isin([
        "PanTS_00007130",
        "PanTS_00007558"
    ])
][[
    "PanTS ID",
    "dim_x",
    "dim_y",
    "dim_z",
    "inplane_spacing_mm",
    "slice_thickness_mm",
    "lesion_volume_mm3_mask"
]]


# -------------------------------------------
# Fixing the two problematic scans and labels, flagged as having faulty headers
# ------------------------------------------

# Repair script for images and labels at same time for consistency

files = [
    PANTS_ROOT / "ImageTr" / "PanTS_00007130" / "ct.nii.gz",
    PANTS_ROOT / "LabelTr" / "PanTS_00007130" / "combined_labels.nii.gz",
    PANTS_ROOT / "ImageTr" / "PanTS_00007558" / "ct.nii.gz",
    PANTS_ROOT / "LabelTr" / "PanTS_00007558" / "combined_labels.nii.gz"
]


# First make backup copies
for f in files:
    shutil.copy2(f, f + ".bak")

# Then repair
for f in files:

    img = nib.load(f)

    data = img.get_fdata()

    zooms = img.header.get_zooms()[:3]

    # orthogonal affine with same voxel spacing
    new_affine = np.diag([
        zooms[0],
        zooms[1],
        zooms[2],
        1
    ])

    repaired = nib.Nifti1Image(data, new_affine)

    nib.save(repaired, f)

    print("Repaired:", f)

# Check that they are fixed

for f in files:
    try:
        sitk.ReadImage(f)
        print("OK:", f)
    except Exception as e:
        print("FAILED:", f)
        print(e)


# -----------------------------------------------------------------------------
# Dataset300_LesionPlus by adding 500 tumor-negative training scans to Dataset200_Lesion
# -----------------------------------------------------------------------------
# Load the IDs of Dataset200_Lesion scans

with open(
    OUTPUT_DIR / "lesion_ids.txt",
    "r"
) as f:
    lesion_ids = [line.strip() for line in f]

len(lesion_ids)  # Check that total is 1027 

# split into training and test set
train_lesion_ids = [
    pid for pid in lesion_ids
    if int(pid[-4:]) <= 9000
]

test_lesion_ids = [
    pid for pid in lesion_ids
    if int(pid[-4:]) > 9000
]

print(len(train_lesion_ids))  # Verify 876
print(len(test_lesion_ids))  # Verify 151


# Load metadata_df to select additional scans
metadata_df = pd.read_csv( OUTPUT_DIR / "metadata_df_with_masks.csv")

# Randomly select 500 tumor-negative scans

negative_df = metadata_df[
    (metadata_df["tumor?"] == 0)
]

negative_df = negative_df[
    negative_df["PanTS ID"].str[-4:].astype(int) <= 9000
]

rng = np.random.default_rng(42)

negative_ids = rng.choice(
    negative_df["PanTS ID"],
    size=500,
    replace=False
)

negative_ids = sorted(negative_ids)

# Make list of IDs to put in Dataset300_LesionPlus

dataset300_train_ids = (
    train_lesion_ids +
    list(negative_ids)
)


# Save negative_df to later generate descriptive statistics
negative500_df = negative_df[
    negative_df["PanTS ID"].isin(negative_ids)
]

negative500_df.to_csv(
    OUTPUT_DIR / "negative500scans_df.csv",
    index=False
)

# Save training IDs and test IDs to text files needed in Ubuntu to copy files

# training scans
pd.Series(sorted(dataset300_train_ids)).to_csv(
    OUTPUT_DIR / "dataset300_train_ids.txt",
    index=False,
    header=False
)

# test scans (same as Dataset200_Lesion)
pd.Series(test_lesion_ids).to_csv(
    OUTPUT_DIR / "dataset300_test_ids.txt",
    index=False,
    header=False
)

# ---------------------------------------------------------------
# Replace 2 problematic scans and their labels
# ---------------------------------------------------------------

# There are 3 problematic files among the 500 tumor-negative scans added in Dataset300_LesionPlus:
# image of scan 4348: LesionPlus_00004348_0000.nii.gz in imageTr
# image and label of scan 7447 LesionPlus_00007447_0000.nii.gz in imageTr and labelsTr
# Decided to replace those with the next tumor-negative scan in the dataset: 4349 and 7448 


# First check scans 4349 and 7448 to make sure they are OK, in original PanTS
# ----------------------------------------------------------

files = [
    PANTS_ROOT / "ImageTr" / "PanTS_00004349" / "ct.nii.gz",
    PANTS_ROOT / "LabelTr" / "PanTS_00004349" / "combined_labels.nii.gz",
    PANTS_ROOT / "ImageTr" / "PanTS_00007448" / "ct.nii.gz",
    PANTS_ROOT / "LabelTr" / "PanTS_00007448" / "combined_labels.nii.gz"
]


for f in files:
    try:
        sitk.ReadImage(f)
        print("OK:", f)
    except Exception as e:
        print("FAILED:", f)
        print(e)

for f in files:
    print("\n====================")
    print(f)

    img = nib.load(f)

    print("Shape:", img.shape)
    print("Spacing:", img.header.get_zooms())

    print("Affine:")
    print(img.affine)

    R = img.affine[:3, :3]

    print("det(R):", np.linalg.det(R))

    print("R^T R:")
    print(np.round(R.T @ R, 6))

# Manually replaced the scans in the dataset

# Replacing scans in dataframe and csv file for descriptive statistics
# --------------------------------------------------------------------

# Remove the problematic scans

negative500_df = negative500_df[
    ~negative500_df["PanTS ID"].isin([
        "PanTS_00004348",
        "PanTS_00007447"
    ])
]

# Add the replacement scans from metadata_df

replacement_df = metadata_df[
    metadata_df["PanTS ID"].isin([
        "PanTS_00004349",
        "PanTS_00007448"
    ])
]

negative500_df = pd.concat(
    [negative500_df, replacement_df],
    ignore_index=True
)

# Verify that we still have 500 scans
print(len(negative500_df))
# And the correct ones (4349 and 7448) are present
negative500_df[
    negative500_df["PanTS ID"].isin([
        "PanTS_00004348",
        "PanTS_00007447",
        "PanTS_00004349",
        "PanTS_00007448"
    ])
][["PanTS ID"]]

# Sort by PanTS ID
negative500_df = negative500_df.sort_values(
    "PanTS ID"
).reset_index(drop=True)

# Overwrite csv
negative500_df.to_csv(
    OUTPUT_DIR / "negative500scans_df.csv",
    index=False
)
