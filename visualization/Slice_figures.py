'''Make figures with CT-scan, model prediction and ground truth side-by-side,
and a figure with a single PanTS example for explanation of the dataset.
'''

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

# Change this path to your local folder with dataset and predicted mask
DATASET_ROOT = Path("/path/to/data")

WINDOW_LEVEL = 50  # for abdominal CT scan
WINDOW_WIDTH = 400

HIGH_ALPHA = 0.60  # for small structures of interest
LOW_ALPHA = 0.30  # for large structures and less important ones

# Structures of interest
COLORS = {
    3:  "#D32F2F",   # aorta
    26: "#F44336",   # SMA
    5:  "#FF8A80",   # celiac artery

    22: "#0D47A1",   # postcava
    27: "#42A5F5",   # veins

    19: "#FF9800",   # pancreas head
    18: "#FFD54F",   # pancreas body
    20: "#8BC34A",   # pancreas tail

    21: "#00BCD4",   # pancreatic duct
    7:  "#7E57C2",   # common bile duct

    8:  "#CE93D8",   # duodenum
    24: "#A1887F",   # spleen

    28: "#C00000"    # lesion
}

LABELS = {
    3: "Aorta",
    5: "Celiac artery",
    7: "Common bile duct",
    8: "Duodenum",
    18: "Pancreas body",
    19: "Pancreas head",
    20: "Pancreas tail",
    21: "Pancreatic duct",
    22: "Postcava",
    24: "Spleen",
    26: "SMA",
    27: "Veins",
    28: "Lesion"
}

OTHER_COLOR = "#FFF2A8"

LOW_ALPHA_CLASSES = {8, 24}


# ============================================================
# FUNCTIONS
# ============================================================

def load_nifti(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    return arr


def apply_window(ct):
    lower = WINDOW_LEVEL - WINDOW_WIDTH / 2
    upper = WINDOW_LEVEL + WINDOW_WIDTH / 2

    ct = np.clip(ct, lower, upper)
    ct = (ct - lower) / (upper - lower)

    return ct


def create_overlay(mask):

    rgb = np.zeros((*mask.shape, 3), dtype=float)
    alpha = np.zeros(mask.shape, dtype=float)

    unique_labels = np.unique(mask)

    for label in unique_labels:

        if label == 0:
            continue

        region = mask == label

        if label in COLORS:

            color = COLORS[label]

            rgb_region = np.array([
                int(color[1:3], 16),
                int(color[3:5], 16),
                int(color[5:7], 16)
            ]) / 255

            rgb[region] = rgb_region

            
            if label == 28:
                alpha[region] = 0.9  # to make lesion clearly visible

            elif label in LOW_ALPHA_CLASSES:
                alpha[region] = LOW_ALPHA

            else:
                alpha[region] = HIGH_ALPHA

        else:
            rgb_region = np.array([
                int(OTHER_COLOR[1:3], 16),
                int(OTHER_COLOR[3:5], 16),
                int(OTHER_COLOR[5:7], 16)
            ]) / 255

            rgb[region] = rgb_region
            alpha[region] = LOW_ALPHA

    return rgb, alpha


def plot_case(
        ct_path,
        gt_path,
        pred_path,
        slice_idx,
        output_file=None):

    print("Starting plot_case")
    ct = load_nifti(ct_path)
    gt = load_nifti(gt_path)
    pred = load_nifti(pred_path)
    print("Done loading")

    print("CT shape:", ct.shape)
    print("GT shape:", gt.shape)
    print("Prediction shape:", pred.shape)

    print("Requested slice:", slice_idx)
    print("Number of slices:", ct.shape[0])

    assert ct.shape == gt.shape == pred.shape

    ct_slice = apply_window(ct[slice_idx])

    gt_slice = gt[slice_idx]
    pred_slice = pred[slice_idx]

    ct_slice = np.rot90(ct_slice, 2)  # Rotate to get same view as in 3D slicer
    gt_slice = np.rot90(gt_slice, 2)  # Rotate to get same view as in 3D slicer
    pred_slice = np.rot90(pred_slice, 2)  # Rotate to get same view as in 3D slicer

    gt_rgb, gt_alpha = create_overlay(gt_slice)
    pred_rgb, pred_alpha = create_overlay(pred_slice)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(9, 3),
        dpi=300
    )


    for ax in axes:  # no titles above figures
        ax.axis("off")
    

    # CT
    axes[0].imshow(ct_slice, cmap="gray")

    # GT
    axes[1].imshow(ct_slice, cmap="gray")
    axes[1].imshow(gt_rgb, alpha=gt_alpha)

    # Prediction
    axes[2].imshow(ct_slice, cmap="gray")
    axes[2].imshow(pred_rgb, alpha=pred_alpha)

    plt.subplots_adjust(wspace=0.02)  # to reduce white space between figures

    if output_file:
        plt.savefig(
            output_file,
            bbox_inches="tight",
            dpi=300
        )

    print("About to show figure")
    plt.show()
    print("Finished")

# Example of application for a test case
plot_case(
    ct_path= DATASET_ROOT / "imageTs" / "Lesion_00009135_0000" / "ct.nii.gz",
    gt_path= DATASET_ROOT / "labelTs" / "Lesion_00009135" / "combined_labels.nii.gz",
    pred_path= DATASET_ROOT / "prediction" / "LLesion_00009135" / "ct.nii.gz",
    slice_idx=30,
    output_file="Figure_case9135.png"
)


# =============================================
# Generate legend as separate figure
# =============================================


def save_legend(output_file="legend.png"):

    legend_items = []

    for label, name in LABELS.items():

        legend_items.append(
            Patch(
                facecolor=COLORS[label],
                edgecolor="black",
                label=name
            )
        )

    legend_items.append(
        Patch(
            facecolor=OTHER_COLOR,
            edgecolor="black",
            label="Other structures"
        )
    )

    fig, ax = plt.subplots(figsize=(4, 6))

    ax.legend(
        handles=legend_items,
        loc="center",
        frameon=False,
        fontsize=10
    )

    ax.axis("off")

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

save_legend("Legend_13structures.png")


# =====================================================
# PanTS example
# =====================================================

# Add colors for extra structures
FULL_PANTS_COLORS = COLORS.copy()

EXTRA_COLORS = {
    1: "#8DD3C7",
    2: "#FFFFB3",
    4: "#BEBADA",
    6: "#FB8072",
    9: "#80B1D3",
    10: "#FDB462",
    11: "#B3DE69",
    12: "#FCCDE5",
    13: "#D9D9D9",
    14: "#BC80BD",
    15: "#CCEBC5",
    16: "#FFED6F",
    17: "#FFF59D",   # pancreas (whole)
    23: "#CAB2D6",
    25: "#FDBF6F"
}

FULL_PANTS_COLORS.update(EXTRA_COLORS)

# Add extra names
FULL_PANTS_LABELS = {
    1:  "Left adrenal gland",
    2:  "Right adrenal gland",
    3:  "Aorta",
    4:  "Bladder",
    5:  "Celiac artery",
    6:  "Colon",
    7:  "Common bile duct",
    8:  "Duodenum",
    9:  "Left femur",
    10: "Right femur",
    11: "Gallbladder",
    12: "Left kidney",
    13: "Right kidney",
    14: "Liver",
    15: "Left lung",
    16: "Right lung",
    17: "Pancreas",
    18: "Pancreas body",
    19: "Pancreas head",
    20: "Pancreas tail",
    21: "Pancreatic duct",
    22: "Postcava",
    23: "Prostate",
    24: "Spleen",
    25: "Stomach",
    26: "Superior mesenteric artery",
    27: "Veins",
    28: "Pancreatic lesion"
}

# New overlay function
def create_overlay_full(mask):

    rgb = np.zeros((*mask.shape, 3), dtype=float)
    alpha = np.zeros(mask.shape, dtype=float)

    for label in np.unique(mask):

        if label == 0:
            continue

        if label not in FULL_PANTS_COLORS:
            continue

        region = mask == label

        color = FULL_PANTS_COLORS[label]

        rgb_region = np.array([
            int(color[1:3], 16),
            int(color[3:5], 16),
            int(color[5:7], 16)
        ]) / 255

        rgb[region] = rgb_region

        if label == 28:
            alpha[region] = 0.9
        elif label in {8, 24}:
            alpha[region] = 0.3
        else:
            alpha[region] = 0.6

    return rgb, alpha

# New plotting function
def plot_reference_case(
        ct_path,
        gt_path,
        slice_idx,
        output_file=None):

    ct = load_nifti(ct_path)
    gt = load_nifti(gt_path)

    ct_slice = apply_window(ct[slice_idx])
    gt_slice = gt[slice_idx]

    save_slice_legend(  # to save legend to separate figure
        gt_slice,
        output_file="Legend_Figure2.png"
    )

    gt_rgb, gt_alpha = create_overlay_full(gt_slice)

    fig = plt.figure(
        figsize=(10, 4),
        dpi=300
    )

    fig, ax = plt.subplots(
        figsize=(6, 6),
        dpi=300
        )

    ax.imshow(ct_slice, cmap="gray")
    ax.imshow(gt_rgb, alpha=gt_alpha)
    ax.axis("off")


    plt.tight_layout()

    if output_file:
        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


# Function to plot legend separately, only structures present in slice
def save_slice_legend(
        gt_slice,
        output_file="Legend_present_structures.png"):

    present_labels = sorted(
        [label for label in np.unique(gt_slice) if label > 0]
    )

    legend_items = []

    for label in present_labels:

        legend_items.append(
            Patch(
                facecolor=FULL_PANTS_COLORS[label],
                edgecolor="black",
                label=FULL_PANTS_LABELS[label]
            )
        )

    fig, ax = plt.subplots(figsize=(10, 2))

    ax.legend(
        handles=legend_items,
        loc="center",
        frameon=False,
        fontsize=10,
        ncol=4
    )

    ax.axis("off")

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        transparent=True
    )

    plt.close()

# Apply function
plot_reference_case(
    ct_path= DATASET_ROOT / "imageTs" / "Lesion_00001973_0000" / "ct.nii.gz",
    gt_path= DATASET_ROOT / "labelTs" / "Lesion_00001973" / "combined_labels.nii.gz",
    slice_idx=43,
    output_file="Figure_PanTS_reference_case.png"
)

