#!/bin/bash -l

#SBATCH -M wice
#SBATCH --account=lp_h_pancreatic_surgery
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --exclude=k28g30
#SBATCH --job-name=lesion_predict
#SBATCH --output=lesion_predict_%j.out
# Change to your own email address if using Slurm notifications
#SBATCH --mail-user=your.email@example.com
#SBATCH --mail-type=BEGIN,END,FAIL

set -e

export nnUNet_raw=/gpfs1/scratch/374/vsc37478/nnUNet_raw
export nnUNet_preprocessed=/gpfs1/scratch/374/vsc37478/nnUNet_preprocessed
export nnUNet_results=/data/leuven/374/vsc37478/nnUNet_results

FOLD=$1

if [ "$FOLD" = "ensemble" ]; then
    OUTDIR=/data/leuven/374/vsc37478/Lesion_test_ensemble
    FOLDS="0 1 2 3 4"
else
    OUTDIR=/data/leuven/374/vsc37478/Lesion_test_fold${FOLD}
    FOLDS="$FOLD"
fi

echo "Node:"
hostname

echo "Predicting: $FOLDS"
echo "Output: $OUTDIR"
date

/data/leuven/374/vsc37478/conda_envs/nnunet/bin/nnUNetv2_predict \
    -i /gpfs1/scratch/374/vsc37478/nnUNet_raw/Dataset200_Lesion/imagesTs \
    -o $OUTDIR \
    -d 200 \
    -c 3d_fullres \
    -f $FOLDS

echo "Finished prediction"
date
