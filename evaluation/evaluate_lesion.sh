#!/bin/bash -l

#SBATCH -M wice
#SBATCH --account=lp_h_pancreatic_surgery
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=lesion_eval
#SBATCH --output=lesion_eval_%j.out
# Change to your own email address if using Slurm notifications
#SBATCH --mail-user=your.email@example.com
#SBATCH --mail-type=BEGIN,END,FAIL

set -e

export nnUNet_raw=/gpfs1/scratch/374/vsc37478/nnUNet_raw
export nnUNet_preprocessed=/gpfs1/scratch/374/vsc37478/nnUNet_preprocessed
export nnUNet_results=/data/leuven/374/vsc37478/nnUNet_results

TARGET=$1

echo "Node:"
hostname

echo "Evaluating: $TARGET"
date

/data/leuven/374/vsc37478/conda_envs/nnunet/bin/nnUNetv2_evaluate_folder \
    -djfile /gpfs1/scratch/374/vsc37478/nnUNet_raw/Dataset200_Lesion/dataset.json \
    -pfile /gpfs1/scratch/374/vsc37478/nnUNet_preprocessed/Dataset200_Lesion/nnUNetPlans.json \
    -np $SLURM_CPUS_PER_TASK \
    /gpfs1/scratch/374/vsc37478/nnUNet_raw/Dataset200_Lesion/labelsTs \
    /data/leuven/374/vsc37478/$TARGET

echo "Finished evaluation"
date
