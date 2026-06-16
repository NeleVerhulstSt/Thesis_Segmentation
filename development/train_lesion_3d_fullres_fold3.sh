#!/bin/bash -l

#SBATCH -M wice
#SBATCH --account=lp_h_pancreatic_surgery
#SBATCH --partition=gpu_a100
#SBATCH --exclude=k28g30
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --job-name=lesion_fold3
#SBATCH --output=lesion_fold3_%j.out
# Change to your own email address if using Slurm notifications
#SBATCH --mail-user=your.email@example.com
#SBATCH --mail-type=BEGIN,END,FAIL

set -e

export nnUNet_raw=/gpfs1/scratch/374/vsc37478/nnUNet_raw
export nnUNet_preprocessed=/gpfs1/scratch/374/vsc37478/nnUNet_preprocessed
export nnUNet_results=/data/leuven/374/vsc37478/nnUNet_results

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Starting training"
date

/data/leuven/374/vsc37478/conda_envs/nnunet/bin/nnUNetv2_train \
    200 \
    3d_fullres \
    3

echo "Finished training"
date
