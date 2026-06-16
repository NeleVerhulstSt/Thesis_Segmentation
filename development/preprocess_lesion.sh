#!/bin/bash -l
#SBATCH -M wice
#SBATCH --account=lp_h_pancreatic_surgery
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=lesion_preproc
#SBATCH --output=lesion_preproc_%j.out
# Change to your own email address if using Slurm notifications
#SBATCH --mail-user=your.email@example.com
#SBATCH --mail-type=BEGIN,END,FAIL

export nnUNet_raw=/gpfs1/scratch/374/vsc37478/nnUNet_raw
export nnUNet_preprocessed=/gpfs1/scratch/374/vsc37478/nnUNet_preprocessed
export nnUNet_results=/data/leuven/374/vsc37478/nnUNet_results

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Starting preprocessing"
date

/data/leuven/374/vsc37478/conda_envs/nnunet/bin/nnUNetv2_plan_and_preprocess \
    -d 200 \
    -c 3d_fullres \
    --verify_dataset_integrity \
    --no_pbar

echo "Finished preprocessing"
date
