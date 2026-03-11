#!/bin/bash
#SBATCH --job-name=sae_viz
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/network/ed7712/viz_output_%j.log
#SBATCH --error=/scratch/network/ed7712/viz_error_%j.log

module load anaconda3/2024.2
conda activate sae_env

python /scratch/network/ed7712/visualize.py
