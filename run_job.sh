#!/bin/bash
#SBATCH --job-name=sae_experiment
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/network/ed7712/output_%j.log
#SBATCH --error=/scratch/network/ed7712/error_%j.log

module load anaconda3/2024.2
conda activate sae_env

python /scratch/network/ed7712/run_experiment.py
