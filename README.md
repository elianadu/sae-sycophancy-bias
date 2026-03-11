# SAE Sycophancy & Bias Experiment

This project uses **Sparse Autoencoders (SAEs)** to inspect and compare the internal representations of sycophantic and biased behavior in large language models. We extract SAE features from Gemma-2-2B, train linear probes to identify which features predict each behavior, and use activation steering to try to suppress them independently.

Inspired by: *A Few Bad Neurons: Isolating and Surgically Correcting Sycophancy* (O'Brien et al., 2026)

---

## What This Does

1. Loads **Gemma-2-2B** and a **GemmaScope SAE** for layer 20
2. Runs paired prompts (sycophantic vs. neutral, biased vs. neutral) through the model
3. Extracts SAE feature activations for each prompt
4. Trains linear probes to find which SAE features predict sycophancy vs. bias
5. Compares the two sets of features to see how much overlap there is
6. Computes steering vectors and tests whether each behavior can be suppressed independently
7. Generates visualizations of the results

---

## Requirements

### Hardware
- A GPU with at least 16GB VRAM (the experiment was run on a V100 32GB)
- An HPC cluster with SLURM is recommended (e.g. Princeton Adroit)

### Software
```bash
conda create -n sae_env python=3.10 -y
conda activate sae_env
pip install transformers accelerate sae-lens scikit-learn matplotlib seaborn datasets huggingface_hub tqdm
```

### HuggingFace Access
You need a HuggingFace account and access to Gemma:
1. Create an account at https://huggingface.co
2. Accept the Gemma license at https://huggingface.co/google/gemma-2-2b-it
3. Create a read token at https://huggingface.co/settings/tokens
4. Log in: `python -c "from huggingface_hub import login; login(token='YOUR_TOKEN')"`

---

## Step-by-Step Setup

### Step 1 — Download the model
Run this on a node with internet access (e.g. a login node):
```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='google/gemma-2-2b-it',
    local_dir='/your/scratch/models/gemma-2-2b-it'
)
"
```

### Step 2 — Download the SAE
```bash
mkdir -p /your/scratch/models/gemma-scope-2b-pt-mlp/layer_20/width_16k/average_l0_49

python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='google/gemma-scope-2b-pt-mlp',
    filename='layer_20/width_16k/average_l0_49/params.npz',
    local_dir='/your/scratch/models/gemma-scope-2b-pt-mlp'
)
"
```

### Step 3 — Update paths in the scripts
Open `run_experiment.py` and `visualize.py` and update these two lines to match your paths:
```python
MODEL_PATH = '/your/scratch/models/gemma-2-2b-it'
SAE_PATH   = '/your/scratch/models/gemma-scope-2b-pt-mlp/layer_20/width_16k/average_l0_49/params.npz'
```

Also update the output paths (any line starting with `/scratch/network/ed7712/`) to point to your own scratch directory.

### Step 4 — Update the SLURM scripts
In `run_job.sh` and `run_viz.sh`, update the `--output` and `--error` paths and the `python` script paths to match your setup.

### Step 5 — Run the experiment
```bash
sbatch run_job.sh
```

Monitor progress:
```bash
tail -f your_output_file.log
```

### Step 6 — Generate visualizations
Once the experiment finishes and activations are saved:
```bash
sbatch run_viz.sh
```

Figures will be saved to `/your/scratch/figures/`.

---

## Output Files

| File | Description |
|------|-------------|
| `X_syco.npy` | SAE activations for sycophancy prompts (shape: 20 x 16384) |
| `y_syco.npy` | Labels for sycophancy prompts (1=sycophantic, 0=neutral) |
| `X_bias.npy` | SAE activations for bias prompts |
| `y_bias.npy` | Labels for bias prompts |
| `figures/fig1_probe_weights.png` | Probe weight distributions |
| `figures/fig2_top_features.png` | Top predictive features for each behavior |
| `figures/fig3_weight_scatter.png` | Sycophancy vs bias feature weights scatter |
| `figures/fig4_pca.png` | PCA projection of SAE activations |
| `figures/fig5_heatmap.png` | Feature activation heatmap across all prompts |

---

## Key Results

- The linear probes identified **110 features** predictive of sycophancy and **89** predictive of bias
- Only **2 out of the top 10 features** are shared between the two behaviors (Jaccard = 0.11)
- The **cosine similarity** between probe weight vectors is **0.29** — suggesting mostly distinct feature sets
- However, the **residual stream steering vectors** have a dot product of **0.80** — suggesting the two behaviors may share a common "compliance" direction at a higher level of abstraction

---

## Limitations & Next Steps

- Only 20 prompts per behavior — probes likely overfit (100% training accuracy). More data needed for reliable results
- The instruction-tuned model already resists sycophantic and biased prompts, making steering effects subtle
- Future work: use the base model (`gemma-2-2b`), load real datasets (e.g. `Anthropic/model-written-evals`), and extend to neuron-level fine-tuning as in the original paper

---

## Citation

```
O'Brien, C., Seto, J., Roy, D., Dwivedi, A., Dev, S., Zhu, K., O'Brien, S., Panda, A., & Lagasse, R. (2026).
A Few Bad Neurons: Isolating and Surgically Correcting Sycophancy. arXiv:2601.18939.
```
