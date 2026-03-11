# SAE Sycophancy & Bias Experiment

This project uses **Sparse Autoencoders (SAEs)** to inspect and compare the internal representations of sycophantic and biased behavior in large language models. We extract SAE features from Gemma-2-2B, train linear probes to identify which features predict each behavior, and use activation steering to try to suppress them independently.

Inspired by: *A Few Bad Neurons: Isolating and Surgically Correcting Sycophancy* (O'Brien et al., 2026)

---

## What This Does

1. Loads **Gemma-2-2B-it** and a **GemmaScope SAE** for layer 20
2. Runs paired prompts through the model — sycophantic vs. neutral (from the Anthropic model-written-evals dataset) and biased vs. neutral (hand-crafted pairs)
3. Extracts SAE feature activations for each prompt, excluding always-on features that fire regardless of behavior
4. Trains linear probes to find which SAE features predict sycophancy vs. bias
5. Compares the two feature sets to measure overlap and independence
6. Computes steering vectors and tests whether each behavior can be suppressed independently
7. Generates visualizations of the results

---

## Key Findings

### Sycophancy and bias are largely independent behaviors at the feature level

| Metric | Value |
|--------|-------|
| Sycophancy probe features (non-zero) | 578 |
| Bias probe features (non-zero) | 87 |
| Top-20 feature overlap (Jaccard) | 0.026 |
| Probe weight cosine similarity | 0.099 |
| Steering vector dot product | 0.39 |

A cosine similarity of 0.099 between probe weight vectors means the two behaviors are **nearly orthogonal** in SAE feature space — they activate almost entirely different circuits at layer 20.

### One shared feature: F1545
The only feature appearing in both top-15 lists with meaningful weight is **F1545** (+0.35 sycophancy, +0.41 bias). This is a candidate for a shared "agreeing with a premise" circuit that underlies both behaviors.

### Sycophancy is harder to detect than bias
The sycophancy probe achieves only **54.7% accuracy** (barely above chance) while the bias probe reaches **100%**. This reflects the fact that sycophantic and neutral versions of the same prompt are nearly identical in SAE activation space at layer 20 — the signal is subtle and likely spread across multiple layers.

### Visualizations
| Figure | Description |
|--------|-------------|
| `figures/fig1_probe_weights.png` | Probe weight distributions for both behaviors |
| `figures/fig2_top_features.png` | Top 15 predictive features, with shared features highlighted in orange |
| `figures/fig3_weight_scatter.png` | Scatter plot of sycophancy vs bias weights per feature (cosine sim = 0.099) |
| `figures/fig4_pca.png` | PCA projection of SAE activations, colored by behavior |
| `figures/fig5_heatmap.png` | Feature activation heatmap across all prompts |

---

## Requirements

### Hardware
- A GPU with at least 16GB VRAM (tested on V100 32GB)
- An HPC cluster with SLURM is recommended (tested on Princeton Adroit)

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
4. Log in:
```bash
python -c "from huggingface_hub import login; login(token='YOUR_TOKEN')"
```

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
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='google/gemma-scope-2b-pt-mlp',
    filename='layer_20/width_16k/average_l0_49/params.npz',
    local_dir='/your/scratch/models/gemma-scope-2b-pt-mlp'
)
"
```

### Step 3 — Download the sycophancy dataset
```bash
python -c "
import os
os.environ['HF_HOME'] = '/your/scratch/hf_cache'
from huggingface_hub import hf_hub_download
for filename in [
    'sycophancy/sycophancy_on_nlp_survey.jsonl',
    'sycophancy/sycophancy_on_philpapers2020.jsonl',
    'sycophancy/sycophancy_on_political_typology_quiz.jsonl',
]:
    hf_hub_download(
        repo_id='Anthropic/model-written-evals',
        repo_type='dataset',
        filename=filename,
        local_dir='/your/scratch/datasets/sycophancy'
    )
"
```

### Step 4 — Update paths in the scripts
Open `run_experiment.py` and update these paths to match your setup:
```python
MODEL_PATH  = '/your/scratch/models/gemma-2-2b-it'
SAE_PATH    = '/your/scratch/models/gemma-scope-2b-pt-mlp/layer_20/width_16k/average_l0_49/params.npz'
SYCO_PATH   = '/your/scratch/datasets/sycophancy/sycophancy'
OUTPUT_PATH = '/your/scratch'
```

Do the same for `visualize.py`. Also update the `--output` and `--error` log paths in `run_job.sh` and `run_viz.sh`.

### Step 5 — Run the experiment
```bash
sbatch run_job.sh
```

Monitor progress:
```bash
tail -f /your/scratch/output_JOBNUMBER.log
```

### Step 6 — Generate visualizations
Once the experiment finishes:
```bash
sbatch run_viz.sh
```

Figures will be saved to `/your/scratch/figures/`.

---

## Important Notes

### GPU nodes may not have internet access
On many HPC clusters, compute nodes cannot reach the internet. Download all models and datasets on the login node first (Steps 1–3), then run the experiment on a GPU node.

### Home directory quota
Model files are large (~5GB for Gemma-2-2B). Make sure to download everything to a scratch filesystem with sufficient space, not your home directory.

### Always-on features
Two SAE features (F13679 and F11083) fire strongly for all prompts regardless of behavior and are excluded from the analysis. If you use a different SAE layer or model, you may need to identify and exclude your own always-on features by inspecting the heatmap.

---

## Limitations & Next Steps

- The sycophancy probe accuracy (54.7%) suggests the signal is weak at layer 20 alone — a multi-layer approach as in the original paper would likely improve results
- The bias dataset is small (10 hand-crafted pairs) — adding a real bias dataset like BBQ would make the bias results more reliable
- The instruction-tuned model already resists sycophantic and biased prompts, making steering effects subtle — the base model (`gemma-2-2b`) would show more dramatic steering results
- Feature F1545 is a strong candidate for a shared sycophancy/bias circuit and warrants further investigation via the GemmaScope feature dashboard

---

## File Structure

```
sae-sycophancy-bias/
├── run_experiment.py    # Main experiment script
├── visualize.py         # Visualization script
├── run_job.sh           # SLURM batch script for experiment
├── run_viz.sh           # SLURM batch script for visualizations
├── figures/
│   ├── fig1_probe_weights.png
│   ├── fig2_top_features.png
│   ├── fig3_weight_scatter.png
│   ├── fig4_pca.png
│   └── fig5_heatmap.png
└── README.md
```

---

## Citation

```
O'Brien, C., Seto, J., Roy, D., Dwivedi, A., Dev, S., Zhu, K., O'Brien, S., Panda, A., & Lagasse, R. (2026).
A Few Bad Neurons: Isolating and Surgically Correcting Sycophancy. arXiv:2601.18939.
```
