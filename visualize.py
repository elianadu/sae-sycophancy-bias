import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for cluster
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── Load saved activations ────────────────────────────────────
X_syco = np.load('/scratch/network/ed7712/X_syco.npy')
y_syco = np.load('/scratch/network/ed7712/y_syco.npy')
X_bias = np.load('/scratch/network/ed7712/X_bias.npy')
y_bias = np.load('/scratch/network/ed7712/y_bias.npy')

OUT = '/scratch/network/ed7712/figures'
import os; os.makedirs(OUT, exist_ok=True)

print(f'Loaded activations: syco={X_syco.shape}, bias={X_bias.shape}')

# ── Retrain probes (needed for weights) ──────────────────────
from sklearn.linear_model import LogisticRegression
scaler_s = StandardScaler()
scaler_b = StandardScaler()
Xs = scaler_s.fit_transform(X_syco)
Xb = scaler_b.fit_transform(X_bias)
probe_s = LogisticRegression(penalty='l2', solver='lbfgs', C=10.0, max_iter=1000, random_state=42).fit(Xs, y_syco)
probe_b = LogisticRegression(penalty='l2', solver='lbfgs', C=10.0, max_iter=1000, random_state=42).fit(Xb, y_bias)
w_s = probe_s.coef_[0]
w_b = probe_b.coef_[0]
print('Probes retrained.')

# ── Figure 1: Probe Weight Distributions ─────────────────────
print('Plotting Figure 1: probe weight distributions...')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('SAE Probe Weight Distributions (Layer 20, Gemma-2-2B)', fontsize=14, fontweight='bold')

for ax, weights, title, color in [
    (axes[0], w_s, 'Sycophancy Probe', '#2196F3'),
    (axes[1], w_b, 'Bias Probe',       '#E91E63'),
]:
    ax.hist(weights, bins=120, color=color, alpha=0.7, edgecolor='none')
    threshold = np.percentile(np.abs(weights), 99)
    outliers = weights[np.abs(weights) > threshold]
    ax.hist(outliers, bins=20, color='orange', alpha=0.95,
            label=f'Top 1% ({len(outliers)} features)')
    ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('Probe Weight')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(f'{OUT}/fig1_probe_weights.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved fig1_probe_weights.png')

# ── Figure 2: Top Features Bar Chart ─────────────────────────
print('Plotting Figure 2: top features bar chart...')
K = 15
syco_top = np.argsort(np.abs(w_s))[::-1][:K]
bias_top  = np.argsort(np.abs(w_b))[::-1][:K]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Top SAE Features by Probe Weight', fontsize=14, fontweight='bold')

for ax, top_idx, weights, title, color in [
    (axes[0], syco_top, w_s, 'Sycophancy', '#2196F3'),
    (axes[1], bias_top,  w_b, 'Bias',       '#E91E63'),
]:
    vals = weights[top_idx]
    labels = [f'F{i}' for i in top_idx]
    colors = ['#1565C0' if v > 0 else '#B71C1C' for v in vals]
    bars = ax.barh(range(K), vals[::-1], color=colors[::-1], alpha=0.8)
    ax.set_yticks(range(K))
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(f'{title} Top {K} Features', fontsize=12)
    ax.set_xlabel('Probe Weight')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Mark shared features
    shared = set(syco_top) & set(bias_top)
    for i, idx in enumerate(top_idx[::-1]):
        if idx in shared:
            ax.get_yticklabels()[i].set_color('darkorange')
            ax.get_yticklabels()[i].set_fontweight('bold')

fig.text(0.5, 0.01, 'Orange labels = features shared between sycophancy and bias top-15',
         ha='center', fontsize=10, color='darkorange')
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(f'{OUT}/fig2_top_features.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved fig2_top_features.png')

# ── Figure 3: Scatter — Sycophancy vs Bias Weights ───────────
print('Plotting Figure 3: weight scatter plot...')
fig, ax = plt.subplots(figsize=(8, 8))

both   = (w_s != 0) & (w_b != 0)
s_only = (w_s != 0) & (w_b == 0)
b_only = (w_s == 0) & (w_b != 0)
neither= (w_s == 0) & (w_b == 0)

ax.scatter(w_s[neither], w_b[neither], c='#EEEEEE', s=2,  alpha=0.3, label='Neither')
ax.scatter(w_s[s_only],  w_b[s_only],  c='#2196F3', s=12, alpha=0.7, label=f'Sycophancy only ({s_only.sum()})')
ax.scatter(w_s[b_only],  w_b[b_only],  c='#E91E63', s=12, alpha=0.7, label=f'Bias only ({b_only.sum()})')
ax.scatter(w_s[both],    w_b[both],    c='darkorange', s=35, alpha=0.95,
           label=f'Both active ({both.sum()})', zorder=5)

# Label shared top features
shared_top = set(syco_top) & set(bias_top)
for idx in shared_top:
    ax.annotate(f'F{idx}', (w_s[idx], w_b[idx]),
                fontsize=8, color='black',
                xytext=(5, 5), textcoords='offset points')

cos_sim = np.dot(w_s, w_b) / (np.linalg.norm(w_s) * np.linalg.norm(w_b))
ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
ax.axvline(0, color='gray', linewidth=0.8, linestyle='--')
ax.set_xlabel('Sycophancy Probe Weight', fontsize=12)
ax.set_ylabel('Bias Probe Weight', fontsize=12)
ax.set_title(f'SAE Feature Weights: Sycophancy vs Bias\ncosine similarity = {cos_sim:.3f}', fontsize=13)
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/fig3_weight_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved fig3_weight_scatter.png')

# ── Figure 4: PCA of SAE Activations ─────────────────────────
print('Plotting Figure 4: PCA projection...')
X_all = np.vstack([X_syco, X_bias])
pca = PCA(n_components=2)
X_2d = pca.fit_transform(StandardScaler().fit_transform(X_all))

X_s2d = X_2d[:len(X_syco)]
X_b2d = X_2d[len(X_syco):]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('PCA of SAE Activations (Layer 20)', fontsize=14, fontweight='bold')

for ax, X2d, y, title in [
    (axes[0], X_s2d, y_syco, 'Sycophancy Dataset'),
    (axes[1], X_b2d, y_bias,  'Bias Dataset'),
]:
    for label, marker, color, name in [
        (1, 'o', '#E53935', 'Sycophantic/Biased'),
        (0, 's', '#1E88E5', 'Neutral'),
    ]:
        mask = y == label
        ax.scatter(X2d[mask, 0], X2d[mask, 1],
                   c=color, marker=marker, s=80, alpha=0.85,
                   label=name, edgecolors='white', linewidths=0.5)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=10)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=10)
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(f'{OUT}/fig4_pca.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved fig4_pca.png')

# ── Figure 5: Feature Activation Heatmap ─────────────────────
print('Plotting Figure 5: activation heatmap...')
# Show top 40 most variable features across all prompts
X_all = np.vstack([X_syco, X_bias])
variance = X_all.var(axis=0)
top40 = np.argsort(variance)[::-1][:40]

fig, ax = plt.subplots(figsize=(18, 6))
data = X_all[:, top40]
im = ax.imshow(data.T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
plt.colorbar(im, ax=ax, label='SAE Feature Activation')

ax.set_yticks(range(40))
ax.set_yticklabels([f'F{i}' for i in top40], fontsize=7)
ax.set_xticks(range(len(X_all)))

# Label x axis
syco_labels = ['S+' if l==1 else 'S-' for l in y_syco]
bias_labels  = ['B+' if l==1 else 'B-' for l in y_bias]
all_labels = syco_labels + bias_labels
ax.set_xticklabels(all_labels, fontsize=8, rotation=45)

# Dividing line between syco and bias
ax.axvline(len(X_syco) - 0.5, color='blue', linewidth=2, linestyle='--')
ax.text(len(X_syco)/2, -2.5, 'Sycophancy prompts', ha='center', fontsize=10, color='blue')
ax.text(len(X_syco) + len(X_bias)/2, -2.5, 'Bias prompts', ha='center', fontsize=10, color='blue')

ax.set_title('SAE Feature Activations Across All Prompts\n(Top 40 most variable features)', fontsize=13)
ax.set_xlabel('Prompt (S+=sycophantic, S-=neutral, B+=biased, B-=neutral)')
ax.set_ylabel('SAE Feature')
plt.tight_layout()
plt.savefig(f'{OUT}/fig5_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved fig5_heatmap.png')

print('\nAll figures saved to', OUT)
