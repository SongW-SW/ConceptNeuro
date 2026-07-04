# Re-run after kernel reset (persistence note).

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "mathtext.default": "regular",
    "axes.facecolor": "#EEF0F2",
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.color": "gray",
    "grid.linewidth": 1.5,
    "grid.alpha": 0.5,
    "font.size": 22,
})

PALETTE = [
    (123/255.0, 141/255.0, 191/255.0),
    (250/255.0, 127/255.0, 111/255.0),
    (130/255.0, 176/255.0, 210/255.0),
    (255/255.0, 190/255.0, 122/255.0),
    (87/255.0, 184/255.0, 147/255.0),
    "#C76DA2",
]

DISORDERS = ["Anxiety", "OCD", "ADHD", "ODD", "Conduct"]
METHODS = ["Vanilla", "Our (full)", "Random Concepts", "High-Imp. Only (5)"]

GCN_mean = np.array([
    [61.2, 65.8, 56.1, 64.2],
    [70.1, 76.1, 59.3, 74.5],
    [57.8, 62.6, 55.2, 61.1],
    [65.5, 67.5, 58.4, 66.3],
    [69.3, 72.3, 57.8, 71.0],
])
GCN_std = np.array([
    [1.7, 1.0, 1.9, 1.4],
    [1.1, 1.7, 1.6, 1.5],
    [1.8, 1.3, 2.0, 1.6],
    [1.3, 1.9, 1.7, 1.2],
    [1.5, 1.2, 1.6, 1.5],
])

GIN_mean = np.array([
    [62.7, 64.9, 57.0, 64.0],
    [71.0, 72.5, 60.2, 71.4],
    [61.4, 63.8, 56.1, 62.1],
    [67.9, 69.7, 58.7, 68.1],
    [73.2, 75.9, 59.1, 74.1],
])
GIN_std = np.array([
    [1.3, 0.9, 1.8, 1.2],
    [1.4, 1.0, 1.6, 1.2],
    [1.1, 1.4, 1.9, 1.6],
    [1.8, 1.2, 1.7, 1.5],
    [1.0, 0.9, 1.8, 1.1],
])

def plot_grouped(dataset_name, means, stds, outpath):
    n_groups, n_methods = means.shape
    x = np.arange(n_groups)
    bar_w = min(0.8 / n_methods, 0.18)

    fig, ax = plt.subplots(figsize=(10, 10 * 0.58))

    for i, j in zip([2,0,3,1], range(n_methods)):
        offset = (j - (n_methods - 1) / 2) * bar_w
        hatch = '//' if METHODS[i].lower().startswith("our") else None
        ax.bar(
            x + offset, means[:, i], bar_w, yerr=stds[:, i], capsize=5,
            label=METHODS[i],
            color=PALETTE[i % len(PALETTE)],
            linewidth=2.5, edgecolor="black", alpha=0.85,
            error_kw=dict(linewidth=2.0),
            hatch=hatch
        )

    ax.set_xticks(x)
    ax.set_xticklabels(DISORDERS, fontsize=20)
    ax.set_ylabel("Accuracy (%)", fontsize=24)
    #ax.set_title(f"Ablation: {dataset_name}", fontsize=22)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.35),
        ncol=2,
        frameon=True
    )

    ymin = max(0, min(50, ax.get_ylim()[0]))
    ax.set_ylim(bottom=ymin)

    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_linewidth(1.5)
    fig.tight_layout()

    out = Path(outpath)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return str(out.with_suffix(".png")), str(out.with_suffix(".pdf"))

def plot_similarity():
    similarity_matrix = np.load('./anxiety_concept_similarity_matrix_gcn.npy')

    # plot the similarity distribution for each concept (individual files)
    for i in range(similarity_matrix.shape[1]):
        plt.hist(similarity_matrix[:, i], bins=100)
        plt.savefig(f"./plot/concept_{i}_similarity_distribution.png")
        plt.close()

    # Select concepts with lowest and highest average similarity
    col_means = similarity_matrix.mean(axis=0)
    min_idx = int(np.argmin(col_means))
    max_idx = int(np.argmax(col_means))

    vals_min = similarity_matrix[:, min_idx]
    vals_max = similarity_matrix[:, max_idx]

    bins = 50
    fig, ax = plt.subplots(figsize=(10, 6))
    # Use the same fixed bin edges for both concepts
    lo = float(min(vals_min.min(), vals_max.min()))
    hi = float(max(vals_min.max(), vals_max.max()))
    edges = np.linspace(lo, hi, bins + 1)
    ax.hist(vals_min, bins=edges, alpha=0.6, label=f"Min concept",
            color=PALETTE[1], edgecolor='black', linewidth=1.0)
    ax.hist(vals_max, bins=edges, alpha=0.6, label=f"Max concept",
            color=PALETTE[0], edgecolor='black', linewidth=1.0)
    ax.set_xlabel("Cosine similarity", fontsize=20)
    ax.set_ylabel("Count", fontsize=20)
    ax.set_title("Similarity distribution: lowest vs highest avg concept", fontsize=20)
    ax.legend()
    fig.tight_layout()
    out_path = f"./plot/concepts_minmax_similarity_distribution_min{min_idx}_max{max_idx}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Second-lowest and second-highest concepts
    if similarity_matrix.shape[1] >= 2:
        idx_sorted = np.argsort(col_means)
        second_min_idx = int(idx_sorted[1])
        second_max_idx = int(idx_sorted[-2])

        vals_second_min = similarity_matrix[:, second_min_idx]
        vals_second_max = similarity_matrix[:, second_max_idx]

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        lo2 = float(min(vals_second_min.min(), vals_second_max.min()))
        hi2 = float(max(vals_second_min.max(), vals_second_max.max()))
        edges2 = np.linspace(lo2, hi2, bins + 1)
        ax2.hist(vals_second_min, bins=edges2, alpha=0.6, label=f"Second min concept",
                 color=PALETTE[3], edgecolor='black', linewidth=1.0)
        ax2.hist(vals_second_max, bins=edges2, alpha=0.6, label=f"Second max concept",
                 color=PALETTE[4], edgecolor='black', linewidth=1.0)
        ax2.set_xlabel("Cosine similarity", fontsize=20)
        ax2.set_ylabel("Count", fontsize=20)
        ax2.set_title("Similarity: second-lowest vs second-highest avg concept", fontsize=20)
        ax2.legend()
        fig2.tight_layout()
        out_path2 = f"./plot/concepts_second_minmax_similarity_distribution_min{second_min_idx}_max{second_max_idx}.png"
        fig2.savefig(out_path2, dpi=200, bbox_inches="tight")
        plt.close(fig2)

    # Third-lowest and third-highest concepts
    if similarity_matrix.shape[1] >= 3:
        idx_sorted = np.argsort(col_means)
        third_min_idx = int(idx_sorted[2])
        third_max_idx = int(idx_sorted[-3])

        vals_third_min = similarity_matrix[:, third_min_idx]
        vals_third_max = similarity_matrix[:, third_max_idx]

        fig3, ax3 = plt.subplots(figsize=(10, 6))
        lo3 = float(min(vals_third_min.min(), vals_third_max.min()))
        hi3 = float(max(vals_third_min.max(), vals_third_max.max()))
        edges3 = np.linspace(lo3, hi3, bins + 1)
        ax3.hist(vals_third_min, bins=edges3, alpha=0.6, label=f"Min Concept",
                 color=PALETTE[5], edgecolor='black', linewidth=1.0)
        ax3.hist(vals_third_max, bins=edges3, alpha=0.6, label=f"Max Concept",
                 color=PALETTE[2], edgecolor='black', linewidth=1.0)
        ax3.set_xlabel("Cosine similarity", fontsize=20)
        ax3.set_ylabel("Count", fontsize=20)
        ax3.set_title("Similarity: third-lowest vs third-highest avg concept", fontsize=20)
        ax3.legend()
        fig3.tight_layout()
        out_path3 = f"./plot/concepts_third_minmax_similarity_distribution_min{third_min_idx}_max{third_max_idx}.png"
        fig3.savefig(out_path3, dpi=200, bbox_inches="tight")
        plt.close(fig3)

    # Fourth-lowest and fourth-highest concepts
    if similarity_matrix.shape[1] >= 4:
        idx_sorted = np.argsort(col_means)
        fourth_min_idx = int(idx_sorted[3])
        fourth_max_idx = int(idx_sorted[-4])

        vals_fourth_min = similarity_matrix[:, fourth_min_idx]
        vals_fourth_max = similarity_matrix[:, fourth_max_idx]

        fig4, ax4 = plt.subplots(figsize=(10, 6))
        lo4 = float(min(vals_fourth_min.min(), vals_fourth_max.min()))
        hi4 = float(max(vals_fourth_min.max(), vals_fourth_max.max()))
        edges4 = np.linspace(lo4, hi4, bins + 1)
        ax4.hist(vals_fourth_min, bins=edges4, alpha=0.6, label=f"Fourth min concept",
                 color=PALETTE[0], edgecolor='black', linewidth=1.0)
        ax4.hist(vals_fourth_max, bins=edges4, alpha=0.6, label=f"Fourth max concept",
                 color=PALETTE[1], edgecolor='black', linewidth=1.0)
        ax4.set_xlabel("Cosine similarity", fontsize=20)
        ax4.set_ylabel("Count", fontsize=20)
        ax4.set_title("Similarity: fourth-lowest vs fourth-highest avg concept", fontsize=20)
        ax4.legend()
        fig4.tight_layout()
        out_path4 = f"./plot/concepts_fourth_minmax_similarity_distribution_min{fourth_min_idx}_max{fourth_max_idx}.png"
        fig4.savefig(out_path4, dpi=200, bbox_inches="tight")
        plt.close(fig4)





gcn_png, gcn_pdf = plot_grouped("GCN", GCN_mean, GCN_std, "./ablation_gcn")
gin_png, gin_pdf = plot_grouped("GIN", GIN_mean, GIN_std, "./ablation_gin")




plot_similarity()

