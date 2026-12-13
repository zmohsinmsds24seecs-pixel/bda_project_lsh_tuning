import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def scatter_pred_vs_actual(rows, path, title="Predicted vs measured recall"):
    x = [r["pred_recall"] for r in rows]
    y = [r["recall"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(x, y)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted recall"); ax.set_ylabel("Measured recall")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
