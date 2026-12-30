"""Draw the README figures from the confusion matrices in results/logs/."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figures"
NAMES = ["single", "double", "jaw", "rest"]
# rows = true class, columns = predicted
LOSO = np.array([[116, 10, 2, 4], [5, 58, 0, 16], [1, 0, 70, 15], [9, 12, 7, 528]])
EVENTS = np.array([[14, 0, 0], [2, 13, 0], [0, 0, 15]])


def draw(ax, m, title):
    share = m / m.sum(1, keepdims=True)
    ax.imshow(share, cmap="Oranges", vmin=0, vmax=1.7)
    n = NAMES[:len(m)]
    ax.set_xticks(range(len(n)), n); ax.set_yticks(range(len(n)), n)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, loc="left", fontsize=11)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)


fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.8))
draw(ax[0], LOSO, "Leave-one-subject-out, 853 windows")
draw(ax[1], EVENTS, "Separate test recording, 44 events")
fig.tight_layout(); fig.savefig(OUT / "eeg_confusion.png", dpi=160)
print(f"LOSO overall {LOSO.trace()/LOSO.sum():.1%}, gestures {LOSO[:3,:3].trace()/LOSO[:3].sum():.1%}, events {EVENTS.trace()/EVENTS.sum():.1%}")
