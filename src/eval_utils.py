
# src/eval_utils.py
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt

def summarize(y_true, y_pred, title=""):
    acc = accuracy_score(y_true, y_pred)
    p,r,f,_ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    print(f"{title}  Acc={acc:.4f}  P={p:.4f}  R={r:.4f}  F1={f:.4f}")
    return {"accuracy":acc, "precision":p, "recall":r, "f1":f}

def plot_confmat(y_true, y_pred, labels=("ham","spam"), outpath=None, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(cm)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i,j], ha="center", va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout()
    if outpath: fig.savefig(outpath, dpi=200)
    plt.close(fig)
