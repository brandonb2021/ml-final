
# src/eda.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    path = Path("../data/raw/sms_spam.tsv")
    if not path.exists():
        print(f"Missing dataset at {path}. Place a CSV with columns label,text.")
        return

    df = pd.read_csv(path, sep="\t", encoding="utf-8", names=["label", "text"])
    df.columns = [c.strip().lower() for c in df.columns]
    if df.shape[1] == 2 and "label" not in df.columns:
        df.columns = ["label","text"]

    print("Head:")
    print(df.head())
    print("\nCounts:")
    print(df["label"].value_counts())
    print("\nClass ratio:")
    print(df["label"].value_counts(normalize=True).round(3))

    # Length by label plot
    df["length"] = df["text"].astype(str).str.len()
    ax = df.boxplot(column="length", by="label")
    plt.title("Message Length by Class"); plt.suptitle("")
    plt.xlabel("Label"); plt.ylabel("Length")
    plt.tight_layout()
    out = "../reports/figures/eda_length_by_label.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"Saved {out}")

if __name__ == "__main__":
    main()
