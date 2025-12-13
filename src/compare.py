
# src/compare.py
# After running the other scripts, paste your observed TEST accuracies here:
import matplotlib.pyplot as plt

# Example placeholders — replace with your actual test accuracies printed by the runs
results = {
    "NB_scratch_test_acc": 0.98,     # <-- replace
    "LinearSVC_test_acc": 0.99,      # <-- replace
    "RandomForest_test_acc": 0.97    # <-- replace
}

names = list(results.keys())
vals = [results[k] for k in names]
fig, ax = plt.subplots(figsize=(6,3))
ax.bar(names, vals)
ax.set_ylim(0.9, 1.0)
ax.set_ylabel("Accuracy")
ax.set_title("Model Comparison (Test)")
plt.xticks(rotation=15)
fig.tight_layout()
fig.savefig("../reports/figures/model_comparison.png", dpi=200)
plt.close(fig)
print("Saved ../reports/figures/model_comparison.png")
