# Run locally after downloading seed*_summary.json (+ npz) into this folder:
#   python analyze.py
# Prints mean ± std across seeds, the error-overlap table, and writes
# ../paper/figures/confusion_matrix.pdf for the paper.
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(here, "seed*_summary.json")))]
if not runs:
    raise SystemExit("No seed*_summary.json files found next to analyze.py")

def ms(key, scale=100):
    v = np.array([r[key] for r in runs]) * scale
    return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"

print(f"Seeds: {[r['train_seed'] for r in runs]}  (n_val = {runs[0]['n_val']})\n")
print("Accuracy (%)      Twins", ms("acc_twins"), "| CrossViT", ms("acc_cross"), "| Ensemble", ms("acc_ensemble"))
print("Macro F1          Twins", ms("macroF1_twins", 1), "| CrossViT", ms("macroF1_cross", 1), "| Ensemble", ms("macroF1_ensemble", 1))
print("\nError overlap per seed:")
print("seed  twins  cross  only_twins  only_cross  both  ensemble  fixed_by_ensemble")
for r in runs:
    print(f"{r['train_seed']:>4}  {r['errors_twins']:>5}  {r['errors_cross']:>5}  {r['errors_only_twins']:>10}  "
          f"{r['errors_only_cross']:>10}  {r['errors_both']:>4}  {r['errors_ensemble']:>8}  {r['fixed_by_ensemble']:>17}")
print("\nInference ms/img  Twins", ms("ms_per_image_twins", 1), "| CrossViT", ms("ms_per_image_cross", 1))
print("Train minutes     Twins", ms("train_minutes_twins", 1), "| CrossViT", ms("train_minutes_cross", 1))

# Confusion matrix figure from the seed-42 run (or first run available)
r = next((x for x in runs if x["train_seed"] == 42), runs[0])
cm = np.array(r["confusion_ensemble"])
names = ["AnnualCrop", "Forest", "HerbVeg", "Highway", "Industrial",
         "Pasture", "PermCrop", "Residential", "River", "SeaLake"]
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7); ax.set_yticklabels(names, fontsize=7)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.tight_layout()
out = os.path.join(here, "..", "paper", "figures", "confusion_matrix.pdf")
fig.savefig(out, bbox_inches="tight")
print("\nSaved", os.path.abspath(out))
