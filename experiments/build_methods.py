# Builds kaggle_fusion.py / kaggle_mutual.py / kaggle_distill.py from the verified base prelude
# (same config, dataset, 80/20 split, augmentations as kaggle_run.py) + shared helpers + method code.
base = open("kaggle_run.py", encoding="utf8").read()
pre = base[:base.index("results = {}")]
common = open("methods_common.py", encoding="utf8").read()
for name in ["fusion", "mutual", "distill"]:
    body = open(f"methods_{name}.py", encoding="utf8").read()
    open(f"kaggle_{name}.py", "w", encoding="utf8").write(pre + common + body)
    print("built", f"kaggle_{name}.py")
