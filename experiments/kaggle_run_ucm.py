# =======================================================
# UC Merced (21 classes) Twins-SVT + CrossViT ensemble — reproducible run
# Paste into ONE Kaggle cell (GPU on, dataset: eurosat-dataset).
# Same recipe & same 80/20 split as Notebook 1; only TRAIN_SEED changes.
# Run once per seed: TRAIN_SEED = 42, then 1, then 2 (separate sessions).
# Outputs in /kaggle/working:
#   seed{S}_twins.npz, seed{S}_cross.npz   (logits + labels + file paths)
#   seed{S}_summary.json                   (accuracies, overlap, timing)
# =======================================================
TRAIN_SEED = 42          # <- change to 1, then 2 for the extra runs
SPLIT_SEED = 42          # keep fixed: identical 80/20 split to Notebook 1

import os, json, time, random
import cv2, numpy as np, torch, timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel
from timm.data.mixup import Mixup
from timm.loss import SoftTargetCrossEntropy
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

class C:
    data_dir = "/kaggle/input/uc-merced-land-use-dataset/UCMerced_LandUse/Images"
    save_dir = "/kaggle/working"
    num_classes = 21
    epochs = 15
    batch_size = 16
    accum_iter = 4
    lr = 4e-5
    weight_decay = 1e-4
    mixup_alpha = 0.8
    cutmix_alpha = 1.0
    label_smoothing = 0.1
    num_workers = 4
    split = 0.80

if not os.path.isdir(C.data_dir):   # Kaggle mount path varies; find the RGB "EuroSAT" folder
    hits = [r for r, ds, _ in os.walk("/kaggle/input") if "agricultural" in ds and len(ds) == 21]
    assert hits, "UC Merced Images folder not found under /kaggle/input"
    C.data_dir = hits[0]
if os.path.exists(os.path.join(C.data_dir, "2750")):
    C.data_dir = os.path.join(C.data_dir, "2750")
print("Data dir:", C.data_dir)
device = torch.device("cuda")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EuroSATDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.files, self.labels = [], []
        classes = sorted(d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)))
        self.classes = classes
        for i, c in enumerate(classes):
            for f in os.listdir(os.path.join(root_dir, c)):   # same order as Notebook 1 -> same split
                if f.lower().endswith((".jpg", ".png", ".jpeg", ".tif", ".tiff")):
                    self.files.append(os.path.join(root_dir, c, f))
                    self.labels.append(i)
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.files[idx], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.transform: img = self.transform(image=img)["image"]
        return img, self.labels[idx], idx

def train_aug(size):
    return A.Compose([A.Resize(size, size), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                      A.Rotate(limit=180, p=0.5), A.RandomBrightnessContrast(p=0.2),
                      A.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)), ToTensorV2()])
def val_aug(size):
    return A.Compose([A.Resize(size, size),
                      A.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)), ToTensorV2()])

# ---------- fixed 80/20 split ----------
full = EuroSATDataset(C.data_dir)
idx = list(range(len(full)))
random.Random(SPLIT_SEED).shuffle(idx)
cut = int(C.split * len(idx))
train_idx, val_idx = idx[:cut], idx[cut:]
assert not set(train_idx) & set(val_idx), "train/val overlap!"
print(f"Train {len(train_idx)} | Val {len(val_idx)} | val class counts {np.bincount([full.labels[i] for i in val_idx])}")

def train_model(name, size, ckpt):
    set_seed(TRAIN_SEED)
    loader = DataLoader(Subset(EuroSATDataset(C.data_dir, train_aug(size)), train_idx),
                        batch_size=C.batch_size, shuffle=True, num_workers=C.num_workers)
    model = timm.create_model(name, pretrained=True, num_classes=C.num_classes).to(device)
    opt = AdamW(model.parameters(), lr=C.lr, weight_decay=C.weight_decay)
    scaler = torch.amp.GradScaler()
    crit = SoftTargetCrossEntropy()
    swa = AveragedModel(model)
    mix = Mixup(mixup_alpha=C.mixup_alpha, cutmix_alpha=C.cutmix_alpha,
                label_smoothing=C.label_smoothing, num_classes=C.num_classes)
    t0 = time.time()
    for ep in range(C.epochs):
        model.train(); opt.zero_grad()
        for i, (x, y, _) in enumerate(tqdm(loader, desc=f"{name} E{ep+1}")):
            x, y = mix(x.to(device), y.to(device))
            with torch.amp.autocast("cuda"):
                loss = crit(model(x), y) / C.accum_iter
            scaler.scale(loss).backward()
            if (i + 1) % C.accum_iter == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
        if ep >= C.epochs - 5:
            swa.update_parameters(model)
    train_min = (time.time() - t0) / 60
    torch.save(swa.module.state_dict(), os.path.join(C.save_dir, ckpt))
    return swa.module.eval(), train_min

@torch.no_grad()
def predict(model, size):
    loader = DataLoader(Subset(EuroSATDataset(C.data_dir, val_aug(size)), val_idx),
                        batch_size=32, shuffle=False, num_workers=C.num_workers)
    L, Y, I = [], [], []
    torch.cuda.synchronize(); t0 = time.time()
    for x, y, i in loader:
        L.append(model(x.to(device)).float().cpu().numpy()); Y.append(y.numpy()); I.append(i.numpy())
    torch.cuda.synchronize()
    ms_per_img = (time.time() - t0) / len(val_idx) * 1000
    return np.vstack(L), np.hstack(Y), np.hstack(I), ms_per_img

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

results = {}
for key, name, size in [("twins", "twins_svt_base", 224), ("cross", "crossvit_base_240", 240)]:
    model, tmin = train_model(name, size, f"ucm_seed{TRAIN_SEED}_{key}.pth")
    logits, labels, ids, ms = predict(model, size)
    files = np.array([full.files[i] for i in ids])
    np.savez_compressed(os.path.join(C.save_dir, f"ucm_seed{TRAIN_SEED}_{key}.npz"),
                        logits=logits, labels=labels, files=files)
    results[key] = dict(logits=logits, labels=labels, train_min=tmin, ms_per_img=ms)
    del model; torch.cuda.empty_cache()

y = results["twins"]["labels"]
assert np.array_equal(y, results["cross"]["labels"])
pt, pc = softmax(results["twins"]["logits"]), softmax(results["cross"]["logits"])
pred_t, pred_c, pred_e = pt.argmax(1), pc.argmax(1), ((pt + pc) / 2).argmax(1)
wt, wc, we = pred_t != y, pred_c != y, pred_e != y

summary = {
    "train_seed": TRAIN_SEED, "split_seed": SPLIT_SEED, "n_val": int(len(y)),
    "acc_twins": float((~wt).mean()), "acc_cross": float((~wc).mean()), "acc_ensemble": float((~we).mean()),
    "macroF1_twins": float(f1_score(y, pred_t, average="macro")),
    "macroF1_cross": float(f1_score(y, pred_c, average="macro")),
    "macroF1_ensemble": float(f1_score(y, pred_e, average="macro")),
    # error overlap (complementarity evidence)
    "errors_twins": int(wt.sum()), "errors_cross": int(wc.sum()), "errors_ensemble": int(we.sum()),
    "errors_only_twins": int((wt & ~wc).sum()), "errors_only_cross": int((wc & ~wt).sum()),
    "errors_both": int((wt & wc).sum()),
    "fixed_by_ensemble": int(((wt | wc) & ~we).sum()),
    "train_minutes_twins": results["twins"]["train_min"], "train_minutes_cross": results["cross"]["train_min"],
    "ms_per_image_twins": results["twins"]["ms_per_img"], "ms_per_image_cross": results["cross"]["ms_per_img"],
    "confusion_ensemble": confusion_matrix(y, pred_e).tolist(),
    "classes": full.classes,
}
json.dump(summary, open(os.path.join(C.save_dir, f"ucm_seed{TRAIN_SEED}_summary.json"), "w"), indent=2)

print(json.dumps({k: v for k, v in summary.items() if k not in ("confusion_ensemble",)}, indent=2))
print(classification_report(y, pred_e, target_names=full.classes, digits=4))
print("Download from Output tab:", [f for f in os.listdir(C.save_dir) if f.startswith(f"ucm_seed{TRAIN_SEED}")])
