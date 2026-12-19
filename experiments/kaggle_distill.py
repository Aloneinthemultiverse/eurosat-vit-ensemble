# =======================================================
# EuroSAT Twins-SVT + CrossViT ensemble — reproducible run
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
    data_dir = "/kaggle/input/eurosat-dataset/EuroSAT"
    save_dir = "/kaggle/working"
    num_classes = 10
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
    hits = [r for r, ds, _ in os.walk("/kaggle/input") if os.path.basename(r) == "EuroSAT" and "Forest" in ds]
    assert hits, "EuroSAT folder not found under /kaggle/input"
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
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.files.append(os.path.join(root_dir, c, f))
                    self.labels.append(i)
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.files[idx]), cv2.COLOR_BGR2RGB)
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


# ---- shared helpers for fusion / mutual learning / distillation (appended after the base prelude) ----
import torch.nn as nn, torch.nn.functional as F

def find_ckpt(fname):
    hits = [os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input") for f in fs if f == fname]
    assert hits, f"{fname} not found under /kaggle/input"
    return hits[0]

def load_backbone(name, fname):
    m = timm.create_model(name, pretrained=False, num_classes=C.num_classes)
    m.load_state_dict(torch.load(find_ckpt(fname), map_location="cpu"))
    return m.to(device).eval()

def val_loader(size, bs=32):
    return DataLoader(Subset(EuroSATDataset(C.data_dir, val_aug(size)), val_idx),
                      batch_size=bs, shuffle=False, num_workers=C.num_workers)

def train_loader(size, bs):
    set_seed(TRAIN_SEED)
    return DataLoader(Subset(EuroSATDataset(C.data_dir, train_aug(size)), train_idx),
                      batch_size=bs, shuffle=True, num_workers=C.num_workers, drop_last=True)

@torch.no_grad()
def eval_logits(fn, size):
    L, Y = [], []
    for x, y, _ in val_loader(size):
        with torch.amp.autocast("cuda"):
            L.append(fn(x.to(device)).float().cpu().numpy())
        Y.append(y.numpy())
    return np.vstack(L), np.hstack(Y)

def to224(x):
    return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

def mixer():
    return Mixup(mixup_alpha=C.mixup_alpha, cutmix_alpha=C.cutmix_alpha,
                 label_smoothing=C.label_smoothing, num_classes=C.num_classes)

def np_softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def acc(l, y): return float((l.argmax(1) == y).mean())
def avg_ens(la, lb): return np_softmax(la) + np_softmax(lb)

# ================= 3. ENSEMBLE DISTILLATION INTO ONE SMALL MODEL =================
# Teacher = frozen seed-42 Twins-SVT + CrossViT ensemble. Student = twins_svt_small, trained
# (a) alone with the same recipe and (b) with distillation from the ensemble, for a fair comparison.
STUDENT, T, ALPHA = "twins_svt_small", 2.0, 0.5
twins = load_backbone("twins_svt_base", "seed42_twins.pth")
cross = load_backbone("crossvit_base_240", "seed42_cross.pth")

@torch.no_grad()
def teacher_probs(x240, temp):
    with torch.amp.autocast("cuda"):
        a, b = twins(to224(x240)).float(), cross(x240).float()
    return (F.softmax(a / temp, 1) + F.softmax(b / temp, 1)) / 2

def train_student(kd):
    set_seed(TRAIN_SEED)
    s = timm.create_model(STUDENT, pretrained=True, num_classes=C.num_classes).to(device)
    opt = AdamW(s.parameters(), lr=C.lr, weight_decay=C.weight_decay)
    swa, scaler, crit, mix = AveragedModel(s), torch.amp.GradScaler(), SoftTargetCrossEntropy(), mixer()
    loader = train_loader(240, C.batch_size)
    t0 = time.time()
    for ep in range(C.epochs):
        s.train(); opt.zero_grad()
        for i, (x, y, _) in enumerate(tqdm(loader, desc=f"{'KD' if kd else 'alone'} E{ep+1}")):
            x, y = mix(x.to(device), y.to(device))
            with torch.amp.autocast("cuda"):
                out = s(to224(x))
                loss = crit(out, y)
            if kd:
                pt = teacher_probs(x, T)
                kd_loss = F.kl_div(F.log_softmax(out.float() / T, 1), pt, reduction="batchmean") * T * T
                loss = (1 - ALPHA) * loss + ALPHA * kd_loss
            scaler.scale(loss / C.accum_iter).backward()
            if (i + 1) % C.accum_iter == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
        if ep >= C.epochs - 5:
            swa.update_parameters(s)
    return swa.module.eval(), (time.time() - t0) / 60

@torch.no_grad()
def ms_per_img(fn):
    x = torch.randn(32, 3, 240, 240, device=device)
    with torch.amp.autocast("cuda"):
        for _ in range(5): fn(x)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20): fn(x)
        torch.cuda.synchronize()
    return (time.time() - t0) / (20 * 32) * 1000

lt, y = eval_logits(lambda x: twins(to224(x)), 240)
lc, _ = eval_logits(lambda x: cross(x), 240)
res = {"method": "ensemble distillation", "student": STUDENT, "T": T, "alpha": ALPHA, "n_val": int(len(y)),
       "val_counts": np.bincount(y).tolist(), "acc_teacher_ensemble": acc(avg_ens(lt, lc), y),
       "ms_teacher_ensemble": ms_per_img(lambda x: (twins(to224(x)), cross(x)))}
for kd in [False, True]:
    s, tmin = train_student(kd)
    ls, _ = eval_logits(lambda x: s(to224(x)), 240)
    tag = "kd" if kd else "alone"
    res[f"acc_student_{tag}"] = acc(ls, y); res[f"train_min_{tag}"] = tmin
    np.savez_compressed(f"/kaggle/working/student_{tag}_logits.npz", logits=ls, labels=y)
    print(tag, res[f"acc_student_{tag}"], flush=True)
res["student_params_M"] = sum(p.numel() for p in s.parameters()) / 1e6
res["ms_student"] = ms_per_img(lambda x: s(to224(x)))
json.dump(res, open("/kaggle/working/distill_summary.json", "w"), indent=2)
print(json.dumps(res, indent=2))
