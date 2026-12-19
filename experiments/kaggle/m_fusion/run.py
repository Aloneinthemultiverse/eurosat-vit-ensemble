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

# ================= 1. CROSS-ATTENTION FEATURE FUSION =================
# Frozen seed-42 backbones (from the eurosat-ensemble-seed42 run); only a small fusion module is trained,
# on TRAINING images only. Compared against plain probability averaging of the same two checkpoints.
twins = load_backbone("twins_svt_base", "seed42_twins.pth")
cross = load_backbone("crossvit_base_240", "seed42_cross.pth")
for p in list(twins.parameters()) + list(cross.parameters()):
    p.requires_grad = False

def as_tokens(f):
    if isinstance(f, (list, tuple)): return [as_tokens(t)[0] for t in f]
    if f.ndim == 4: f = f.flatten(2).transpose(1, 2)
    if f.ndim == 2: f = f[:, None]
    return [f]

@torch.no_grad()
def feats(x240):
    with torch.amp.autocast("cuda"):
        a = as_tokens(twins.forward_features(to224(x240)))
        b = as_tokens(cross.forward_features(x240))
    return [t.float() for t in a], [t.float() for t in b]

fa, fb = feats(torch.zeros(2, 3, 240, 240, device=device))
print("twins tokens", [tuple(t.shape) for t in fa], "| crossvit tokens", [tuple(t.shape) for t in fb])

class XBlock(nn.Module):
    def __init__(s, d, h=8):
        super().__init__()
        s.na, s.nb = nn.LayerNorm(d), nn.LayerNorm(d)
        s.ab = nn.MultiheadAttention(d, h, batch_first=True, dropout=0.1)
        s.ba = nn.MultiheadAttention(d, h, batch_first=True, dropout=0.1)
        s.ma = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * d, d))
        s.mb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * d, d))
    def forward(s, A, B):
        a, b = s.na(A), s.nb(B)
        A = A + s.ab(a, b, b, need_weights=False)[0]   # Twins tokens attend to CrossViT tokens
        B = B + s.ba(b, a, a, need_weights=False)[0]   # CrossViT tokens attend to Twins tokens
        return A + s.ma(A), B + s.mb(B)

class Fusion(nn.Module):
    def __init__(s, da, db, d=256, L=2):
        super().__init__()
        s.pa = nn.ModuleList(nn.Sequential(nn.Linear(k, d), nn.LayerNorm(d)) for k in da)
        s.pb = nn.ModuleList(nn.Sequential(nn.Linear(k, d), nn.LayerNorm(d)) for k in db)
        s.blocks = nn.ModuleList(XBlock(d) for _ in range(L))
        s.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.2), nn.Linear(2 * d, C.num_classes))
    def forward(s, fa, fb):
        A = torch.cat([p(t) for p, t in zip(s.pa, fa)], 1)
        B = torch.cat([p(t) for p, t in zip(s.pb, fb)], 1)
        for blk in s.blocks: A, B = blk(A, B)
        return s.head(torch.cat([A.mean(1), B.mean(1)], 1))

fuse = Fusion([t.shape[-1] for t in fa], [t.shape[-1] for t in fb]).to(device)
FUSE_EPOCHS, BS = 5, 32
loader = train_loader(240, BS)
opt = AdamW(fuse.parameters(), lr=1e-4, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=FUSE_EPOCHS * len(loader), pct_start=0.1)
crit, mix = SoftTargetCrossEntropy(), mixer()
t0 = time.time()
for ep in range(FUSE_EPOCHS):
    fuse.train()
    for x, y, _ in tqdm(loader, desc=f"fusion E{ep+1}"):
        x, y = mix(x.to(device), y.to(device))
        a, b = feats(x)
        loss = crit(fuse(a, b), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
fuse_min = (time.time() - t0) / 60
fuse.eval()

lt, y = eval_logits(lambda x: twins(to224(x)), 240)
lc, _ = eval_logits(lambda x: cross(x), 240)
lf, _ = eval_logits(lambda x: fuse(*feats(x)), 240)
res = {"method": "cross-attention fusion", "n_val": int(len(y)), "val_counts": np.bincount(y).tolist(),
       "acc_twins": acc(lt, y), "acc_cross": acc(lc, y), "acc_avg_ensemble": acc(avg_ens(lt, lc), y),
       "acc_fusion": acc(lf, y), "fusion_train_min": fuse_min,
       "fusion_params_M": sum(p.numel() for p in fuse.parameters()) / 1e6}
np.savez_compressed("/kaggle/working/fusion_logits.npz", fusion=lf, twins=lt, cross=lc, labels=y)
torch.save(fuse.state_dict(), "/kaggle/working/fusion_head.pth")
json.dump(res, open("/kaggle/working/fusion_summary.json", "w"), indent=2)
print(json.dumps(res, indent=2))
