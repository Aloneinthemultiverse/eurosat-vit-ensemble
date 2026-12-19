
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
