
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
