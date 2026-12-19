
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
