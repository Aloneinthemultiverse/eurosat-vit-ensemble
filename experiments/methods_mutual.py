
# ================= 2. DEEP MUTUAL LEARNING =================
# Twins-SVT and CrossViT trained TOGETHER from ImageNet weights; each also matches the other's
# (detached) predictions via KL. Same recipe otherwise (mixup/cutmix, SWA last 5, 15 epochs, lr 4e-5).
LAMBDA, BS, ACC = 1.0, 8, 8          # batch 8 x 8 accumulation = effective 64, same as the baseline
set_seed(TRAIN_SEED)
mt = timm.create_model("twins_svt_base", pretrained=True, num_classes=C.num_classes).to(device)
mc = timm.create_model("crossvit_base_240", pretrained=True, num_classes=C.num_classes).to(device)
ot = AdamW(mt.parameters(), lr=C.lr, weight_decay=C.weight_decay)
oc = AdamW(mc.parameters(), lr=C.lr, weight_decay=C.weight_decay)
st, sc = AveragedModel(mt), AveragedModel(mc)
scaler, crit, mix = torch.amp.GradScaler(), SoftTargetCrossEntropy(), mixer()
loader = train_loader(240, BS)

def kl(student, teacher):
    return F.kl_div(F.log_softmax(student.float(), 1), F.softmax(teacher.detach().float(), 1), reduction="batchmean")

t0 = time.time()
for ep in range(C.epochs):
    mt.train(); mc.train(); ot.zero_grad(); oc.zero_grad()
    for i, (x, y, _) in enumerate(tqdm(loader, desc=f"DML E{ep+1}")):
        x, y = mix(x.to(device), y.to(device))
        with torch.amp.autocast("cuda"):
            a, b = mt(to224(x)), mc(x)
            loss = (crit(a, y) + LAMBDA * kl(a, b) + crit(b, y) + LAMBDA * kl(b, a)) / ACC
        scaler.scale(loss).backward()
        if (i + 1) % ACC == 0:
            scaler.step(ot); scaler.step(oc); scaler.update(); ot.zero_grad(); oc.zero_grad()
    if ep >= C.epochs - 5:
        st.update_parameters(mt); sc.update_parameters(mc)
train_min = (time.time() - t0) / 60
mt, mc = st.module.eval(), sc.module.eval()
lt, y = eval_logits(lambda x: mt(to224(x)), 240)
lc, _ = eval_logits(lambda x: mc(x), 240)
res = {"method": "deep mutual learning", "lambda": LAMBDA, "n_val": int(len(y)), "val_counts": np.bincount(y).tolist(),
       "acc_twins_dml": acc(lt, y), "acc_cross_dml": acc(lc, y),
       "acc_avg_ensemble_dml": acc(avg_ens(lt, lc), y), "train_min": train_min}
np.savez_compressed("/kaggle/working/dml_logits.npz", twins=lt, cross=lc, labels=y)
json.dump(res, open("/kaggle/working/dml_summary.json", "w"), indent=2)
print(json.dumps(res, indent=2))
