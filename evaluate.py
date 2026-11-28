"""
Evaluate the trained CNN on the held-out (unseen) test set and produce figures.
Outputs: test_metrics.json, test_log.txt (stdout), and figures in figs/.
"""
import json, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms.v2 as T
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, accuracy_score, precision_score, recall_score, f1_score)

os.makedirs("figs", exist_ok=True)
torch.manual_seed(0)
CLASSES = ["Normal", "Pneumonia"]

# ---- same architecture as train.py
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))
class PneumoniaCNN(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.features = nn.Sequential(block(16, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes))
    def forward(self, x): return self.head(self.features(self.stem(x)))

npz = np.load("data/pneumoniamnist_128.npz")
Xtr = npz["train_images"]
Xva, yva = npz["val_images"], npz["val_labels"].ravel()
Xte, yte = npz["test_images"], npz["test_labels"].ravel()
MEAN, STD = Xtr.mean() / 255.0, Xtr.std() / 255.0
tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize([MEAN], [STD])])
to_tensor = lambda X: torch.stack([tf(x[..., None]) for x in X])

model = PneumoniaCNN(); model.load_state_dict(torch.load("best_model.pt")); model.eval()

@torch.no_grad()
def probs(X):
    return torch.cat([F.softmax(model(to_tensor(X[i:i+256])), 1)[:, 1] for i in range(0, len(X), 256)]).numpy()

p_val, p_test = probs(Xva), probs(Xte)

def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    return dict(threshold=float(thr), accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat),
                recall_sensitivity=recall_score(y, yhat), specificity=tn / (tn + fp), f1=f1_score(y, yhat),
                auc=roc_auc_score(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

# Threshold 0.5 (default) and a threshold tuned on the VALIDATION set (Youden's J), never on test
fpr_v, tpr_v, thr_v = roc_curve(yva, p_val)
thr_tuned = float(thr_v[np.argmax(tpr_v - fpr_v)])
m50, mtuned = metrics(yte, p_test, 0.5), metrics(yte, p_test, thr_tuned)
print("=== TEST SET (624 unseen images) — threshold 0.50 ===")
print(classification_report(yte, (p_test >= 0.5).astype(int), target_names=CLASSES, digits=4))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in m50.items()})
print(f"\n=== TEST SET — validation-tuned threshold {thr_tuned:.3f} ===")
print(classification_report(yte, (p_test >= thr_tuned).astype(int), target_names=CLASSES, digits=4))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in mtuned.items()})
json.dump({"thr_0.5": m50, "thr_val_tuned": mtuned}, open("test_metrics.json", "w"), indent=2)

# ---- Figure 1: dataset samples
fig, ax = plt.subplots(2, 5, figsize=(10, 4.4))
rng = np.random.default_rng(1)
for r, c in enumerate([0, 1]):
    idx = rng.choice(np.where(npz["train_labels"].ravel() == c)[0], 5, replace=False)
    for j, i in enumerate(idx):
        ax[r, j].imshow(Xtr[i], cmap="gray"); ax[r, j].axis("off")
        ax[r, j].set_title(CLASSES[c], fontsize=9)
plt.suptitle("Sample training images (128×128 grayscale)", fontsize=11); plt.tight_layout()
plt.savefig("figs/samples.png", dpi=160); plt.close()

# ---- Figure 2: training curves
h = json.load(open("history.json")); ep = [r["epoch"] for r in h]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].plot(ep, [r["train_loss"] for r in h], "o-", label="train"); ax[0].plot(ep, [r["val_loss"] for r in h], "s-", label="validation")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(ep, [r["train_acc"] for r in h], "o-", label="train"); ax[1].plot(ep, [r["val_acc"] for r in h], "s-", label="validation")
ax[1].set_title("Accuracy"); ax[1].legend()
ax[2].plot(ep, [r["val_auc"] for r in h], "s-", color="C2"); ax[2].set_title("Validation ROC-AUC")
best = int(np.argmax([r["val_auc"] for r in h]))
ax[2].axvline(ep[best], ls="--", color="gray"); ax[2].text(ep[best], min(r["val_auc"] for r in h), f" best: epoch {ep[best]}", fontsize=8)
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/curves.png", dpi=160); plt.close()

# ---- Figure 3: confusion matrices
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, m, t in [(ax[0], m50, "threshold 0.50"), (ax[1], mtuned, f"val-tuned threshold {thr_tuned:.2f}")]:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max()/2 else "black")
    a.set_xticks([0, 1], CLASSES); a.set_yticks([0, 1], CLASSES)
    a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.set_title(f"Test set, {t}", fontsize=10)
plt.tight_layout(); plt.savefig("figs/confusion.png", dpi=160); plt.close()

# ---- Figure 4: ROC curve
fpr, tpr, _ = roc_curve(yte, p_test)
plt.figure(figsize=(4.6, 4.2)); plt.plot(fpr, tpr, lw=2, label=f"CNN (AUC = {m50['auc']:.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray", label="chance"); plt.xlabel("False positive rate (1 − specificity)")
plt.ylabel("True positive rate (sensitivity)"); plt.title("ROC curve on unseen test set"); plt.legend(loc="lower right"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figs/roc.png", dpi=160); plt.close()

# ---- Grad-CAM on the last conv block
acts, grads = {}, {}
layer = model.features[3][3]   # last Conv2d
layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
def gradcam(img):
    x = tf(img[..., None])[None].requires_grad_(True)
    out = model(x); cls = out.argmax(1).item()
    model.zero_grad(); out[0, cls].backward()
    w = grads["g"].mean((2, 3), keepdim=True); cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=img.shape, mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

# ---- Figure 5: individual predictions on unseen test images (+ Grad-CAM)
rng = np.random.default_rng(7)
yhat = (p_test >= 0.5).astype(int)
pick = []
for cond, k in [((yte == 0) & (yhat == 0), 2), ((yte == 1) & (yhat == 1), 2),   # correct normals / pneumonias
                ((yte == 0) & (yhat == 1), 1), ((yte == 1) & (yhat == 0), 1)]:  # one false positive, one false negative
    idx = np.where(cond)[0]
    if len(idx): pick += list(rng.choice(idx, min(k, len(idx)), replace=False))
fig, ax = plt.subplots(2, len(pick), figsize=(2.2 * len(pick), 5))
rows = []
for j, i in enumerate(pick):
    ok = yte[i] == yhat[i]
    ax[0, j].imshow(Xte[i], cmap="gray"); ax[0, j].axis("off")
    ax[0, j].set_title(f"#{i}  true: {CLASSES[yte[i]]}\npred: {CLASSES[yhat[i]]}\nP(pneu)={p_test[i]:.3f}",
                       fontsize=8, color="green" if ok else "red")
    ax[1, j].imshow(Xte[i], cmap="gray"); ax[1, j].imshow(gradcam(Xte[i]), cmap="jet", alpha=.4); ax[1, j].axis("off")
    rows.append(dict(index=int(i), true=CLASSES[yte[i]], pred=CLASSES[yhat[i]], p_pneumonia=float(p_test[i]), correct=bool(ok)))
ax[1, 0].set_title("Grad-CAM", fontsize=8, loc="left")
plt.tight_layout(); plt.savefig("figs/predictions.png", dpi=160); plt.close()
json.dump(rows, open("sample_predictions.json", "w"), indent=2)
print("\n=== Individual predictions on unseen test images ===")
for r in rows: print(r)

# ---- probability histogram
plt.figure(figsize=(5.5, 3.4))
plt.hist(p_test[yte == 0], bins=30, alpha=.6, label="actual Normal"); plt.hist(p_test[yte == 1], bins=30, alpha=.6, label="actual Pneumonia")
plt.axvline(0.5, ls="--", color="k", lw=1); plt.axvline(thr_tuned, ls=":", color="r", lw=1.2, label=f"val-tuned thr {thr_tuned:.2f}")
plt.xlabel("Predicted P(pneumonia)"); plt.ylabel("test images"); plt.legend(fontsize=8); plt.title("Output distribution on test set", fontsize=10)
plt.tight_layout(); plt.savefig("figs/prob_hist.png", dpi=160); plt.close()
print("Figures written to figs/")
