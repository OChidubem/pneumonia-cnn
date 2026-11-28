"""
CSCI 441/541 Research Assignment
Pneumonia detection from pediatric chest X-rays with a convolutional neural network.

Dataset : PneumoniaMNIST (MedMNIST v2), 128x128 grayscale, derived from
          Kermany et al. (2018) "Labeled Optical Coherence Tomography (OCT)
          and Chest X-Ray Images for Classification" (Mendeley Data / Kaggle).
Task    : Binary image classification  (0 = Normal, 1 = Pneumonia)
Author  : Chidubem Okoye
"""
import json, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T

# ------------------------------------------------------------------ setup
p = argparse.ArgumentParser()
p.add_argument("--data", default="data/pneumoniamnist_128.npz")
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--max_batches", type=int, default=0, help="debug: limit batches/epoch")
args = p.parse_args()

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(max(1, torch.get_num_threads()))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | threads: {torch.get_num_threads()}")

# ------------------------------------------------------------------ data
npz = np.load(args.data)
Xtr, ytr = npz["train_images"], npz["train_labels"].ravel()
Xva, yva = npz["val_images"],   npz["val_labels"].ravel()
Xte, yte = npz["test_images"],  npz["test_labels"].ravel()
for name, X, y in [("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)]:
    print(f"{name:5s}: {X.shape}  normal={int((y==0).sum())}  pneumonia={int((y==1).sum())}")

MEAN, STD = Xtr.mean() / 255.0, Xtr.std() / 255.0

train_tf = T.Compose([
    T.ToImage(), T.ToDtype(torch.float32, scale=True),
    T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.Normalize([MEAN], [STD]),
])
eval_tf = T.Compose([
    T.ToImage(), T.ToDtype(torch.float32, scale=True),
    T.Normalize([MEAN], [STD]),
])

class XRay(Dataset):
    def __init__(self, X, y, tf): self.X, self.y, self.tf = X, y, tf
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        img = self.tf(self.X[i][..., None])          # HxWx1 -> 1xHxW tensor
        return img, int(self.y[i])

train_dl = DataLoader(XRay(Xtr, ytr, train_tf), batch_size=args.bs, shuffle=True, num_workers=0)
val_dl   = DataLoader(XRay(Xva, yva, eval_tf),  batch_size=256, shuffle=False)
test_dl  = DataLoader(XRay(Xte, yte, eval_tf),  batch_size=256, shuffle=False)

# ------------------------------------------------------------------ model
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

class PneumoniaCNN(nn.Module):
    """4 convolutional blocks -> global average pooling -> dropout -> linear."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.stem = nn.Sequential(                    # 1x128x128 -> 16x64x64
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            block(16, 32),    # -> 32x32x32
            block(32, 64),    # -> 64x16x16
            block(64, 128),   # -> 128x8x8
            block(128, 256),  # -> 256x4x4
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4), nn.Linear(256, n_classes))
    def forward(self, x):
        return self.head(self.features(self.stem(x)))

model = PneumoniaCNN().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(model)
print(f"Trainable parameters: {n_params:,}")

# Class imbalance (~74% pneumonia in train): weight the loss inversely to class frequency
counts = np.bincount(ytr)
class_w = torch.tensor(len(ytr) / (2 * counts), dtype=torch.float32, device=device)
print(f"Class weights (normal, pneumonia): {class_w.tolist()}")
criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
steps = args.epochs * (args.max_batches or len(train_dl))
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.2)

# ------------------------------------------------------------------ helpers
@torch.no_grad()
def predict(dl):
    """Returns (logits, P(pneumonia), labels) for a whole loader."""
    model.eval(); logits, ys = [], []
    for x, y in dl:
        logits.append(model(x.to(device)).cpu()); ys.append(y)
    logits, ys = torch.cat(logits), torch.cat(ys)
    return logits, F.softmax(logits, 1)[:, 1].numpy(), ys.numpy()

def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)

# ------------------------------------------------------------------ train
history, best_auc = [], -1
for ep in range(1, args.epochs + 1):
    model.train(); t0 = time.time(); tl, tc, tn = 0.0, 0, 0
    for b, (x, y) in enumerate(train_dl):
        if args.max_batches and b >= args.max_batches: break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x); loss = criterion(out, y)
        loss.backward(); optimizer.step(); scheduler.step()
        tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
    # validation
    lv, pv, yv = predict(val_dl)
    vloss = F.cross_entropy(lv, torch.tensor(yv), weight=class_w.cpu()).item()
    vacc = ((pv >= 0.5) == yv).mean(); vauc = auc(yv, pv)
    rec = dict(epoch=ep, train_loss=tl/tn, train_acc=tc/tn, val_loss=vloss, val_acc=float(vacc),
               val_auc=float(vauc), lr=scheduler.get_last_lr()[0], sec=time.time()-t0)
    history.append(rec)
    flag = ""
    if vauc > best_auc:
        best_auc = vauc; torch.save(model.state_dict(), "best_model.pt"); flag = "  <- best (saved)"
    print(f"Epoch {ep:2d}/{args.epochs} | train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | "
          f"val loss {vloss:.4f} acc {vacc:.4f} AUC {vauc:.4f} | {rec['sec']:.0f}s{flag}", flush=True)

json.dump(history, open("history.json", "w"), indent=2)
print(f"Best validation AUC: {best_auc:.4f}")
