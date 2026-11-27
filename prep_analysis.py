# -*- coding: utf-8 -*-
"""产物后处理：实验7多样性、实验8质量曲线、选做D插值、loss曲线图。
用法：python3 prep_analysis.py <results_dir>（含 baseline/ exp4_sig_matched/ exp4_sig_mismatch/ exp5_D_extra_sigmoid/）
"""
import json, os, sys
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torchvision, torchvision.transforms as T
from torchvision.utils import save_image

res = sys.argv[1] if len(sys.argv) > 1 else "results"
SEED, LATENT, BATCH = 42, 100, 128
dev = "cuda" if torch.cuda.is_available() else "cpu"

def build_G():
    return nn.Sequential(nn.ConvTranspose2d(LATENT,256,7,1,0,bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
        nn.ConvTranspose2d(256,128,4,2,1,bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
        nn.ConvTranspose2d(128,1,4,2,1,bias=False), nn.Tanh())

# ---------- 质量分类器（实验8 第三条曲线）----------
qc = nn.Sequential(nn.Conv2d(1,32,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
                   nn.Conv2d(32,64,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
                   nn.Flatten(), nn.Linear(64*7*7,10))
qc.load_state_dict(torch.load(os.path.join(res, "qc_classifier.pt"), map_location="cpu"))
qc.eval()

def quality_score(img_batch):
    with torch.no_grad():
        x = img_batch.clone()
        x = (x / 255.0 - 0.5) / 0.5  # 分类器按 Normalize((0.5,),(0.5,)) 训练
        p = torch.softmax(qc(x), dim=1)
    return float(p.max(dim=1).values.mean())

def diversity_score(img_batch):
    # 平均成对 L1 距离（生成样本彼此的平均像素差），多样性代理指标
    x = img_batch.view(len(img_batch), -1) / 255.0
    d = torch.cdist(x, x, p=1)
    m = d[d > 0]
    return float(m.mean()) if m.numel() else 0.0

def grid_cells(png_path):
    """把 8x8 网格 PNG（28px 单图 + 2px 间隔，pitch=30）拆成 64 张 (1,28,28) 张量，像素 0-255。"""
    from PIL import Image
    import numpy as np
    im = Image.open(png_path).convert("L")
    arr = torch.from_numpy(np.array(im)).float()  # H,W
    PITCH, PAD, SZ = 30, 2, 28
    cells = []
    for r in range(8):
        for c in range(8):
            y = PAD + r * PITCH; x = PAD + c * PITCH
            cells.append(arr[y:y + SZ, x:x + SZ].unsqueeze(0))
    return torch.stack(cells)  # (64,1,28,28)

summary = {}
for tag in ["baseline", "exp4_sig_matched", "exp4_sig_mismatch", "exp5_D_extra_sigmoid"]:
    d = os.path.join(res, tag)
    if not os.path.isdir(d): continue
    mets = json.load(open(os.path.join(d, "metrics.json")))
    q, v = [], []
    for f in sorted(os.listdir(d)):
        if f.startswith("epoch_") and f.endswith(".png"):
            cells = grid_cells(os.path.join(d, f))
            q.append(round(quality_score(cells), 4))
            v.append(round(diversity_score(cells), 4))
    summary[tag] = {"epochs": [e["epoch"] for e in mets["epochs"]],
                    "D_loss": [e["D_loss_per_batch"] for e in mets["epochs"]],
                    "G_loss": [e["G_loss_per_batch"] for e in mets["epochs"]],
                    "quality": q, "diversity": v,
                    "sec": [e["sec"] for e in mets["epochs"]]}
json.dump(summary, open(os.path.join(res, "summary.json"), "w"), ensure_ascii=False, indent=1)

# ---------- loss 曲线 ----------
plt.figure(figsize=(7, 4.5))
for tag, col in [("baseline", "tab:blue"), ("exp4_sig_matched", "tab:orange"), ("exp4_sig_mismatch", "tab:green")]:
    if tag in summary:
        plt.plot(summary[tag]["epochs"], summary[tag]["D_loss"], color=col, linestyle="-", label=f"D loss · {tag}")
        plt.plot(summary[tag]["epochs"], summary[tag]["G_loss"], color=col, linestyle="--", label=f"G loss · {tag}")
plt.xlabel("epoch"); plt.ylabel("loss (per batch avg)"); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(os.path.join(res, "loss_curves.png"), dpi=140); plt.close()

plt.figure(figsize=(7, 4.5))
for tag in ["baseline", "exp4_sig_matched", "exp4_sig_mismatch"]:
    if tag in summary and summary[tag]["quality"]:
        plt.plot(summary[tag]["epochs"][:len(summary[tag]["quality"])], summary[tag]["quality"], label=tag)
plt.xlabel("epoch"); plt.ylabel("sample quality (classifier confidence)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(res, "quality_curves.png"), dpi=140); plt.close()

# ---------- 选做D：隐空间线性插值 ----------
ck = torch.load(os.path.join(res, "baseline", "final.pt"), map_location="cpu")
G = build_G(); G.load_state_dict(ck["G"]); G.eval()
torch.manual_seed(SEED)
with torch.no_grad():
    for pair in range(3):
        z0, z1 = torch.randn(1, LATENT, 1, 1), torch.randn(1, LATENT, 1, 1)
        zs = torch.cat([z0 + (z1 - z0) * (i / 9) for i in range(10)])
        imgs = (G(zs) + 1) / 2
        save_image(imgs, os.path.join(res, "interp_pair%d.png" % pair), nrow=10)
print("interp grids done")
print(json.dumps({k: {"quality": v["quality"][-1], "diversity": v["diversity"][-1]} for k, v in summary.items() if v["quality"]}, ensure_ascii=False))
