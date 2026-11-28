# -*- coding: utf-8 -*-
"""DCGAN 作业全套实验（Kaggle GPU 版）：基线 + 实验4两组 + 实验5错误写法 + 选做D插值素材。
统一口径：seed=42, batch=128, MNIST, 10 epoch（实验5为 3 epoch 短对照）。
所有产物写 /kaggle/working/results/<tag>/，并打一个总 zip。
"""
import json, logging, os, random, time, zipfile
import torch, torch.nn as nn, torch.optim as optim
import torchvision, torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.utils import save_image

logging.basicConfig(level=logging.INFO, format="%(message)s")
SEED, BATCH, LATENT = 42, 128, 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_G(end="tanh"):
    last = nn.Tanh() if end == "tanh" else nn.Sigmoid()
    return nn.Sequential(
        nn.ConvTranspose2d(LATENT, 256, 7, 1, 0, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
        nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
        nn.ConvTranspose2d(128, 1, 4, 2, 1, bias=False), last)

def build_D(extra_sigmoid=False):
    layers = [
        nn.Conv2d(1, 64, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
        nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
        nn.Conv2d(128, 1, 7, 1, 0, bias=False)]
    if extra_sigmoid:
        layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)

def run(tag, epochs, g_end="tanh", norm="05", d_extra_sigmoid=False):
    out = os.path.join("/kaggle/working/results", tag)
    os.makedirs(out, exist_ok=True)
    random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    g = torch.Generator(); g.manual_seed(SEED)
    tf = T.ToTensor()
    if norm == "05":
        tf = T.Compose([tf, T.Normalize((0.5,), (0.5,))])
    ds = torchvision.datasets.MNIST("./data", train=True, download=True, transform=tf)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2, generator=g)
    G, D = build_G(g_end).to(device), build_D(d_extra_sigmoid).to(device)
    crit = nn.BCEWithLogitsLoss()
    optG = optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    optD = optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    fixed_z = torch.randn(64, LATENT, 1, 1, generator=g)
    metrics = {"config": {"tag": tag, "g_end": g_end, "norm": norm, "d_extra_sigmoid": d_extra_sigmoid,
                          "epochs": epochs, "batch": BATCH, "seed": SEED}, "epochs": []}
    n_total = len(ds)
    for ep in range(1, epochs + 1):
        G.train(); D.train(); t0 = time.time()
        sumD_b = sumG_b = 0.0; sumD_s = sumG_s = 0.0; nb = 0
        for real, _ in dl:
            real = real.to(device); b = real.size(0); nb += 1
            ones, zeros = torch.ones(b, 1, device=device), torch.zeros(b, 1, device=device)
            optD.zero_grad()
            ld = crit(D(real).view(-1, 1), ones)
            z = torch.randn(b, LATENT, 1, 1, device=device)
            ld = ld + crit(D(G(z).detach()).view(-1, 1), zeros)
            ld.backward(); optD.step()
            optG.zero_grad()
            z = torch.randn(b, LATENT, 1, 1, device=device)
            lg = crit(D(G(z)).view(-1, 1), ones)
            lg.backward(); optG.step()
            sumD_b += ld.item(); sumG_b += lg.item()
            sumD_s += ld.item() * b; sumG_s += lg.item() * b
        G.eval()
        with torch.no_grad():
            img = G(fixed_z.to(device))
            try:
                if norm == "05":
                    save_image(img, os.path.join(out, f"epoch_{ep:03d}.png"), nrow=8, normalize=True, value_range=(-1, 1))
                else:
                    save_image(img, os.path.join(out, f"epoch_{ep:03d}.png"), nrow=8)
            except TypeError:
                if norm == "05":
                    save_image(img, os.path.join(out, f"epoch_{ep:03d}.png"), nrow=8, normalize=True, range=(-1, 1))
                else:
                    save_image(img, os.path.join(out, f"epoch_{ep:03d}.png"), nrow=8)
        G.train()
        m = {"epoch": ep, "D_loss_per_batch": round(sumD_b / nb, 4), "G_loss_per_batch": round(sumG_b / nb, 4),
             "D_loss_per_sample": round(sumD_s / n_total, 4), "G_loss_per_sample": round(sumG_s / n_total, 4),
             "sec": round(time.time() - t0, 1)}
        metrics["epochs"].append(m)
        with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=1)
        logging.info(json.dumps(m))
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "fixed_z": fixed_z, "metrics": metrics},
               os.path.join(out, "final.pt"))
    return metrics

logging.info("device: %s", device)
run("baseline", 10, g_end="tanh", norm="05")
run("exp4_sig_matched", 10, g_end="sigmoid", norm="01")
run("exp4_sig_mismatch", 10, g_end="sigmoid", norm="05")
run("exp5_D_extra_sigmoid", 3, g_end="tanh", norm="05", d_extra_sigmoid=True)
logging.info("ALL_DONE")

with zipfile.ZipFile("/kaggle/working/dcgan_results.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk("/kaggle/working/results"):
        for f in files:
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, "/kaggle/working"))
logging.info("ZIPPED")
