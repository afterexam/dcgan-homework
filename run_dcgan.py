# -*- coding: utf-8 -*-
"""DCGAN 作业实验框架：统一口径 seed=42, batch=128, MNIST, Normalize 按配置。
每个配置独立目录，支持 --resume 断点续跑与 --time_budget 定时收工。
"""
import argparse
import json
import logging
import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.utils import save_image


def build_G(latent=100, end="tanh"):
    last = nn.Tanh() if end == "tanh" else nn.Sigmoid()
    return nn.Sequential(
        nn.ConvTranspose2d(latent, 256, 7, 1, 0, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(True),
        nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(True),
        nn.ConvTranspose2d(128, 1, 4, 2, 1, bias=False),
        last,
    )


def build_D(extra_sigmoid=False):
    layers = [
        nn.Conv2d(1, 64, 4, 2, 1, bias=False),
        nn.LeakyReLU(0.2, True),
        nn.Conv2d(64, 128, 4, 2, 1, bias=False),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.2, True),
        nn.Conv2d(128, 1, 7, 1, 0, bias=False),
    ]
    if extra_sigmoid:
        layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--g_end", default="tanh", choices=["tanh", "sigmoid"])
    ap.add_argument("--norm", default="05", choices=["05", "01"])
    ap.add_argument("--d_extra_sigmoid", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time_budget", type=int, default=840)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = os.path.join("results", args.tag)
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)

    tf = T.ToTensor()
    if args.norm == "05":
        tf = T.Compose([tf, T.Normalize((0.5,), (0.5,))])
    ds = torchvision.datasets.MNIST("./data", train=True, download=True, transform=tf)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2, generator=g)

    G = build_G(end=args.g_end).to(device)
    D = build_D(args.d_extra_sigmoid).to(device)
    crit = nn.BCEWithLogitsLoss()
    optG = optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    optD = optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))

    fixed_z = torch.randn(64, 100, 1, 1, generator=g)
    start_ep, metrics = 1, {"config": vars(args), "epochs": []}
    state_p = os.path.join(out, "last_state.pt")
    if args.resume and os.path.exists(state_p):
        ck = torch.load(state_p, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"])
        optD.load_state_dict(ck["optD"])
        fixed_z = ck["fixed_z"]
        start_ep = ck["epoch"] + 1
        metrics = ck["metrics"]
        logging.info("resumed at epoch %d", start_ep)

    n_total = len(ds)
    t_start = time.time()
    ep = start_ep - 1
    for ep in range(start_ep, args.epochs + 1):
        G.train()
        D.train()
        t0 = time.time()
        sumD_b = sumG_b = 0.0
        sumD_s = sumG_s = 0.0
        nb = 0
        for real, _ in dl:
            real = real.to(device)
            b = real.size(0)
            nb += 1
            ones = torch.ones(b, 1, device=device)
            zeros = torch.zeros(b, 1, device=device)

            optD.zero_grad()
            ld = crit(D(real).view(-1, 1), ones)
            z = torch.randn(b, 100, 1, 1, device=device)
            ld = ld + crit(D(G(z).detach()).view(-1, 1), zeros)
            ld.backward()
            optD.step()

            optG.zero_grad()
            z = torch.randn(b, 100, 1, 1, device=device)
            lg = crit(D(G(z)).view(-1, 1), ones)
            lg.backward()
            optG.step()

            sumD_b += ld.item()
            sumG_b += lg.item()
            sumD_s += ld.item() * b
            sumG_s += lg.item() * b

        G.eval()
        with torch.no_grad():
            save_image(
                G(fixed_z.to(device)),
                os.path.join(out, f"epoch_{ep:03d}.png"),
                nrow=8,
                normalize=True,
                value_range=(-1, 1) if args.norm == "05" else (0, 1),
            )
        G.train()

        m = {
            "epoch": ep,
            "D_loss_per_batch": round(sumD_b / nb, 4),
            "G_loss_per_batch": round(sumG_b / nb, 4),
            "D_loss_per_sample": round(sumD_s / n_total, 4),
            "G_loss_per_sample": round(sumG_s / n_total, 4),
            "sec": round(time.time() - t0, 1),
        }
        metrics["epochs"].append(m)
        with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=1)
        torch.save(
            {
                "G": G.state_dict(),
                "D": D.state_dict(),
                "optG": optG.state_dict(),
                "optD": optD.state_dict(),
                "fixed_z": fixed_z,
                "epoch": ep,
                "metrics": metrics,
            },
            state_p,
        )
        logging.info(json.dumps(m))
        if time.time() - t_start > args.time_budget and ep < args.epochs:
            logging.info("BUDGET_REACHED")
            return

    if ep >= args.epochs:
        torch.save(
            {"G": G.state_dict(), "D": D.state_dict(), "fixed_z": fixed_z, "metrics": metrics},
            os.path.join(out, "final.pt"),
        )
        if os.path.exists(state_p):
            os.remove(state_p)
        logging.info("DONE")


if __name__ == "__main__":
    main()
