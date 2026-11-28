# -*- coding: utf-8 -*-
"""产物后处理：实验7多样性、实验8质量曲线、选做D插值、全套实验对比图。
用法：python prep_analysis.py [results_dir] [--recompute]
说明：若已有 results/summary.json（且未指定 --recompute），可在无 PyTorch 环境下直接重绘全部图表。
"""
import argparse
import json
import logging
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED, LATENT, BATCH = 42, 100, 128
TAGS = ["baseline", "exp4_sig_matched", "exp4_sig_mismatch", "exp5_D_extra_sigmoid"]


def _try_import_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError:
        return None, None


def build_G(nn):
    return nn.Sequential(
        nn.ConvTranspose2d(LATENT, 256, 7, 1, 0, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(True),
        nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(True),
        nn.ConvTranspose2d(128, 1, 4, 2, 1, bias=False),
        nn.Tanh(),
    )


def build_qc(nn):
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 1, 1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, 1, 1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 10),
    )


def train_qc_classifier(save_path, seed=SEED, epochs=3):
    """训练独立 MNIST 质量代理分类器（与评估口径一致：Normalize((0.5,), (0.5,))）。"""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchvision
    import torchvision.transforms as T
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    train_ds = torchvision.datasets.MNIST("./data", train=True, download=True, transform=tf)
    test_ds = torchvision.datasets.MNIST("./data", train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    qc = build_qc(nn).to(device)
    opt = optim.Adam(qc.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        qc.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(qc(x), y)
            loss.backward()
            opt.step()
        qc.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(device), y.to(device)
                correct += int((qc(x).argmax(dim=1) == y).sum())
        logging.info("QC classifier epoch %d/%d test acc: %.2f%%", ep, epochs, 100.0 * correct / len(test_ds))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(qc.cpu().state_dict(), save_path)
    logging.info("Saved QC classifier to %s", save_path)


def grid_cells(png_path, torch):
    """把 8x8 网格 PNG（28px 单图 + 2px 间隔，pitch=30）拆成 64 张 (1,28,28) 张量，像素 0-255。"""
    from PIL import Image
    import numpy as np

    im = Image.open(png_path).convert("L")
    arr = torch.from_numpy(np.array(im)).float()
    pitch, pad, sz = 30, 2, 28
    cells = []
    for r in range(8):
        for c in range(8):
            y = pad + r * pitch
            x = pad + c * pitch
            cells.append(arr[y : y + sz, x : x + sz].unsqueeze(0))
    return torch.stack(cells)


def quality_score(qc, img_batch, torch):
    with torch.no_grad():
        x = (img_batch.clone() / 255.0 - 0.5) / 0.5
        p = torch.softmax(qc(x), dim=1)
    return float(p.max(dim=1).values.mean())


def diversity_score(img_batch, torch):
    x = img_batch.view(len(img_batch), -1) / 255.0
    d = torch.cdist(x, x, p=1)
    m = d[d > 0]
    return float(m.mean()) if m.numel() else 0.0


def compute_summary(res, qc_path, torch, nn):
    if not os.path.exists(qc_path):
        logging.info("qc_classifier.pt missing, training MNIST classifier first...")
        train_qc_classifier(qc_path)
    qc = build_qc(nn)
    qc.load_state_dict(torch.load(qc_path, map_location="cpu", weights_only=True))
    qc.eval()

    summary = {}
    for tag in TAGS:
        d = os.path.join(res, tag)
        if not os.path.isdir(d):
            continue
        with open(os.path.join(d, "metrics.json"), "r", encoding="utf-8") as f:
            mets = json.load(f)
        q, v = [], []
        for fname in sorted(os.listdir(d)):
            if fname.startswith("epoch_") and fname.endswith(".png"):
                cells = grid_cells(os.path.join(d, fname), torch)
                q.append(round(quality_score(qc, cells, torch), 4))
                v.append(round(diversity_score(cells, torch), 4))
        summary[tag] = {
            "epochs": [e["epoch"] for e in mets["epochs"]],
            "D_loss": [e["D_loss_per_batch"] for e in mets["epochs"]],
            "G_loss": [e["G_loss_per_batch"] for e in mets["epochs"]],
            "quality": q,
            "diversity": v,
            "sec": [e["sec"] for e in mets["epochs"]],
        }
    summary_path = os.path.join(res, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    logging.info("Wrote %s", summary_path)
    return summary


def plot_charts(res, summary):
    # 1. 实验2：基线专属 Loss 曲线
    if "baseline" in summary:
        b = summary["baseline"]
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(b["epochs"], b["D_loss"], color="tab:blue", marker="o", markersize=5, linestyle="-", label="D loss (baseline)")
        ax.plot(b["epochs"], b["G_loss"], color="tab:orange", marker="s", markersize=5, linestyle="--", label="G loss (baseline)")
        ax.set_title("Baseline DCGAN Training Loss (MNIST, 10 Epochs)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (per-batch avg)")
        ax.set_xticks(b["epochs"])
        ax.set_ylim(0.6, 1.75)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(res, "baseline_loss_curve.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 2. 实验4：1x2 左右双子图（左图放大匹配组，右图含不匹配崩塌组）
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    matched_cfg = [("baseline", "tab:blue", "baseline (Tanh + [-1,1])"),
                   ("exp4_sig_matched", "tab:orange", "matched (Sigmoid + [0,1])")]
    for tag, col, label in matched_cfg:
        if tag in summary:
            s = summary[tag]
            ax_l.plot(s["epochs"], s["D_loss"], color=col, linestyle="-", marker="o", markersize=4, label=f"D · {label}")
            ax_l.plot(s["epochs"], s["G_loss"], color=col, linestyle="--", marker="s", markersize=4, label=f"G · {label}")
    ax_l.set_title("Matched Configurations (Zoomed)")
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Loss (per-batch avg)")
    ax_l.set_xticks(range(1, 11))
    ax_l.set_ylim(0.40, 1.78)
    ax_l.grid(True, alpha=0.3)
    ax_l.legend(fontsize=7.2, loc="lower center", ncol=2)

    all_cfg = matched_cfg + [("exp4_sig_mismatch", "tab:green", "mismatch (Sigmoid + [-1,1])")]
    for tag, col, label in all_cfg:
        if tag in summary:
            s = summary[tag]
            ax_r.plot(s["epochs"], s["D_loss"], color=col, linestyle="-", label=f"D · {label}")
            ax_r.plot(s["epochs"], s["G_loss"], color=col, linestyle="--", label=f"G · {label}")
    ax_r.set_title("All Groups Including Mismatched Collapse")
    ax_r.set_xlabel("Epoch")
    ax_r.set_ylabel("Loss (per-batch avg)")
    ax_r.set_xticks(range(1, 11))
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(fontsize=7.5, loc="center right")

    fig.suptitle("Exp 4: Generator Output Activation vs. Normalization Matching", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(res, "loss_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. 实验5：前 3 epoch D/G loss 对比图
    if "baseline" in summary and "exp5_D_extra_sigmoid" in summary:
        b = summary["baseline"]
        e5 = summary["exp5_D_extra_sigmoid"]
        ep3 = [1, 2, 3]
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax.plot(ep3, b["D_loss"][:3], color="tab:blue", marker="o", linestyle="-", label="D loss · baseline (logits)")
        ax.plot(ep3, b["G_loss"][:3], color="tab:blue", marker="s", linestyle="--", label="G loss · baseline (logits)")
        ax.plot(ep3, e5["D_loss"][:3], color="tab:red", marker="o", linestyle="-", label="D loss · extra Sigmoid")
        ax.plot(ep3, e5["G_loss"][:3], color="tab:red", marker="s", linestyle="--", label="G loss · extra Sigmoid")
        ax.axhline(math.log(2), color="gray", linestyle=":", linewidth=1.2, label="ln(2) ≈ 0.693 (double-sigmoid G bound)")
        ax.set_title("Exp 5: Double Sigmoid vs. Baseline (First 3 Epochs)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (per-batch avg)")
        ax.set_xticks(ep3)
        ax.set_ylim(0.50, 2.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper center", ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(res, "exp5_loss_compare.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 4. 实验8：基线专属双纵轴三曲线图（D loss, G loss, 样本质量代理）
    if "baseline" in summary and summary["baseline"].get("quality"):
        b = summary["baseline"]
        eps = b["epochs"]
        q = b["quality"]
        fig, ax1 = plt.subplots(figsize=(7.6, 4.8))
        l1 = ax1.plot(eps, b["D_loss"], color="tab:blue", marker="o", markersize=5, linestyle="-", label="D loss (left)")
        l2 = ax1.plot(eps, b["G_loss"], color="tab:red", marker="s", markersize=5, linestyle="--", label="G loss (left)")
        l_ref = ax1.axhline(2 * math.log(2), color="gray", linestyle=":", linewidth=1.1, alpha=0.8, label="2 ln(2) ≈ 1.386 (Nash D)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss (per-batch avg)")
        ax1.set_xticks(eps)
        ax1.set_ylim(0.55, 1.82)
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        l3 = ax2.plot(eps[:len(q)], q, color="tab:green", marker="^", markersize=6, linestyle="-", label="Sample quality proxy (right)")
        ax2.set_ylabel("Sample Quality (Classifier Confidence)")
        ax2.set_ylim(0.70, 0.94)

        ax2.annotate(
            f"Peak: {q[8]:.3f} (ep 9)",
            xy=(9, q[8]),
            xytext=(6.6, 0.916),
            arrowprops={"arrowstyle": "->", "color": "tab:green", "lw": 1.0},
            fontsize=8.5,
            color="tab:green",
            fontweight="bold",
        )
        ax2.annotate(
            f"Drop: {q[9]:.3f} (ep 10)",
            xy=(10, q[9]),
            xytext=(7.4, 0.778),
            arrowprops={"arrowstyle": "->", "color": "tab:green", "lw": 1.0},
            fontsize=8.5,
            color="tab:green",
        )

        lines = l1 + l2 + [l_ref] + l3
        labels = [ln.get_label() for ln in lines]
        ax1.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, framealpha=0.95)
        ax1.set_title("Exp 8: Baseline D/G Loss & Sample Quality Proxy")
        fig.tight_layout()
        fig.savefig(os.path.join(res, "exp8_baseline_3curves.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 5. 跨实验质量对比曲线
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    q_cfg = [
        ("baseline", "tab:blue", "o", "baseline (Tanh + [-1,1])"),
        ("exp4_sig_matched", "tab:orange", "s", "exp4_sig_matched (Sigmoid + [0,1])"),
        ("exp4_sig_mismatch", "tab:green", "^", "exp4_sig_mismatch (Sigmoid + [-1,1])"),
    ]
    for tag, col, mk, label in q_cfg:
        if tag in summary and summary[tag].get("quality"):
            s = summary[tag]
            ax.plot(s["epochs"][:len(s["quality"])], s["quality"], color=col, marker=mk, markersize=4.5, label=label)
    ax.set_title("Sample Quality Proxy Across Experiments (MNIST Classifier Confidence)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sample Quality (Classifier Confidence)")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0.22, 0.94)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(res, "quality_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info("All 5 analysis charts saved to %s", res)


def maybe_generate_interpolation(res, torch, nn):
    final_pt = os.path.join(res, "baseline", "final.pt")
    if not (torch and os.path.exists(final_pt)):
        logging.info("Skip interpolation generation (final.pt absent or torch unavailable); preserving existing interp_pair*.png")
        return
    from torchvision.utils import save_image

    ck = torch.load(final_pt, map_location="cpu", weights_only=False)
    G = build_G(nn)
    G.load_state_dict(ck["G"])
    G.eval()
    torch.manual_seed(SEED)
    with torch.no_grad():
        for pair in range(3):
            z0 = torch.randn(1, LATENT, 1, 1)
            z1 = torch.randn(1, LATENT, 1, 1)
            zs = torch.cat([z0 + (z1 - z0) * (i / 9) for i in range(10)])
            imgs = (G(zs) + 1) / 2
            save_image(imgs, os.path.join(res, f"interp_pair{pair}.png"), nrow=10)
    logging.info("Interpolation grids generated.")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", nargs="?", default="results")
    ap.add_argument("--recompute", action="store_true", help="Recompute quality/diversity metrics from PNG grids")
    args = ap.parse_args()

    res = args.results_dir
    summary_path = os.path.join(res, "summary.json")
    qc_path = os.path.join(res, "qc_classifier.pt")
    torch, nn = _try_import_torch()

    if (args.recompute or os.path.exists(qc_path) or not os.path.exists(summary_path)) and torch is not None:
        summary = compute_summary(res, qc_path, torch, nn)
    elif os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        logging.info("Loaded precomputed metrics from %s", summary_path)
    else:
        logging.error("Neither %s nor PyTorch is available to compute metrics.", summary_path)
        sys.exit(1)

    plot_charts(res, summary)
    maybe_generate_interpolation(res, torch, nn)

    tail = {
        k: {"quality": v["quality"][-1], "diversity": v["diversity"][-1]}
        for k, v in summary.items()
        if isinstance(v, dict) and v.get("quality")
    }
    logging.info("Final epoch summary: %s", json.dumps(tail, ensure_ascii=False))


if __name__ == "__main__":
    main()
