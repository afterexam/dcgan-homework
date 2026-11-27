# -*- coding: utf-8 -*-
"""
DCGAN on MNIST —— 深度生成模型作业配套基线源码
配套作业：《深度生成模型（GAN）源码教学分析个人作业版》

运行环境：Python 3.8+, PyTorch 1.10+, torchvision
运行方式：python dcgan_mnist.py

代码中故意保留了若干“可审查点”，对应作业必做实验4/5/6/7：
  1. 生成器末层 Tanh 与数据 Normalize((0.5,),(0.5,)) 是否匹配（实验4）
  2. 判别器末层无 sigmoid 与 BCEWithLogitsLoss 是否匹配（实验5）
  3. optimizer.zero_grad() / loss.item() / model.train() 等规范（实验6）
  4. train_loss 除以 batch 数还是样本数（实验6）
  5. 固定噪声 sample_and_save 观察模式坍塌（实验7）
"""

import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image

# ----------------------------
# 0. 全局配置与随机种子
# ----------------------------
SEED = 42
BATCH_SIZE = 128
EPOCHS = 20
LATENT_DIM = 100
LR_G = 2e-4
LR_D = 2e-4
SAMPLE_INTERVAL = 1
OUT_DIR = "outputs"

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# 1. 数据预处理
# ----------------------------
# ToTensor(): [0,1]；Normalize((0.5,),(0.5,)): [-1,1]
# 与生成器末层 Tanh 的输出范围匹配（实验4审查点）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
)


# ----------------------------
# 2. 生成器与判别器（DCGAN 结构）
# ----------------------------
class Generator(nn.Module):
    """
    z: (B, 100, 1, 1)
    1x1  -> 7x7   : ConvTranspose2d(100, 256, 7, 1, 0)  -> 7x7x256
    7x7  -> 14x14 : ConvTranspose2d(256, 128, 4, 2, 1)  -> 14x14x128
    14x14-> 28x28 : ConvTranspose2d(128, 1,   4, 2, 1)  -> 28x28x1
    """
    def __init__(self, latent_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()   # 输出 [-1,1]，与 Normalize 匹配
        )

    def forward(self, z):
        z = z.view(z.size(0), z.size(1), 1, 1)
        return self.net(z)


class Discriminator(nn.Module):
    """
    28x28x1 -> 14x14x64 -> 7x7x128 -> 1
    末层不加 sigmoid，配 BCEWithLogitsLoss（实验5审查点）
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 1, kernel_size=7, stride=1, padding=0, bias=False),
            # 不加 Sigmoid
        )

    def forward(self, x):
        return self.net(x).view(x.size(0), 1)


G = Generator(LATENT_DIM).to(device)
D = Discriminator().to(device)


# ----------------------------
# 3. 损失函数与优化器
# ----------------------------
criterion = nn.BCEWithLogitsLoss()
optimizer_G = optim.Adam(G.parameters(), lr=LR_G, betas=(0.5, 0.999))
optimizer_D = optim.Adam(D.parameters(), lr=LR_D, betas=(0.5, 0.999))


# ----------------------------
# 4. 采样辅助函数（固定噪声，观察模式坍塌）
# ----------------------------
fixed_z = torch.randn(64, LATENT_DIM, device=device)

def sample_and_save(epoch, n=64):
    G.eval()
    with torch.no_grad():
        fake = G(fixed_z[:n])
        save_image(
            fake, os.path.join(OUT_DIR, f"epoch_{epoch:03d}.png"),
            nrow=8, normalize=True
        )
    G.train()


# ----------------------------
# 5. 训练循环
# ----------------------------
def train():
    for epoch in range(1, EPOCHS + 1):
        G.train()
        D.train()
        running_loss_D = 0.0
        running_loss_G = 0.0
        n_batches = 0

        for real, _ in train_loader:
            real = real.to(device)
            bsz = real.size(0)
            n_batches += 1

            real_labels = torch.ones(bsz, 1, device=device)
            fake_labels = torch.zeros(bsz, 1, device=device)

            # (1) 更新判别器
            optimizer_D.zero_grad()
            out_real = D(real)
            loss_D_real = criterion(out_real, real_labels)

            z = torch.randn(bsz, LATENT_DIM, device=device)
            fake = G(z).detach()
            out_fake = D(fake)
            loss_D_fake = criterion(out_fake, fake_labels)

            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            optimizer_D.step()

            # (2) 更新生成器
            optimizer_G.zero_grad()
            z = torch.randn(bsz, LATENT_DIM, device=device)
            fake = G(z)
            out_fake = D(fake)
            loss_G = criterion(out_fake, real_labels)
            loss_G.backward()
            optimizer_G.step()

            running_loss_D += loss_D.item()
            running_loss_G += loss_G.item()

        # 审查点：除以 batch 数，得到“平均每 batch 损失”
        # 严格应按样本加权：running_loss_D / len(train_dataset)
        avg_loss_D = running_loss_D / n_batches
        avg_loss_G = running_loss_G / n_batches
        print(f"[Epoch {epoch:03d}] D loss: {avg_loss_D:.4f} | G loss: {avg_loss_G:.4f}")

        if epoch % SAMPLE_INTERVAL == 0:
            sample_and_save(epoch)

    torch.save(G.state_dict(), os.path.join(OUT_DIR, "G.pth"))
    torch.save(D.state_dict(), os.path.join(OUT_DIR, "D.pth"))


if __name__ == "__main__":
    train()