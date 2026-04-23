
# CELL 1 — MOUNT DRIVE & SET 128×128 OUTPUT PATHS

from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import os

DATA_DIR = "/content/drive/MyDrive/gan_collages/art"

#128×128 output folder
BASE_DIR = Path("/content/drive/MyDrive/gan_collages/outputs128")

SAMPLES_DIR = BASE_DIR / "samples128"
CKPT_DIR    = BASE_DIR / "checkpoints128"

os.makedirs(SAMPLES_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

print("Data dir:", DATA_DIR)
print("Samples saved to:", SAMPLES_DIR)
print("Checkpoints saved to:", CKPT_DIR)

# CELL 2 — IMPORTS, HYPERPARAMETERS, DATASET

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from glob import glob
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# ---- Hyperparameters ----
IMAGE_SIZE   = 128
IMG_CHANNELS = 3
Z_DIM        = 100

G_FEATURES   = 64
D_FEATURES   = 64

LR_G = 3e-4          # generator LR
LR_D = 5e-4          # discriminator LR
BETA1 = 0.5
BETA2 = 0.999

BATCH_SIZE = 16
NUM_EPOCHS = 1500
SAVE_EVERY = 5

#Dataset
class CollageDataset(Dataset):
    def __init__(self, root, image_size=128):
        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")
        self.paths = []
        for e in exts:
            self.paths.extend(glob(os.path.join(root, e)))
        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {root}")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5],
            ),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)

dataset = CollageDataset(DATA_DIR, IMAGE_SIZE)
print("Dataset size:", len(dataset))

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    drop_last=True,
)

print("Dataloader ready.")

# CELL 3 — 128×128 MODELS + OPTIMIZERS

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

#128×128 DCGAN Generator
class Generator(nn.Module):
    def __init__(self, z_dim=100, img_channels=3, g_features=64):
        super().__init__()
        self.main = nn.Sequential(
            # z -> (g_features*16) x 4 x 4
            nn.ConvTranspose2d(z_dim, g_features*16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(g_features*16),
            nn.ReLU(True),

            # 4x4 -> 8x8
            nn.ConvTranspose2d(g_features*16, g_features*8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(g_features*8),
            nn.ReLU(True),

            # 8x8 -> 16x16
            nn.ConvTranspose2d(g_features*8, g_features*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(g_features*4),
            nn.ReLU(True),

            # 16x16 -> 32x32
            nn.ConvTranspose2d(g_features*4, g_features*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(g_features*2),
            nn.ReLU(True),

            # 32x32 -> 64x64
            nn.ConvTranspose2d(g_features*2, g_features, 4, 2, 1, bias=False),
            nn.BatchNorm2d(g_features),
            nn.ReLU(True),

            # 64x64 -> 128x128
            nn.ConvTranspose2d(g_features, img_channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        z = z.view(z.size(0), z.size(1), 1, 1)
        return self.main(z)

#128×128 DCGAN Discriminator
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, d_features=64):
        super().__init__()
        self.main = nn.Sequential(
            # 128x128 -> 64x64
            nn.Conv2d(img_channels, d_features, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # 64x64 -> 32x32
            nn.Conv2d(d_features, d_features*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_features*2),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 -> 16x16
            nn.Conv2d(d_features*2, d_features*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_features*4),
            nn.LeakyReLU(0.2, inplace=True),

            # 16x16 -> 8x8
            nn.Conv2d(d_features*4, d_features*8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_features*8),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 -> 4x4
            nn.Conv2d(d_features*8, d_features*16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_features*16),
            nn.LeakyReLU(0.2, inplace=True),

            # 4x4 -> 1x1
            nn.Conv2d(d_features*16, 1, 4, 1, 0, bias=False),
        )

    def forward(self, x):
        return self.main(x).view(-1)

# Instantiate models
G = Generator(Z_DIM, IMG_CHANNELS, G_FEATURES).to(DEVICE)
D = Discriminator(IMG_CHANNELS, D_FEATURES).to(DEVICE)

G.apply(weights_init)
D.apply(weights_init)

fixed_noise = torch.randn(16, Z_DIM, device=DEVICE)

# Optimizers
opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(BETA1, BETA2))
opt_D = torch.optim.Adam(D.parameters(), lr=LR_D, betas=(BETA1, BETA2))

print("Models and optimizers ready.")

# CELL 3.5 — RESUME CHECKPOINT LOGIC (128×128)

RESUME = True
RESUME_PATH = CKPT_DIR / "epoch_1200.pt"

start_epoch = 1

if RESUME and RESUME_PATH.exists():
    print(f"Loading checkpoint: {RESUME_PATH}")
    ckpt = torch.load(RESUME_PATH, map_location=DEVICE)

    G.load_state_dict(ckpt["G"])
    D.load_state_dict(ckpt["D"])
    opt_G.load_state_dict(ckpt["opt_G"])
    opt_D.load_state_dict(ckpt["opt_D"])

    start_epoch = ckpt["epoch"] + 1
    print(f"Resumed from epoch {ckpt['epoch']}, starting at epoch {start_epoch}")
else:
    print("No checkpoint loaded — training from epoch 1.")


# CELL 4 — NOISE HELPER

def add_instance_noise(x, sigma=0.02):
    if sigma <= 0:
        return x
    return x + sigma * torch.randn_like(x)


# CELL 5 — TRAINING LOOP (128×128)

criterion = nn.BCEWithLogitsLoss()

def train():
    global start_epoch, G, D, opt_G, opt_D

    step = 0
    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        print(f"\n=== Starting epoch {epoch}/{NUM_EPOCHS} ===")

        for real in dataloader:
            real = real.to(DEVICE)
            bs = real.size(0)

            # Train Discriminator

            noise = torch.randn(bs, Z_DIM, device=DEVICE)
            fake = G(noise).detach()

            real_noisy = add_instance_noise(real, sigma=0.02)
            fake_noisy = add_instance_noise(fake, sigma=0.02)

            real_labels = torch.ones(bs, device=DEVICE)
            fake_labels = torch.zeros(bs, device=DEVICE)

            logits_real = D(real_noisy)
            logits_fake = D(fake_noisy)

            loss_D_real = criterion(logits_real, real_labels)
            loss_D_fake = criterion(logits_fake, fake_labels)
            loss_D = loss_D_real + loss_D_fake

            opt_D.zero_grad(set_to_none=True)
            loss_D.backward()
            opt_D.step()

            # Train Generator

            noise = torch.randn(bs, Z_DIM, device=DEVICE)
            fake = G(noise)

            target_labels_g = torch.ones(bs, device=DEVICE)
            logits_fake_for_G = D(fake)
            loss_G = criterion(logits_fake_for_G, target_labels_g)

            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()

            if step % 100 == 0:
                print(
                    f"[Epoch {epoch}/{NUM_EPOCHS}] Step {step} | "
                    f"D: {loss_D.item():.4f} (R {loss_D_real.item():.4f}, "
                    f"F {loss_D_fake.item():.4f}) | "
                    f"G: {loss_G.item():.4f}"
                )
            step += 1

        # Save samples & checkpoint

        if epoch % SAVE_EVERY == 0 or epoch == NUM_EPOCHS:
            print(f"Saving results for epoch {epoch}...")

            G.eval()
            with torch.no_grad():
                fake_samples = G(fixed_noise).cpu()
            G.train()

            fake_samples = (fake_samples + 1) / 2
            sample_path = SAMPLES_DIR / f"epoch_{epoch:04d}.png"
            save_image(fake_samples, sample_path, nrow=4, normalize=False)

            ckpt_path = CKPT_DIR / f"epoch_{epoch:04d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "G": G.state_dict(),
                    "D": D.state_dict(),
                    "opt_G": opt_G.state_dict(),
                    "opt_D": opt_D.state_dict(),
                },
                ckpt_path,
            )

            print(f" Samples saved to {sample_path}")
            print(f" Checkpoint saved to {ckpt_path}")

    print("\n=== Training complete ===")

# CELL 6 — RUN TRAINING
train()
