"""A small U-Net trained on random patches of the enhanced green channel. Runs on CPU."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vessel.features import line_channels

PATCH = 64


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())


class SmallUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.down1 = block(1, width)
        self.down2 = block(width, width * 2)
        self.bottom = block(width * 2, width * 4)
        self.up2 = block(width * 6, width * 2)
        self.up1 = block(width * 3, width)
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.bottom(F.max_pool2d(b, 2))
        b = self.up2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        a = self.up1(torch.cat([F.interpolate(b, scale_factor=2), a], 1))
        return self.head(a)


def network_input(sample):
    green = line_channels(sample.rgb, sample.fov)[0].astype(np.float32)
    return (green - green[sample.fov].mean()) / (green[sample.fov].std() + 1e-6)


class UNetModel:
    def __init__(self, iterations=2000, batch=16, seed=42):
        self.iterations, self.batch, self.seed = iterations, batch, seed
        torch.manual_seed(seed)
        self.net = SmallUNet()

    def fit(self, samples):
        rng = np.random.default_rng(self.seed)
        data = [(network_input(s), s.truth.astype(np.float32)) for s in samples]
        optimiser = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, self.iterations)
        self.net.train()
        for step in range(1, self.iterations + 1):
            images, truths = [], []
            for _ in range(self.batch):
                image, truth = data[rng.integers(len(data))]
                y = rng.integers(image.shape[0] - PATCH + 1)
                x = rng.integers(image.shape[1] - PATCH + 1)
                turns, flip = rng.integers(4), rng.integers(2)
                pair = [np.rot90(a[y:y + PATCH, x:x + PATCH], turns) for a in (image, truth)]
                if flip:
                    pair = [np.fliplr(a) for a in pair]
                images.append(pair[0].copy())
                truths.append(pair[1].copy())
            inputs = torch.from_numpy(np.stack(images))[:, None]
            target = torch.from_numpy(np.stack(truths))[:, None]

            logits = self.net(inputs)
            probability = torch.sigmoid(logits)
            dice = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + dice
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            if step % 200 == 0 or step == self.iterations:
                print(f"    step {step}/{self.iterations}  loss {loss.item():.3f}", flush=True)
        return self

    @torch.no_grad()
    def probability(self, sample):
        self.net.eval()
        image = network_input(sample)
        h, w = image.shape
        padded = cv2.copyMakeBorder(image, 0, -h % 4, 0, -w % 4, cv2.BORDER_REFLECT)
        out = torch.sigmoid(self.net(torch.from_numpy(padded)[None, None]))[0, 0].numpy()
        return out[:h, :w] * sample.fov
