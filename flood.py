"""Map flood water in radar images of a country the model has never seen.

Data: Sen1Floods11 (Cloud to Street), 446 hand-labelled Sentinel-1 images of floods in 11 countries.
Each country is held out in turn: train on the other ten, test on that one.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import urllib.request

import matplotlib
import numpy as np
import torch
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUCKET = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled"
LISTING = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o?prefix=v1.1/data/flood_events/HandLabeled/LabelHand/&fields=items(name)&maxResults=1000"
DATA, OUT = pathlib.Path("data"), pathlib.Path("results")
MEAN, STD = np.array([-10.5, -17.2], np.float32), np.array([4.2, 4.8], np.float32)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def chips():
    with urllib.request.urlopen(LISTING, timeout=60) as reply:
        names = [item["name"].split("/")[-1].replace("_LabelHand.tif", "") for item in json.load(reply)["items"]]
    return sorted(n for n in names if "_" in n)


def country(chip):
    return chip.rsplit("_", 1)[0]


def load(chip):
    import rasterio
    DATA.mkdir(exist_ok=True)
    layers = []
    for kind in ("S1Hand", "LabelHand", "JRCWaterHand"):
        path = DATA / f"{chip}_{kind}.tif"
        if not path.exists():
            urllib.request.urlretrieve(f"{BUCKET}/{kind}/{path.name}", path)
        with rasterio.open(path) as source:
            layers.append(source.read())
    radar, label, always = layers[0].astype(np.float32), layers[1][0].astype(np.int64), layers[2][0] == 1
    label = np.where(np.isfinite(radar).all(0), label, -1)
    radar = np.clip(np.nan_to_num(radar, nan=-50.0), -50, 1)
    return radar, label, always


def otsu(values, bins=256):
    """Cut that best separates one set of numbers into two groups (Otsu, 1979)."""
    count, edges = np.histogram(values, bins)
    middle = (edges[:-1] + edges[1:]) / 2
    low = np.cumsum(count)
    high = low[-1] - low
    total = np.cumsum(count * middle)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = low * high * (total / low - (total[-1] - total) / high) ** 2
    return middle[np.nanargmax(between)]


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, inputs=2, width=32, depth=4):
        super().__init__()
        sizes = [width * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([block(inputs if i == 0 else sizes[i - 1], sizes[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(sizes[i + 1], sizes[i], 2, 2) for i in reversed(range(depth))])
        self.join = nn.ModuleList([block(sizes[i] * 2, sizes[i]) for i in reversed(range(depth))])
        self.pool, self.out = nn.MaxPool2d(2), nn.Conv2d(width, 1, 1)

    def forward(self, x):
        kept = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else self.pool(x))
            kept.append(x)
        for up, join, skip in zip(self.up, self.join, reversed(kept[:-1])):
            x = join(torch.cat([up(x), skip], 1))
        return self.out(x)[:, 0]


def loss_fn(logit, label):
    """Cross entropy plus Dice on labelled pixels only (label -1 means no data)."""
    known = label >= 0
    target = (label == 1).float()
    entropy = nn.functional.binary_cross_entropy_with_logits(logit[known], target[known])
    chance = torch.sigmoid(logit) * known
    overlap = 2 * (chance * target).sum() + 1
    return entropy + 1 - overlap / (chance.sum() + target.sum() + 1)


def augment(x, y, rng):
    top, left = rng.integers(0, 257, 2)
    x, y = x[:, top:top + 256, left:left + 256], y[top:top + 256, left:left + 256]
    turns = int(rng.integers(4))
    x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns)
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    # Radar brightness shifts between scenes with soil, wind and viewing angle.
    x = x + rng.normal(0, 0.15, (2, 1, 1)).astype(np.float32)
    return x.copy(), y.copy()


def train(data, names, epochs, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = UNet().to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    steps = max(1, len(names) * 2 // 16)
    plan = torch.optim.lr_scheduler.OneCycleLR(optim, 2e-3, total_steps=epochs * steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    net.train()
    for _ in range(epochs):
        for _ in range(steps):
            pick = [augment((data[n][0] - MEAN[:, None, None]) / STD[:, None, None], data[n][1], rng) for n in rng.choice(names, 16)]
            x = torch.from_numpy(np.stack([p[0] for p in pick])).to(DEVICE)
            y = torch.from_numpy(np.stack([p[1] for p in pick])).to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = loss_fn(net(x).float(), y)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            plan.step()
    return net.eval()


@torch.no_grad()
def predict(net, radar):
    net.eval()  # otherwise batch norm uses the numbers of this one image
    x = torch.from_numpy((radar - MEAN[:, None, None]) / STD[:, None, None])[None].to(DEVICE)
    # Average over the image and its mirror image.
    return ((net(x) + net(x.flip(3)).flip(2)) / 2 > 0)[0].cpu().numpy()


def counts(call, label, skip=None):
    known = label >= 0 if skip is None else (label >= 0) & ~skip
    call, water = call[known], label[known] == 1
    return np.array([(call & water).sum(), (call & ~water).sum(), (~call & water).sum()], float)


def iou(c):
    return round(float(c[0] / max(c.sum(), 1)), 3)


def draw(place, data, inside, net):
    """The three images with the most flood water. Grey in the label means the area was not labelled."""
    show = sorted(inside, key=lambda n: -((data[n][1] == 1) & ~data[n][2]).sum())[:3]
    blues = plt.get_cmap("Blues").copy()
    blues.set_bad("0.75")
    figure, axes = plt.subplots(len(show), 4, figsize=(12, 3 * len(show)), squeeze=False)
    for line, n in zip(axes, show):
        radar, label, _ = data[n]
        pictures = [(radar[1], "gray", "radar (VH)"), (np.ma.masked_less(label, 0), blues, "hand label (grey: not labelled)"),
                    (radar[1] < otsu(radar[1][radar[1] > -50]), blues, "Otsu cut"), (predict(net, radar), blues, "U-Net")]
        for axis, (picture, colours, title) in zip(line, pictures):
            limits = {"vmin": -28, "vmax": -8} if colours == "gray" else {"vmin": 0, "vmax": 1}
            axis.imshow(picture, cmap=colours, **limits)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
    figure.suptitle(f"{place}, a country the model never saw in training")
    figure.tight_layout()
    figure.savefig(OUT / f"{place.lower()}.png", dpi=130)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--countries", nargs="*")
    parser.add_argument("--draw", metavar="COUNTRY", help="only draw the figure again, from the saved network")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    names = [n for n in chips() if args.draw in (None, country(n))]
    with cf.ThreadPoolExecutor(12) as pool:
        data = dict(zip(names, pool.map(load, names)))
    if args.draw:
        net = UNet().to(DEVICE)
        net.load_state_dict(torch.load(OUT / f"unet_without_{args.draw}.pt", map_location=DEVICE))
        return draw(args.draw, data, names, net)
    places = sorted({country(n) for n in names})
    print({p: sum(country(n) == p for n in names) for p in places}, flush=True)

    result = {"device": DEVICE, "epochs": args.epochs, "chips": len(names), "countries": {}}
    total = {}
    for place in args.countries or places:
        inside, outside = [n for n in names if country(n) == place], [n for n in names if country(n) != place]
        # One brightness cut for all images, chosen on the other countries.
        cuts = np.arange(-24, -10, 0.5)
        cut = cuts[np.argmax([iou(sum(counts(data[n][0][1] < c, data[n][1]) for n in outside)) for c in cuts])]
        net = train(data, outside, args.epochs)
        methods = {"otsu": lambda r: r[1] < otsu(r[1][r[1] > -50]) if (r[1] > -50).any() else np.zeros(r[1].shape, bool),
                   "fixed cut": lambda r: r[1] < cut, "unet": lambda r: predict(net, r)}
        row = {"chips": len(inside)}
        for method, run in methods.items():
            calls = {n: run(data[n][0]) for n in inside}
            all_water = sum(counts(calls[n], data[n][1]) for n in inside)
            new_water = sum(counts(calls[n], data[n][1], data[n][2]) for n in inside)
            total[method] = total.get(method, 0) + np.concatenate([all_water, new_water])
            row[method] = {"iou": iou(all_water), "iou_flood_only": iou(new_water),
                           "precision": round(float(all_water[0] / max(all_water[0] + all_water[1], 1)), 3),
                           "recall": round(float(all_water[0] / max(all_water[0] + all_water[2], 1)), 3)}
        result["countries"][place] = row
        print(place, json.dumps(row), flush=True)
        (OUT / "results.json").write_text(json.dumps(result, indent=2))
        if place == "Pakistan" or len(args.countries or []) == 1:
            torch.save(net.state_dict(), OUT / f"unet_without_{place}.pt")
            draw(place, data, inside, net)
    result["all_countries"] = {m: {"iou": iou(c[:3]), "iou_flood_only": iou(c[3:])} for m, c in total.items()}
    result["mean_over_countries"] = {m: round(float(np.mean([r[m]["iou"] for r in result["countries"].values()])), 3) for m in total}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
