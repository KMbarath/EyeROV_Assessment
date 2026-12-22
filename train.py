"""Cross-validate by person (or source file), then train the final model on all data."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import CLASSES, ActivityNet, get_transform

HEAD_EPOCHS, FINE_EPOCHS = 5, 10  # fixed in advance, never picked on test data


class Crops(Dataset):
    def __init__(self, items, train):
        self.items, self.tf = items, get_transform(train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), label


def load_items(root):
    """File names are <group>__<id>.jpg; the group is a person or a source video."""
    return [(p, label, p.stem.split("__")[0])
            for label, cls in enumerate(CLASSES)
            for p in sorted(Path(root, cls).glob("*.*"))]


def fit(items, device):
    torch.manual_seed(42)
    model = ActivityNet().to(device)
    loader = DataLoader(Crops(items, True), batch_size=16, shuffle=True, drop_last=True)
    counts = torch.tensor([sum(x[1] == c for x in items) for c in range(2)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=(len(items) / (2 * counts)).to(device))
    for epoch in range(HEAD_EPOCHS + FINE_EPOCHS):
        frozen = epoch < HEAD_EPOCHS
        if epoch == 0:
            model.features.requires_grad_(False)
            opt = torch.optim.AdamW(model.classifier.parameters(), lr=3e-3)
        if epoch == HEAD_EPOCHS:
            model.features.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        model.train()
        if frozen:
            model.features.eval()
        for x, y in loader:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    items = load_items(args.data)
    groups = sorted({x[2] for x in items})
    if len(groups) < 2:
        raise SystemExit("Need at least 2 different people or source files.")
    k = min(5, len(groups))

    total = torch.zeros(2, 2, dtype=torch.int64)
    for fold in range(k):
        held = set(groups[fold::k])
        train = [x for x in items if x[2] not in held]
        test = [x for x in items if x[2] in held]
        if len({x[1] for x in train}) < 2:
            raise SystemExit(f"Holding out {held} leaves only one class to train on.")
        model = fit(train, device)
        cm = torch.zeros(2, 2, dtype=torch.int64)
        with torch.no_grad():
            for x, y in DataLoader(Crops(test, False), batch_size=32):
                for t, p in zip(y.tolist(), model(x.to(device)).argmax(1).tolist()):
                    cm[t, p] += 1
        total += cm
        print(f"held out {sorted(held)}: {cm.trace().item()}/{len(test)} correct", flush=True)

    print(f"\nCross-validated accuracy: {total.trace().item() / total.sum().item():.3f}")
    print(f"Confusion matrix (rows = true, columns = predicted), order {CLASSES}:")
    print(total.numpy())

    torch.save(fit(items, device).state_dict(), "model.pt")
    print("Final model trained on all data: model.pt")


if __name__ == "__main__":
    main()
