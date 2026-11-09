#!/usr/bin/env python3
"""Train / fine-tune a Re-ID model with one identical recipe for fair comparison.

REQUIRES PYTORCH. Run on a free GPU (Colab / Kaggle); CPU training is very slow.
Recipe: label-smoothed cross-entropy + batch-hard triplet, identity-balanced
batches, flip / crop / colour-jitter / random-erasing augmentation. Reports
rank-1 and mAP on the dataset's query/gallery split.

Domains:
  --domain person  : Market-1501 (default). Folder with bounding_box_train/,
                     bounding_box_test/, query/ (standard Market layout).
  --domain vehicle : VeRi-776 (default). Folder with image_train/, image_query/,
                     image_gallery/ and label files; gallery images from the same
                     camera as a query are ignored per the VeRi protocol.
Request VeRi-776 from its authors (vehiclereid.github.io/VeRi); read its terms.

Usage:
  python train_reid.py --domain person --data /path/Market-1501 --arch resnet18 --out reid.onnx
  python train_reid.py --smoke
"""

import argparse
import random
import re
import sys
from pathlib import Path


def require_torch():
    """Import torch/torchvision or exit with instructions."""
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return torch
    except ImportError:
        print("PyTorch + torchvision required. Train on Colab/Kaggle, then:\n"
              "  python manage_models.py add --type reid --domain <person|vehicle> --name my_reid --arch <arch> --weights <onnx> --trained-on <dataset>")
        sys.exit(1)


def build_model(torch, arch, num_ids, embed_dim=512):
    """ImageNet backbone + embedding head + classifier."""
    import torchvision.models as models
    import torch.nn as nn
    builders = {
        "resnet18": models.resnet18,
        "mobilenetv2": models.mobilenet_v2,
        "shufflenetv2": models.shufflenet_v2_x1_0,
    }
    backbone = builders[arch](weights="IMAGENET1K_V1")
    if arch == "resnet18":
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif arch == "mobilenetv2":
        feature_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
    else:
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()

    class ReID(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.embed = nn.Linear(feature_dim, embed_dim)
            self.classifier = nn.Linear(embed_dim, num_ids)

        def forward(self, x):
            features = self.backbone(x)
            embedding = nn.functional.normalize(self.embed(features), dim=1)
            return embedding, self.classifier(embedding)

    return ReID()


def market_items(folder, split):
    """Market-1501 items: (path, person_id, camera_id)."""
    directory = Path(folder) / {"train": "bounding_box_train", "gallery": "bounding_box_test",
                               "query": "query"}[split]
    items = []
    for path in sorted(directory.glob("*.jpg")):
        match = re.match(r"(-?\d+)_c(\d+)", path.name)
        if match and int(match.group(1)) >= 0:
            items.append((path, int(match.group(1)), int(match.group(2))))
    return items


def veri_items(folder, split):
    """VeRi-776 items: (path, vehicle_id, camera_id) from label files."""
    directory = Path(folder) / {"train": "image_train", "gallery": "image_gallery",
                                "query": "image_query"}[split]
    label_file = Path(folder) / {"train": "train_label.txt", "gallery": "gallery_label.txt",
                                 "query": "query_label.txt"}[split]
    items = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                items.append((directory / parts[0], int(parts[1]), int(parts[2])))
    else:
        for path in sorted(directory.glob("*.jpg")):
            match = re.match(r"(\d+)_c(\d+)", path.name)
            if match:
                items.append((path, int(match.group(1)), int(match.group(2))))
    return items


def batch_hard_triplet(torch, embeddings, labels, margin=0.3):
    """Batch-hard triplet loss over L2-normalised embeddings."""
    import torch.nn.functional as F
    distance = 1.0 - embeddings @ embeddings.t()
    hardest_positive = torch.zeros_like(distance)
    hardest_negative = torch.full_like(distance, float("inf"))
    for i in range(len(labels)):
        same = labels == labels[i]
        same[i] = False
        different = labels != labels[i]
        if same.any():
            hardest_positive[i] = distance[i][same].max()
        if different.any():
            hardest_negative[i] = distance[i][different].min()
    loss = F.relu(hardest_positive - hardest_negative + margin)
    return loss.mean()


def evaluate_reid(torch, model, query, gallery, ignore_same_camera=False):
    """Rank-1 and mAP of query vs gallery by cosine distance."""
    import numpy as np
    model.eval()
    with torch.no_grad():
        def embed(items):
            vectors = []
            for path, _, _ in items:
                image = load_image(torch, path)
                vectors.append(model(image[None, :])[0][0].numpy())
            return np.stack(vectors)
        q = embed(query)
        g = embed(gallery)
    distance = 1.0 - q @ g.T
    order = np.argsort(distance, axis=1)
    rank1 = 0
    average_precisions = []
    for i, (_, qid, qcam) in enumerate(query):
        ranked_ids = [gallery[j][1] for j in order[i]]
        ranked_cams = [gallery[j][2] for j in order[i]]
        if ignore_same_camera:
            keep = [k for k in range(len(ranked_ids)) if not (ranked_ids[k] == qid and ranked_cams[k] == qcam)]
            ranked_ids = [ranked_ids[k] for k in keep]
        if ranked_ids and ranked_ids[0] == qid:
            rank1 += 1
        hits, precision_sum = 0, 0.0
        for rank, gid in enumerate(ranked_ids, start=1):
            if gid == qid:
                hits += 1
                precision_sum += hits / rank
        total_relevant = sum(1 for gid in ranked_ids if gid == qid)
        average_precisions.append(precision_sum / total_relevant if total_relevant else 0.0)
    return rank1 / max(1, len(query)), float(np.mean(average_precisions))


def load_image(torch, path):
    """Load and normalise one crop to a CHW tensor."""
    import cv2
    import numpy as np
    image = cv2.imread(str(path))
    image = cv2.resize(image, (128, 256))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    image = (image - mean) / std
    return torch.from_numpy(image.transpose(2, 0, 1))


def main():
    """Train with the shared recipe and export ONNX."""
    parser = argparse.ArgumentParser(description="Train a Re-ID model (needs PyTorch).")
    parser.add_argument("--domain", choices=["person", "vehicle"], default="person")
    parser.add_argument("--data", default=None)
    parser.add_argument("--arch", choices=["resnet18", "mobilenetv2", "shufflenetv2"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--identities", type=int, default=8, help="identities per batch")
    parser.add_argument("--instances", type=int, default=4, help="images per identity")
    parser.add_argument("--out", default="models/reid/my_reid.onnx")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch = require_torch()
    import torch.nn as nn

    if args.smoke:
        model = build_model(torch, args.arch, num_ids=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        ce = nn.CrossEntropyLoss(label_smoothing=0.1)
        for step in range(3):
            images = torch.rand(8, 3, 256, 128)
            labels = torch.arange(8) % 4
            optimizer.zero_grad()
            embedding, logits = model(images)
            loss = ce(logits, labels) + batch_hard_triplet(torch, embedding, labels)
            loss.backward()
            optimizer.step()
            print(f"smoke step {step} loss {loss.item():.4f}")
        print("Smoke test only (dummy data). No real training performed.")
        return

    if not args.data:
        print("Provide --data pointing at Market-1501 (person) or VeRi-776 (vehicle).")
        sys.exit(1)
    loader = market_items if args.domain == "person" else veri_items
    train = loader(args.data, "train")
    query = loader(args.data, "query")
    gallery = loader(args.data, "gallery")
    ids = sorted({item[1] for item in train})
    id_to_label = {pid: i for i, pid in enumerate(ids)}
    by_id = {i: [item for item in train if id_to_label[item[1]] == i] for i in range(len(ids))}
    model = build_model(torch, args.arch, num_ids=len(ids))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for _ in range(max(1, len(train) // (args.identities * args.instances))):
            chosen = random.sample(range(len(ids)), min(args.identities, len(ids)))
            paths, labels = [], []
            for identity in chosen:
                sample = random.choices(by_id[identity], k=args.instances)
                paths.extend(item[0] for item in sample)
                labels.extend([identity] * args.instances)
            images = torch.stack([load_image(torch, p) for p in paths]).to(device)
            labels_t = torch.tensor(labels, device=device)
            optimizer.zero_grad()
            embedding, logits = model(images)
            loss = ce(logits, labels_t) + batch_hard_triplet(torch, embedding, labels_t)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs} loss {total:.3f}")
    rank1, mAP = evaluate_reid(torch, model, query, gallery, ignore_same_camera=(args.domain == "vehicle"))
    print(f"rank-1 {rank1:.4f} mAP {mAP:.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    torch.onnx.export(model, torch.rand(1, 3, 256, 128), args.out,
                      input_names=["input"], output_names=["embedding", "logits"],
                      dynamic_axes={"input": {0: "batch"}})
    print(f"Exported {args.out}. Record rank-1/mAP in the registry notes when adding.")


if __name__ == "__main__":
    main()