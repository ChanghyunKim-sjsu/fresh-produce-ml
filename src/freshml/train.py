"""Train one configuration and keep the best checkpoint by validation macro-F1.

The test split is never read here.

Usage:
    python -m freshml.train configs/baseline.yaml
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from freshml.data import FRESHNESS, PRODUCE, ProduceDataset
from freshml.models import build_model
from freshml.transforms import build_transform
from freshml.utils import get_device, set_seed


def make_loader(config: dict, split: str) -> DataLoader:
    training = split == "train"
    augmentation = config["augmentation"] if training else "none"
    dataset = ProduceDataset(
        config["split_file"], config["image_root"], split,
        build_transform(config["image_size"], augmentation),
    )
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=training,
        num_workers=config["num_workers"],
        persistent_workers=config["num_workers"] > 0,
        generator=torch.Generator().manual_seed(config["seed"]),
    )


def class_weights(labels, classes: int) -> torch.Tensor:
    """Inverse-frequency weights; they average 1 over the training images."""
    counts = torch.bincount(torch.as_tensor(labels), minlength=classes).float()
    return counts.sum() / (classes * counts.clamp(min=1))


def run_epoch(model, loader, device, config, optimizer=None, scheduler=None,
              stage_weights=None) -> dict:
    """One pass over ``loader``; trains when an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    smoothing = config["label_smoothing"]
    criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
    stage_criterion = nn.CrossEntropyLoss(weight=stage_weights, label_smoothing=smoothing)

    total_loss, seen = 0.0, 0
    truth = {"freshness": [], "produce": []}
    predicted = {"freshness": [], "produce": []}
    for images, freshness, produce in loader:
        images = images.to(device)
        freshness, produce = freshness.to(device), produce.to(device)
        with torch.set_grad_enabled(training):
            freshness_logits, produce_logits = model(images)
            loss = stage_criterion(freshness_logits, freshness)
            loss = loss + config["produce_loss_weight"] * criterion(produce_logits, produce)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        total_loss += loss.item() * len(images)
        seen += len(images)
        truth["freshness"] += freshness.tolist()
        truth["produce"] += produce.tolist()
        predicted["freshness"] += freshness_logits.argmax(1).tolist()
        predicted["produce"] += produce_logits.argmax(1).tolist()

    result = {"loss": total_loss / seen}
    for task, labels in (("freshness", FRESHNESS), ("produce", PRODUCE)):
        indices = list(range(len(labels)))
        result[f"{task}_accuracy"] = accuracy_score(truth[task], predicted[task])
        result[f"{task}_macro_f1"] = f1_score(
            truth[task], predicted[task], labels=indices, average="macro", zero_division=0
        )
        result[f"{task}_confusion"] = confusion_matrix(
            truth[task], predicted[task], labels=indices
        ).tolist()
    # The shelf-life lookup is right only when both predictions are right.
    result["shelf_life_accuracy"] = sum(
        f == pf and p == pp
        for f, pf, p, pp in zip(
            truth["freshness"], predicted["freshness"], truth["produce"], predicted["produce"]
        )
    ) / seen
    return result


def train(config: dict, run_dir: Path) -> dict:
    set_seed(config["seed"])
    device = get_device()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    train_loader, val_loader = make_loader(config, "train"), make_loader(config, "val")
    model = build_model(config["model"], config["pretrained"], config["dropout"]).to(device)
    if config.get("freeze_backbone", False):
        model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["learning_rate"],
        total_steps=config["epochs"] * len(train_loader),
        pct_start=0.1,
    )
    writer = SummaryWriter(run_dir / "tensorboard")

    stage_weights = None
    if config.get("class_weighting", False):
        labels = [FRESHNESS.index(name) for name in train_loader.dataset.table["freshness"]]
        stage_weights = class_weights(labels, len(FRESHNESS)).to(device)
        print(f"freshness class weights: {[round(w, 3) for w in stage_weights.tolist()]}")

    best, history, stale = None, [], 0
    for epoch in range(1, config["epochs"] + 1):
        started = time.time()
        train_result = run_epoch(model, train_loader, device, config, optimizer, scheduler,
                                 stage_weights)
        val_result = run_epoch(model, val_loader, device, config,
                               stage_weights=stage_weights)

        row = {"epoch": epoch, "seconds": round(time.time() - started, 1)}
        for split, result in (("train", train_result), ("val", val_result)):
            for name, value in result.items():
                if not name.endswith("confusion"):
                    row[f"{split}_{name}"] = value
                    writer.add_scalar(f"{name}/{split}", value, epoch)
        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch {epoch:3d}  {row['seconds']:5.1f}s  "
            f"train loss {train_result['loss']:.3f}  val loss {val_result['loss']:.3f}  "
            f"val freshness F1 {val_result['freshness_macro_f1']:.3f}  "
            f"val produce F1 {val_result['produce_macro_f1']:.3f}",
            flush=True,
        )

        if best is None or val_result["freshness_macro_f1"] > best["freshness_macro_f1"]:
            best, stale = {"epoch": epoch, **val_result}, 0
            torch.save({"model": model.state_dict(), "config": config}, run_dir / "best.pt")
            (run_dir / "val_metrics.json").write_text(json.dumps(best, indent=2))
        else:
            stale += 1
            if stale >= config["patience"]:
                print(f"early stop: no improvement for {stale} epochs")
                break
    writer.close()
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--run-dir", type=Path, help="default: runs/<config name>")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.epochs:
        config["epochs"] = args.epochs
    best = train(config, args.run_dir or Path("runs") / args.config.stem)
    print(
        f"best epoch {best['epoch']}: val freshness macro-F1 {best['freshness_macro_f1']:.3f}, "
        f"accuracy {best['freshness_accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
