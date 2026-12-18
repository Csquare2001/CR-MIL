from contextlib import nullcontext
from pathlib import Path

# Set the visible GPU before importing PyTorch. Override via environment if needed.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import dataset_npy
from models.CR_MIL import CR_MIL as create_model
from utils import (
    Instance_CE,
    LabelSmoothingCrossEntropy,
    compute_L_CRC,
    compute_L_PIC,
)


# ============================================================
# 1. Configuration
# ============================================================

MODEL_NAME = "CR-MIL-final"
DATA_ROOT = "data/data_all"
SPLIT_ROOT = "data/split_all"
DATA_SPLITS = ["12345", "23451", "34512", "45123", "51234"]
RESULT_ROOT = Path("./results_xk_xxx/fd-cau")
DRAW_ROOT = Path("./draw_kl_agg2")

BATCH_SIZE = 16
VAL_BATCH_SIZE = 3
NUM_WORKERS = 2
SEED = 42
EPOCHS = 100
LR = 1e-4
LRF = 0.01
WEIGHT_DECAY = 5e-5

LAMBDA_INSTANCE = 0.8
LAMBDA_CRC = 0.6
LAMBDA_PIC = 0.6
PSEUDO_LABEL_START = 11  # Zero-based epoch; equivalent to epoch > 10.
DRAW_START = 80
DEBUG_ANOMALY = False

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. Utilities
# ============================================================

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_loader(dataset, batch_size, shuffle):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
    )


def update_pseudo_labels(dataset, predictions):
    """Use image paths rather than shuffled DataLoader positions."""
    missing = [path for path in dataset.imgs if str(path) not in predictions]
    if missing:
        raise ValueError(f"Missing pseudo-labels for {len(missing)} images: {missing[:3]}")
    dataset.update_labels({path: predictions[str(path)] for path in dataset.imgs})


def uncertainty_weighted_loss(instance_pred, uncertainty, patch_label, criterion):
    lce = criterion(instance_pred, patch_label)
    # Align [B, N] with [B, N, 1] to prevent accidental broadcasting.
    if lce.shape == uncertainty.shape[:-1]:
        lce = lce.unsqueeze(-1)
    elif lce.ndim != 0 and lce.shape not in (uncertainty.shape, instance_pred.shape):
        raise ValueError(f"Unexpected Instance_CE shape: {lce.shape}; uncertainty: {uncertainty.shape}")
    # Preserve the original behavior if the custom criterion returns a scalar.
    return (torch.exp(-uncertainty) * lce).mean()


def save_scores(path, names, scores, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "score", "label"])
        writer.writerows(zip(names, scores, labels))


# ============================================================
# 3. Training for one epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, criteria, draw_path=None):
    model.train()
    loss_bag_fn, loss_instance_fn, loss_crc_fn, loss_pic_fn = criteria
    totals = dict(loss=0.0, bag=0.0, instance=0.0, crc=0.0, pic=0.0)
    predictions = {}
    num_samples = 0

    if draw_path is not None:
        draw_path.parent.mkdir(parents=True, exist_ok=True)
    context = draw_path.open("w", encoding="utf-8") if draw_path else nullcontext()

    with context as draw_file:
        for data, label, img_path, patch_label, _ in tqdm(loader, desc="Train"):
            data = data.to(DEVICE, non_blocking=True)
            label = label.to(DEVICE, dtype=torch.long, non_blocking=True).reshape(-1)
            patch_label = patch_label.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # Forward propagation
            instance_pred, uncertainty, ConScore, topk_indices, F_re, F_co, bag_pred = model(data)

            # IPR: preserve the original uncertainty weighting and soft pseudo-labels.
            loss_instance = uncertainty_weighted_loss(
                instance_pred, uncertainty, patch_label, loss_instance_fn
            )
            pseudo_label = instance_pred[..., 1].detach().cpu()
            for index, path in enumerate(img_path):
                predictions[str(path)] = pseudo_label[index:index + 1].numpy().copy()

            # CBE: revised CRC and PIC classifier interfaces.
            loss_bag = loss_bag_fn(bag_pred, label)
            loss_crc = loss_crc_fn(F_co, label, model.bag_classification_co)
            loss_pic = loss_pic_fn(
                F_re, F_co, model.bag_classification_re, model.bag_classification
            )

            loss = (
                loss_bag
                + LAMBDA_INSTANCE * loss_instance
                + LAMBDA_CRC * loss_crc
                + LAMBDA_PIC * loss_pic
            )

            loss.backward()
            optimizer.step()

            batch_size = label.numel()
            num_samples += batch_size
            for key, value in zip(totals, (loss, loss_bag, loss_instance, loss_crc, loss_pic)):
                totals[key] += value.item() * batch_size

            if draw_file is not None:
                uncertainty_cpu = uncertainty.detach().cpu()
                patch_label_cpu = patch_label.detach().cpu()
                for index, path in enumerate(img_path):
                    draw_file.write(
                        f"Training data: {path}\n"
                        f"label matrix: {patch_label_cpu[index]}\n"
                        f"preds matrix: {pseudo_label[index]}\n"
                        f"uncertainty matrix: {uncertainty_cpu[index]}\n"
                        + "-" * 70 + "\n"
                    )

    if num_samples == 0:
        raise ValueError("Training dataset is empty.")
    return {key: value / num_samples for key, value in totals.items()}, predictions


# ============================================================
# 4. Patient-level validation
# ============================================================

@torch.no_grad()
def val(model, loader, criterion):
    """Aggregate mutation probabilities by patient ID (dataset's fifth field).

    The original script assumed each consecutive three slices was one patient.
    This version requires the fifth field to be a stable patient identifier.
    """
    model.eval()
    patients = {}
    loss_total, num_samples = 0.0, 0

    for data, label, _, _, patient_names in loader:
        data = data.to(DEVICE, non_blocking=True)
        label = label.to(DEVICE, dtype=torch.long, non_blocking=True).reshape(-1)
        *_, bag_pred = model(data)
        probs = F.softmax(bag_pred, dim=-1)[:, 1].cpu().numpy()
        labels = label.cpu().numpy()

        if not np.isfinite(probs).all():
            raise FloatingPointError("Non-finite validation probabilities.")

        loss_total += criterion(bag_pred, label).item() * len(labels)
        num_samples += len(labels)

        for name, prob, target in zip(patient_names, probs, labels):
            name = str(name)
            entry = patients.setdefault(name, {"label": int(target), "scores": []})
            if entry["label"] != int(target):
                raise ValueError(f"Conflicting labels for patient ID {name!r}.")
            entry["scores"].append(float(prob))

    if not patients:
        raise ValueError("Validation dataset is empty.")

    # Fail explicitly if dataset IDs do not support the original three-slice protocol.
    invalid = [(name, len(entry["scores"])) for name, entry in patients.items()
               if len(entry["scores"]) != 3]
    if invalid:
        raise ValueError(
            "Expected three slices per patient. Check dataset_npy's fifth field "
            f"and patient grouping: {invalid[:5]}"
        )

    names = list(patients)
    scores = np.asarray([np.mean(patients[name]["scores"]) for name in names])
    labels = np.asarray([patients[name]["label"] for name in names])
    # Matches argmax of two-class probabilities: ties predict class 0.
    preds = (scores > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    metrics = {
        "auc": roc_auc_score(labels, scores) if np.unique(labels).size == 2 else float("nan"),
        "acc": (tn + tp) / len(labels),
        "sens": tp / (tp + fn) if tp + fn else float("nan"),
        "spec": tn / (tn + fp) if tn + fp else float("nan"),
        "loss": loss_total / num_samples,
    }
    return metrics, names, scores, labels


# ============================================================
# 5. Cross-validation
# ============================================================

def train():
    torch.autograd.set_detect_anomaly(DEBUG_ANOMALY)
    print(f"Device: {DEVICE}")
    metric_names = ("auc", "acc", "sens", "spec")

    for fold, split in enumerate(DATA_SPLITS, start=1):
        setup_seed(SEED)
        print(f"\n{'=' * 20} Fold {fold}: {split} {'=' * 20}")

        train_data = dataset_npy(DATA_ROOT, SPLIT_ROOT, split, is_transform=True, train=True)
        eval_loaders = {
            key: build_loader(
                dataset_npy(DATA_ROOT, SPLIT_ROOT, split, is_transform=False, **flags),
                VAL_BATCH_SIZE, shuffle=False,
            )
            for key, flags in (("va", {"val": True}), ("fy", {"test3": True}), ("pub", {"test1": True}))
        }

        # The original script exposed one GPU only; DataParallel is unnecessary.
        model = create_model().to(DEVICE)
        criteria = tuple(cls().to(DEVICE) for cls in (
            LabelSmoothingCrossEntropy, Instance_CE, compute_L_CRC, compute_L_PIC,
        ))
        optimizer = torch.optim.Adam(
            (p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda e: (1 + math.cos(e * math.pi / EPOCHS)) / 2 * (1 - LRF) + LRF,
        )

        result_dir = RESULT_ROOT / f"{MODEL_NAME}-{BATCH_SIZE}-{LR}-{SEED}" / split
        result_dir.mkdir(parents=True, exist_ok=True)
        csv_path = result_dir / f"{MODEL_NAME}-{BATCH_SIZE}-{LR}-{SEED}-1.csv"
        predictions = {}

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["epoch"] + [f"{key}_{m}" for key in eval_loaders for m in metric_names])

            for epoch in range(EPOCHS):
                if epoch >= PSEUDO_LABEL_START:
                    update_pseudo_labels(train_data, predictions)

                # Rebuild workers so updated pseudo-labels are visible to the dataset.
                train_loader = build_loader(train_data, BATCH_SIZE, shuffle=True)
                draw_path = (
                    DRAW_ROOT / MODEL_NAME / split / f"epoch_{epoch}_output.txt"
                    if epoch >= DRAW_START else None
                )
                train_metrics, predictions = train_one_epoch(
                    model, train_loader, optimizer, criteria, draw_path
                )
                print(f"Epoch {epoch:03d} | lr={optimizer.param_groups[0]['lr']:.6g} | "
                      + " | ".join(f"{k}={v:.4f}" for k, v in train_metrics.items()))
                scheduler.step()

                row = [epoch]
                # Preserve original per-epoch exports for all three cohorts.
                # Do not use external cohorts to select hyperparameters or epochs.
                for key, loader in eval_loaders.items():
                    metrics, names, scores, labels = val(model, loader, criteria[0])
                    print(f"{key}: " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
                    row.extend(metrics[m] for m in metric_names)
                    score_path = result_dir / key / f"{BATCH_SIZE}-{LR}-{SEED}-{epoch}{key}_score.csv"
                    save_scores(score_path, names, scores, labels)

                writer.writerow(row)
                file.flush()


if __name__ == "__main__":
    train()