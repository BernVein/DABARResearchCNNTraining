import copy
import random

import cv2
import numpy as np
import torch
from timm.utils import ModelEmaV3
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import RawMaterialDataset
from model import FlipAverage, RawMatCNN
from utils.augment import LAMP_TESTS
from utils.labels import parse_label
from utils.preprocess import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILES,
    GRID_SIZE,
    INPUT_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    RADIUS,
    normalize_images,
    prepare_photo,
)
from utils.pth_to_onnx import export

SEED = 67


def make_loader(dataset, batch_size, shuffle, workers=0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        pin_memory=True,
    )


def to_device(whole, patches, target, device):
    whole = normalize_images(whole.to(device, non_blocking=True))
    patches = normalize_images(patches.to(device, non_blocking=True))
    return whole, patches, target.to(device, non_blocking=True)


@torch.no_grad()
def cache_features(model, dataset, device):
    if len(dataset) == 0:
        raise ValueError("Cannot cache an empty dataset")

    model.eval()
    features, targets = [], []

    for whole, patches, _, target in make_loader(dataset, 8, shuffle=False):
        whole, patches, target = to_device(whole, patches, target, device)

        with torch.amp.autocast("cuda"):
            combined = model.extract_features(whole, patches)

        features.append(combined.float())
        targets.append(target)

    features = torch.cat(features)
    targets = torch.cat(targets)

    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError("Nonfinite cached features or targets")

    return features, targets


@torch.no_grad()
def predict(model, loader, device, flip_average=False):
    model.eval()
    net = FlipAverage(model) if flip_average else model
    predictions, targets = [], []

    for whole, patches, _, target in loader:
        whole, patches, target = to_device(whole, patches, target, device)

        with torch.amp.autocast("cuda"):
            predictions.append(net(whole, patches).float())
        targets.append(target)

    return torch.cat(predictions), torch.cat(targets)


def score_validation(prediction, val_y, loss_function, classification):
    """Returns (score to minimise, metrics for the checkpoint, progress text)."""
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Nonfinite validation predictions")

    if classification:
        val_loss = loss_function(prediction, val_y).item()
        accuracy = (prediction.argmax(dim=1) == val_y).float().mean().item()
        metrics = {
            "loss": val_loss,
            "accuracy": accuracy,
        }
        text = f"loss {val_loss:.4f} | accuracy {accuracy:.2%}"
        return val_loss, metrics, text

    errors = prediction - val_y
    rmse = errors.square().mean().sqrt().item()
    mae = errors.abs().mean().item()
    metrics = {
        "rmse": rmse,
        "mae": mae,
    }
    text = f"RMSE {rmse:.3f} | MAE {mae:.3f}"
    return rmse, metrics, text


def score_per_label(prediction, target, labels, label_keys, classification):
    """Prints and returns the score of each folder label (e.g. rice_hull_milled_5) on its own.
    Regression: photos, average prediction, RMSE and MAE for each output.
    Classification: photos and accuracy. `labels` must be in the same order as the predictions."""
    prediction, target = prediction.float().cpu(), target.cpu()
    labels = list(labels)
    if classification:
        order = sorted(set(labels))
    else:
        order = sorted(set(labels), key=lambda label: [parse_label(label)[key] for key in label_keys])

    results = {}
    for label in order:
        rows = torch.tensor([value == label for value in labels])
        count = int(rows.sum())
        if classification:
            accuracy = (prediction[rows].argmax(dim=1) == target[rows]).float().mean().item()
            results[label] = {"photos": count, "accuracy": accuracy}
            print(f"    {label:30s} {count:4d} photos | accuracy {accuracy:.2%}")
            continue

        results[label] = {}
        errors = prediction[rows] - target[rows]
        for k, key in enumerate(label_keys):
            average = prediction[rows, k].mean().item()
            rmse = errors[:, k].square().mean().sqrt().item()
            mae = errors[:, k].abs().mean().item()
            results[label][key] = {"photos": count, "average": average, "rmse": rmse, "mae": mae}
            name = label if len(label_keys) == 1 else f"{label} [{key}]"
            print(f"    {name:30s} {count:4d} photos | average {average:6.2f} | RMSE {rmse:.3f} | MAE {mae:.3f}")
    return results


def save_checkpoint(model, epochs, results, lamp_results, label_keys, train_data, val_data):
    torch.save({
        "config.TASK": config.TASK,
        "state_dict": model.state_dict(),
        "num_outputs": len(label_keys),
        "label_keys": list(label_keys),
        "epochs": epochs,
        "results": results,  # validation / testing metrics, with flip averaging if it is on
        "lamp_check": lamp_results,
        "fine_tuned": config.FINE_TUNE,
        "weights": "ema" if config.FINE_TUNE else "best_validation_epoch",
        "ema_decay": config.EMA_DECAY if config.FINE_TUNE else None,
        "flip_average": config.FLIP_AVERAGE,
        "views": "patches",
        "pooling": "equal_mean_population_std",
        "preprocessing": f"clahe_lab_l clip {CLAHE_CLIP_LIMIT} tiles {CLAHE_TILES}",
        "input_size": INPUT_SIZE,
        "grid_size": GRID_SIZE,
        "crop_radius": RADIUS,
        "normalization_mean": NORMALIZATION_MEAN,
        "normalization_std": NORMALIZATION_STD,
        "train_records": train_data.images.to_dict("records"),
        "validation_records": val_data.images.to_dict("records"),
        "seed": SEED,
    }, config.PTH_MODEL_OUTPUT_LOCATION)


def train_head(model, train_data, val_data, loss_function, classification, device):
    """Frozen network: compute features once, then train only the head on them.
    Returns the head weights from the epoch with the lowest validation score."""
    print("Caching training features...", flush=True)
    train_x, train_y = cache_features(model, train_data, device)

    print("Caching validation features...", flush=True)
    val_x, val_y = cache_features(model, val_data, device)
    print("Feature shapes:", train_x.shape, val_x.shape, flush=True)

    optimizer = torch.optim.Adam(
        model.head.parameters(), lr=1e-3, weight_decay=1e-4,
    )
    best_score, best_state = float("inf"), None

    progress = tqdm(range(config.EPOCHS), desc="Training", unit="epoch")
    for epoch in progress:
        model.train()
        order = torch.randperm(len(train_x), device=device)
        loss_sum = torch.zeros((), device=device)

        for indices in order.split(config.BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.head(train_x[indices])
            loss = loss_function(prediction, train_y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")

            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(indices)

        model.eval()
        with torch.no_grad():
            prediction = model.head(val_x)

        score, _, text = score_validation(prediction, val_y, loss_function, classification)
        progress.set_postfix_str(f"Train loss: {(loss_sum / len(train_x)).item():.4f} | Val {text}")
        if score < best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


def random_turn(whole, patches):
    # The material has no orientation: flip and rotate every view of the batch the same way.
    if torch.rand(()) < 0.5:
        whole, patches = whole.flip(-1), patches.flip(-1)
    turns = int(torch.randint(4, ()))
    return torch.rot90(whole, turns, (-2, -1)), torch.rot90(patches, turns, (-2, -1))


def fine_tune(model, train_data, val_data, loss_function, classification, device):
    """Returns the running average (EMA) of the weights after the last epoch."""
    if not classification:
        # Start the head at the average training label so early steps do not
        # push large errors back into the pretrained layers.
        targets = torch.tensor([
            [parse_label(label)[key] for key in train_data.label_keys]
            for label in train_data.images["label"]
        ])
        with torch.no_grad():
            model.head[-1].bias.copy_(targets.mean(dim=0))

    workers = config.FINE_TUNE_WORKERS
    train_loader = make_loader(train_data, config.FINE_TUNE_BATCH_SIZE, shuffle=True, workers=workers)
    # Validation is small; extra workers would only cost RAM.
    val_loader = make_loader(val_data, config.FINE_TUNE_BATCH_SIZE, shuffle=False)

    learning_rates = [config.FINE_TUNE_ENCODER_LR, config.FINE_TUNE_HEAD_LR]
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": learning_rates[0]},
        {"params": model.head.parameters(), "lr": learning_rates[1]},
    ], weight_decay=1e-4)
    # Short warm-up, then a smooth decay to almost zero by the last step.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rates,
        total_steps=config.FINE_TUNE_EPOCHS * len(train_loader),
        pct_start=0.15,
    )
    scaler = torch.amp.GradScaler("cuda")
    # Running average of the weights, updated every step; it is what gets saved.
    ema = ModelEmaV3(model, decay=config.EMA_DECAY, use_warmup=True)
    step = 0

    progress = tqdm(range(config.FINE_TUNE_EPOCHS), desc="Fine-tuning", unit="epoch")
    for epoch in progress:
        model.train()
        loss_sum = torch.zeros((), device=device)

        for whole, patches, _, target in train_loader:
            whole, patches, target = to_device(whole, patches, target, device)
            whole, patches = random_turn(whole, patches)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                prediction = model(whole, patches)
            loss = loss_function(prediction.float(), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            ema.update(model, step=step)
            loss_sum += loss.detach() * len(target)

        # Shown only to follow the run; nothing is picked by it.
        prediction, val_y = predict(ema.module, val_loader, device)
        _, _, text = score_validation(prediction, val_y, loss_function, classification)
        progress.set_postfix_str(f"Train loss: {(loss_sum / len(train_data)).item():.4f} | Val (EMA) {text}")

    return ema.module


def target_of(data, label):
    if data.task == "classification":
        return torch.tensor(data.class_to_idx[label], dtype=torch.long)
    values = parse_label(label)
    return torch.tensor([values[key] for key in data.label_keys], dtype=torch.float32)


@torch.no_grad()
def lamp_check(model, data, loss_function, classification, device):
    """Re-lights each held-out photo with fixed lamps (utils.augment.LAMP_TESTS), runs the full
    pipeline on it (CLAHE, crop, patches) and scores the model under each lamp."""
    model.eval()
    net = FlipAverage(model) if config.FLIP_AVERAGE else model
    lights = list(LAMP_TESTS)
    predictions = {light: [] for light in lights}
    targets = []

    for path, label in tqdm(list(zip(data.images["image_path"], data.images["label"])),
                            desc="Lamp check", unit="photo"):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        patches = []
        for light in lights:
            _, views, _ = prepare_photo(LAMP_TESTS[light](rgb))
            patches.append(np.stack(views))
        patches = torch.from_numpy(np.stack(patches)).permute(0, 1, 4, 2, 3).to(device)
        patches = normalize_images(patches)
        whole = torch.zeros(len(lights), 3, INPUT_SIZE, INPUT_SIZE, device=device)  # not used by the model

        with torch.amp.autocast("cuda"):
            output = net(whole, patches).float().cpu()
        for light, value in zip(lights, output):
            predictions[light].append(value)
        targets.append(target_of(data, label))

    targets = torch.stack(targets)
    results, scores = {}, {}
    print(f"\nLamp check on {len(targets)} held-out photos:")
    for light in lights:
        score, metrics, text = score_validation(torch.stack(predictions[light]), targets, loss_function, classification)
        results[light], scores[light] = metrics, score
        print(f"  {light:7s} {text}")

    worst = max(lights, key=scores.get)
    if not classification and scores[worst] > 1.5 * scores["normal"]:
        print(f"WARNING: lamp-sensitive. Under '{worst}' the RMSE is {scores[worst]:.2f} vs "
              f"{scores['normal']:.2f} in normal light: lamp colour is being read as adulterant.")
    return results


def train():
    config.check_config()

    classification = config.TASK == "classification"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark = True

    torch.set_num_threads(4)
    device = torch.device("cuda")

    def load(split):
        return RawMaterialDataset(config.MANIFEST_FILENAME, split, task=config.TASK, prepared_root=config.PREPROCESSED_DATASET_DIR)

    train_data, val_data, test_data = load("training"), load("validation"), load("testing")
    label_keys = train_data.label_keys

    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("Training and validation splits must both contain images")

    # Case: when a class has empty dataset
    if classification:
        if len(label_keys) < 2:
            raise ValueError("Classification needs at least two classes")
        missing = set(label_keys) - set(train_data.images["label"])
        if missing:
            raise ValueError(f"Classes missing from training: {sorted(missing)}")

    model = RawMatCNN(
        num_outputs=len(label_keys),
        freeze_encoder=not config.FINE_TUNE,
    ).to(device)

    print("Task:", config.TASK, flush=True)
    print("Mode:", "fine-tune whole network" if config.FINE_TUNE else "frozen network, head only", flush=True)
    print("Label order:", label_keys, flush=True)
    print("GPU:", torch.cuda.get_device_name(device), flush=True)

    # Classification uses integer targets and raw class scores.
    loss_function = (
        nn.CrossEntropyLoss() if classification else nn.SmoothL1Loss(beta=5.0)
    )

    config.PTH_MODEL_OUTPUT_LOCATION.parent.mkdir(parents=True, exist_ok=True)
    config.ONNX_MODEL_OUTPUT_LOCATION.parent.mkdir(parents=True, exist_ok=True)

    if config.FINE_TUNE:
        final = fine_tune(model, train_data, val_data, loss_function, classification, device)
        epochs = config.FINE_TUNE_EPOCHS
    else:
        final = train_head(model, train_data, val_data, loss_function, classification, device)
        epochs = config.EPOCHS

    # Final scores, with flip averaging when it is on (as the exported model runs).
    results = {"per_label": {}}
    flips = " (8-way flip average)" if config.FLIP_AVERAGE else ""
    print(f"\nFinal model{flips}:")
    for split, data in (("validation", val_data), ("testing", test_data)):
        if len(data) == 0:
            continue
        loader = make_loader(data, config.FINE_TUNE_BATCH_SIZE, shuffle=False)
        prediction, target = predict(final, loader, device, flip_average=config.FLIP_AVERAGE)
        _, results[split], text = score_validation(prediction, target, loss_function, classification)
        print(f"  {split:10s} {len(data)} photos | {text}")
        # Held-out splits have one sample per photo, in the order of data.images.
        results["per_label"][split] = score_per_label(
            prediction, target, data.images["label"], label_keys, classification)

    lamp_results = None
    if config.LAMP_CHECK:
        held_out = test_data if len(test_data) else val_data
        lamp_results = lamp_check(final, held_out, loss_function, classification, device)

    save_checkpoint(final, epochs, results, lamp_results, label_keys, train_data, val_data)
    print(f"Checkpoint: {config.PTH_MODEL_OUTPUT_LOCATION}")

    export(checkpoint=config.PTH_MODEL_OUTPUT_LOCATION, output=config.ONNX_MODEL_OUTPUT_LOCATION)


if __name__ == "__main__":
    train()
