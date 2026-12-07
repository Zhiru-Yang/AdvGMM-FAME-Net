"""Training and batched inference shared by every CLI command."""
from pathlib import Path
import time
import numpy as np
import torch
from scipy.io import savemat
from torch.utils.data import DataLoader, TensorDataset
from .data import prepare_scene, load_samples, sha256, standard
from .model import FAMENet
from .loss import legacy_ahc_loss
from .metrics import detection_scores, evaluate_map
from .runtime import seed_everything, environment, write_json
from .scheduler import GradualWarmupScheduler


def build_model(config, bands, device):
    return FAMENet(bands=bands, **config["model"]).to(device)


def load_weights(model, checkpoint, device):
    # Official weights are state dictionaries; never deserialize arbitrary objects.
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    state = payload["model"] if "model" in payload else payload
    model.load_state_dict(state, strict=True)
    return payload


@torch.no_grad()
def infer(model, cube, prior, device, batch_size=64, transform=True):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    height, width, bands = cube.shape
    pixels = cube.reshape(-1, bands, order="F")
    prior_feature = model(torch.as_tensor(prior, dtype=torch.float32, device=device).unsqueeze(1))
    reference = prior_feature.cpu().numpy()
    scores = np.empty(len(pixels), dtype=np.float64)
    # Includes the final full batch, a partial batch, and scenes smaller than a batch.
    for start in range(0, len(pixels), batch_size):
        batch = torch.as_tensor(pixels[start:start + batch_size], dtype=torch.float32, device=device).unsqueeze(1)
        features = model(batch).cpu().numpy()
        numerator = np.sum(features * reference, axis=1)
        denominator = np.sqrt(np.sum(features ** 2, axis=1)) * np.sqrt(np.sum(reference ** 2, axis=1)) + 1e-8
        scores[start:start + len(batch)] = numerator / denominator
    scores = detection_scores(scores) if transform else standard(scores).astype(np.float32)
    return scores.reshape(height, width, order="F")


def evaluate(config, scene_path, checkpoint, output, device, batch_size=64, prior_path=None):
    seed_everything(config["seed"])
    cube, mask, prior, protocol = prepare_scene(scene_path, prior_path)
    model = build_model(config, cube.shape[-1], device)
    load_weights(model, checkpoint, device)
    start = time.perf_counter()
    scores = infer(model, cube, prior, device, batch_size)
    metrics = evaluate_map(mask, scores)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    savemat(output / "detection.mat", {"detect_Pro": scores, "map": mask})
    np.save(output / "detection.npy", scores)
    report = {"dataset": config["dataset"], "config": config, "prior_protocol": protocol,
              "device": str(device),
              "prior_sha256": sha256(prior_path) if prior_path else None,
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "scene_sha256": sha256(scene_path), "metrics": metrics,
              "inference_seconds": time.perf_counter() - start, "environment": environment()}
    write_json(output / "metrics.json", report)
    return report


def train(config, scene_path, samples_path, output, device, prior_path=None):
    seed_everything(config["seed"])
    output = Path(output)
    if (output / "last.pt").exists():
        raise FileExistsError(f"{output}: use a fresh output directory to avoid mixing runs")
    output.mkdir(parents=True, exist_ok=True)
    cube, _, prior, protocol = prepare_scene(scene_path, prior_path, training=True)
    positive, negative = load_samples(samples_path, cube.shape[-1])
    settings = config["training"]
    size, epochs = settings["batch_size"], settings["epochs"]
    if size < 2 or len(positive) < size or epochs < 1:
        raise ValueError("Training requires epochs >= 1 and at least one batch with batch_size >= 2")
    # The historical Dataset consumed MixUp draws before loading cached AdvGMM samples.
    np.random.uniform(0, 0.1, cube.shape[0] * cube.shape[1])
    loader = DataLoader(TensorDataset(torch.from_numpy(positive), torch.from_numpy(negative)),
                        batch_size=size, shuffle=True, num_workers=0, drop_last=True)
    model = build_model(config, cube.shape[-1], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=2., warm_epoch=max(1, epochs // 10),
                                      after_scheduler=cosine)
    prior_tensor = torch.as_tensor(prior, dtype=torch.float32, device=device)
    start = time.perf_counter()
    history = []
    write_json(output / "run.json", {"config": config, "environment": environment(), "device": str(device),
               "prior_protocol": protocol, "scene_sha256": sha256(scene_path),
               "prior_sha256": sha256(prior_path) if prior_path else None,
               "samples_sha256": sha256(samples_path), "loss_protocol": "legacy-code"})
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for pos, neg in loader:
            inputs = torch.cat([pos.to(device), neg.to(device), prior_tensor], dim=0).unsqueeze(1)
            optimizer.zero_grad()
            loss = legacy_ahc_loss(model(inputs), size, loss_mode=settings["loss_mode"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            optimizer.step()
            total += float(loss.detach().cpu())
        scheduler.step()
        history.append({"epoch": epoch, "mean_loss": total / len(loader), "lr": optimizer.param_groups[0]["lr"]})
        print(f"FAME-Net epoch {epoch + 1}/{epochs}: loss={history[-1]['mean_loss']:.6f}", flush=True)
    torch.save(model.state_dict(), output / "last.pt")
    write_json(output / "history.json", {"epochs": history, "seconds": time.perf_counter() - start})
    return history
