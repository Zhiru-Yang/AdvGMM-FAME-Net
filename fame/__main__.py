"""Run `python -m fame --help` from the repository or after installation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_scene, sha256
from .runtime import device_for, environment, seed_everything, write_json

ROOT = Path(__file__).resolve().parents[1]


def parser():
    cli = argparse.ArgumentParser(description="AdvGMM + FAME-Net reproducible experiments")
    sub = cli.add_subparsers(dest="command", required=True)
    for command in ("generate", "train", "evaluate"):
        arg = sub.add_parser(command)
        arg.add_argument("--data-dir", type=Path, default=ROOT / "data")
        arg.add_argument("--device", default="auto")
        arg.add_argument("--threads", type=int, default=1)
        arg.add_argument("--output", type=Path)
        arg.add_argument("--config", type=Path, default=ROOT / "configs/abu-airport-3.json")
        arg.add_argument("--prior", type=Path)
        arg.add_argument("--seed", type=int)
        if command in ("train", "generate"):
            arg.add_argument("--epochs", type=int, help="Override epoch count; recorded in metadata")
        if command == "generate":
            arg.add_argument("--components", type=int, help="Override automatic silhouette selection")
        if command == "train":
            arg.add_argument("--samples", type=Path, required=True)
            arg.add_argument("--batch-size", type=int)
        if command == "evaluate":
            arg.add_argument("--batch-size", type=int, default=64)
            arg.add_argument("--checkpoint", type=Path, required=True)
    return cli


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(args):
    from .engine import evaluate, train
    device = device_for(args.device)
    config = read_config(args.config)
    if getattr(args, "seed", None) is not None:
        config["seed"] = args.seed
    scene = args.data_dir / (config["dataset"] + ".mat")
    output = args.output or ROOT / "runs" / config["dataset"] / args.command
    if args.command == "generate":
        from .advgmm import generate
        if (output / "samples.npz").exists():
            raise FileExistsError(f"{output}: use a fresh output directory for generated samples")
        seed_everything(config["seed"])
        cube, mask = load_scene(scene)
        epochs = args.epochs if args.epochs is not None else config["advgmm"]["epochs"]
        prior = np.load(args.prior, allow_pickle=False).reshape(-1) if args.prior else None
        if prior is not None and (len(prior) != cube.shape[-1] or not np.isfinite(prior).all()):
            raise ValueError("External prior does not match scene bands")
        arrays, report = generate(cube, mask, device, seed=config["seed"], epochs=epochs,
                                  components=args.components, prior=prior)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "samples.npz", **arrays)
        report.update({"config": config, "epochs": epochs, "seed": config["seed"],
                       "device": str(device),
                       "scene_sha256": sha256(scene), "environment": environment(),
                       "prior_sha256": sha256(args.prior) if args.prior else None,
                       "prior_protocol": "external-normalized-prior" if args.prior else "scene-ground-truth-mean"})
        write_json(output / "generation.json", report)
    elif args.command == "train":
        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs
        if args.batch_size is not None:
            config["training"]["batch_size"] = args.batch_size
        train(config, scene, args.samples, output, device, args.prior)
    elif args.command == "evaluate":
        report = evaluate(config, scene, args.checkpoint, output, device, args.batch_size, args.prior)
        print(json.dumps(report["metrics"], indent=2))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == "__main__":
    main()
