"""Validated MAT/NPZ input, global normalization."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def standard(array):
    array = np.asarray(array)
    low, high = array.min(), array.max()
    return np.zeros_like(array) if low == high else (array - low) / (high - low)


def load_scene(path):
    """Return the original H x W x L cube and binary H x W mask; never guess axes."""
    mat = loadmat(path)
    if "data" not in mat or "map" not in mat:
        raise ValueError(f"{path}: MAT file must contain data and map")
    cube, mask = np.asarray(mat["data"]), np.asarray(mat["map"])
    if cube.ndim != 3 or mask.shape != cube.shape[:2]:
        raise ValueError(f"{path}: expected H x W x L data and H x W map")
    if not np.isfinite(cube).all() or not np.isfinite(mask).all():
        raise ValueError("Non-finite data or labels")
    if set(np.unique(mask)) != {0, 1}:
        raise ValueError("map must contain both background=0 and target=1")
    return cube, mask


def prepare_scene(path, prior_path=None, training=False):
    cube, mask = load_scene(path)
    cube = standard(cube)
    if not training:
        cube = cube.astype(np.float32)
    if prior_path is None:
        # Published benchmark protocol: mean of ALL labelled targets in this scene.
        prior = cube[mask == 1].mean(axis=0, keepdims=True)
        protocol = "scene-ground-truth-mean"
    else:
        prior = np.load(prior_path, allow_pickle=False).reshape(1, -1).astype(np.float32)
        if prior.shape[1] != cube.shape[2] or not np.isfinite(prior).all():
            raise ValueError("Prior must contain one finite spectrum with the same band count")
        protocol = "external-normalized-prior"
    return cube, mask, prior, protocol


def load_samples(path, bands):
    with np.load(path, allow_pickle=False) as data:
        positive, negative = data["generated"], data["background"]
        if positive.ndim != 2 or positive.shape != negative.shape or positive.shape[1] != bands:
            raise ValueError("generated and background must have equal (N, bands) shapes")
        if len(positive) < 2 or not np.isfinite(positive).all() or not np.isfinite(negative).all():
            raise ValueError("Training samples must contain at least two finite spectra")
        return positive.astype(np.float32), negative.astype(np.float32)
