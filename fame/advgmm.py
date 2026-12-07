"""AdvGMM from 0516: AMF -> spatial K-means -> VCA/SAD -> adversarial GMM.

The vectorized sampler avoids recomputing a covariance factorization per spectrum.
Its random draws need not match the unpublished historical sample cache bit for bit.
"""
import numpy as np
import torch
from torch import nn
from torch.nn.utils import spectral_norm
from scipy.linalg import pinv
from scipy.ndimage import generic_filter
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from .data import standard
from .vca import vca


class Discriminator(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.LeakyReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(32, 64, 3, padding=1), nn.LeakyReLU(), nn.MaxPool1d(2))
        self.fc = nn.Sequential(spectral_norm(nn.Linear(64 * (bands // 4), 256)), nn.LeakyReLU(),
                                spectral_norm(nn.Linear(256, 1)), nn.Sigmoid())

    def forward(self, x):
        return self.fc(self.conv(x.reshape(len(x), 1, -1)).flatten(1))


def extract_samples(cube, prior, sad_threshold=0.02, window=5):
    height, width, bands = cube.shape
    image = np.asarray(cube, dtype=np.float64).reshape(-1, bands)
    mean = image.mean(axis=0)
    inverse = pinv(np.cov(image.T))
    projection = (prior.reshape(-1) - mean) @ inverse
    denominator = projection @ (prior.reshape(-1) - mean)
    if not np.isfinite(denominator) or denominator <= 1e-15:
        raise ValueError("Degenerate AMF: target prior has no usable contrast")
    response = (projection @ (image - mean).T / denominator).reshape(height, width)
    response = (response - response.min()) / (np.ptp(response) + 1e-8)
    features = np.column_stack([response.ravel(),
        generic_filter(response, np.mean, size=window).ravel(),
        generic_filter(response, np.var, size=window).ravel()])
    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(features)
    counts = np.bincount(labels, minlength=2)
    if counts.min() == 0:
        raise ValueError("Spatial K-means did not identify two clusters")
    target_mask = labels == np.argmin(counts)
    background = image[~target_mask]
    if len(background) < bands:
        raise ValueError("VCA requires at least as many background pixels as bands")
    endmembers, _, _ = vca(background.T, bands, verbose=False)
    candidates = image[target_mask]
    norms = np.linalg.norm(candidates, axis=1)[:, None] * np.linalg.norm(endmembers, axis=0)[None, :]
    angles = np.arccos(np.clip((candidates @ endmembers) / np.maximum(norms, 1e-15), -1, 1))
    targets = candidates[angles.min(axis=1) > sad_threshold]
    if len(targets) < 3:
        raise ValueError(f"Only {len(targets)} target candidates after SAD screening; inspect the prior and scene")
    if len(targets) >= len(background):
        raise ValueError("Expected fewer target candidates than background pixels")
    return targets, background, endmembers.T, target_mask.reshape(height, width)


def choose_components(target, seed=1, n_init=1):
    reduced = PCA(n_components=min(20, *target.shape), random_state=seed).fit_transform(target)
    scores = {}
    for count in range(2, min(11, len(target))):
        labels = KMeans(n_clusters=count, n_init=n_init, random_state=seed).fit_predict(reduced)
        if 1 < len(np.unique(labels)) < len(target):
            scores[count] = float(silhouette_score(reduced, labels))
    if not scores:
        raise ValueError("Cannot choose GMM components from degenerate target candidates")
    return max(scores, key=scores.get), scores


def component_counts(weights, count):
    """Preserve historical rounding when valid; handle a negative final allocation."""
    if count < 0:
        raise ValueError("Sample count must be nonnegative")
    allocation = np.round(weights * count).astype(int)
    allocation[-1] = count - allocation[:-1].sum()
    if allocation[-1] < 0:
        expected = weights * count
        allocation = np.floor(expected).astype(int)
        remainder = count - allocation.sum()
        allocation[np.argsort(-(expected - allocation), kind="stable")[:remainder]] += 1
    return allocation


class AdversarialGMM:
    def __init__(self, background, bands, device, seed=1, background_weight=5.0):
        self.device = device
        self.seed = seed
        self.background = torch.as_tensor(background, dtype=torch.float32, device=device)
        self.discriminator = Discriminator(bands).to(device)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=1e-4)
        self.background_weight = background_weight
        self.history = []

    def sample(self, count):
        bands = self.gmm.means_.shape[1]
        if count == 0:
            return np.empty((0, bands), dtype=np.float32)
        generated = []
        for component, amount in enumerate(component_counts(self.gmm.weights_, count)):
            if amount == 0:
                continue
            # Copy: sampling must never mutate fitted GMM covariance parameters.
            covariance = self.gmm.covariances_[component].copy() + 1e-6 * np.eye(bands)
            eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
            covariance = (eigenvectors * np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T
            spectra = np.random.multivariate_normal(self.gmm.means_[component], covariance, size=int(amount))
            spectra = np.clip(savgol_filter(spectra, 5, 3, axis=-1, mode="nearest"), 0, 1)
            jumps = np.abs(np.diff(spectra, axis=1)).max(axis=1) > 0.2
            if jumps.any():
                spectra[jumps] = savgol_filter(spectra[jumps], 7, 3, axis=-1, mode="nearest")
            generated.append(np.clip(spectra, 0, 1))
        return np.concatenate(generated).astype(np.float32)

    def fit(self, target, components, epochs=30, discriminator_steps=5, refit_interval=10):
        if epochs < 1 or not 1 <= components <= len(target):
            raise ValueError("Invalid epoch count or GMM component count")
        self.gmm = GaussianMixture(n_components=components, covariance_type="full", random_state=self.seed)
        self.gmm.fit(target)
        real = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        size = min(1000, len(target), len(self.background))
        for epoch in range(epochs):
            generated = torch.as_tensor(self.sample(size), device=self.device)
            indices = torch.randint(len(self.background), (size,), device=self.device)
            background = self.background[indices]
            for _ in range(discriminator_steps):
                self.optimizer.zero_grad()
                real_score = self.discriminator(real[:size])
                bg_score = self.discriminator(background)
                gen_score = self.discriminator(generated)
                loss = -(torch.log(real_score + 1e-8) +
                         self.background_weight * torch.log(1 - bg_score + 1e-8) +
                         torch.log(1 - gen_score + 1e-8)).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite discriminator loss")
                loss.backward()
                self.optimizer.step()
            self.history.append({"epoch": epoch, "loss": float(loss.detach().cpu()),
                "target_score": float(real_score.mean().detach().cpu()),
                "background_score": float(bg_score.mean().detach().cpu())})
            print(f"AdvGMM epoch {epoch + 1}/{epochs}: loss={self.history[-1]['loss']:.6f}", flush=True)
            if epoch % refit_interval == 0:
                # Historical code consumed these draws to make diagnostic plots.
                self.sample(100)
                with torch.no_grad():
                    weights = self.discriminator(real).cpu().numpy().ravel()
                probability = 1 - np.clip(weights, 0, 1)
                probability = (probability / probability.sum() if probability.sum() > 1e-12
                               else np.full(len(target), 1 / len(target)))
                indices = np.random.choice(len(target), min(len(target), len(self.background)),
                                           replace=True, p=probability)
                self.gmm.fit(target[indices])
        return self


def generate(cube, mask, device, seed=1, epochs=30, components=None, prior=None):
    # Generation historically normalized in float64, whereas network input is float32.
    cube = standard(np.asarray(cube, dtype=np.float64))
    if prior is None:
        prior = cube[mask == 1].mean(axis=0)
    target, background, endmembers, coarse_mask = extract_samples(cube, prior)
    chosen, silhouette = choose_components(target, seed=seed)
    if components is not None:
        chosen = components
    generator = AdversarialGMM(background, cube.shape[-1], device, seed=seed)
    generator.fit(target, chosen, epochs=epochs)
    positive = np.concatenate([generator.sample(len(background) - len(target)), target])
    arrays = {"generated": positive, "background": background, "target": target,
              "background_vca": endmembers, "prior": prior, "coarse_mask": coarse_mask,
              "means": generator.gmm.means_, "weights": generator.gmm.weights_,
              "covariances": generator.gmm.covariances_}
    report = {"components": chosen, "silhouette_scores": silhouette, "target_candidates": len(target),
              "background_samples": len(background), "history": generator.history}
    return arrays, report
