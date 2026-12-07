"""Original experimental objective. See docs/REPRODUCIBILITY.md before changing it."""
import torch
from torch.nn import functional as F

def cosin_similarity(x, y):
    # 防止分母为零，添加数值稳定性
    x_norm = torch.norm(x, dim=1)
    y_norm = torch.norm(y, dim=1)
    # x_norm = x_norm.clamp(min=1e-8)
    # y_norm = y_norm.clamp(min=1e-8)
    dot = torch.sum(x * y, dim=1)
    return dot / (x_norm * y_norm + 1e-8)

def prob_to_logit(p):
    eps = 1e-7
    p = torch.clamp(p, eps, 1-eps)
    return torch.log(p / (1-p))

def legacy_ahc_loss(x, size, temperature=0.1, reduction='mean',
                  hard_mining=True, margin=0.5, loss_mode=4):
    positive, negative, prior = x[:size], x[size:2 * size], x[2 * size:]

    # Cosine 相似度
    p_sim = cosin_similarity(positive, prior)
    n_sim1 = cosin_similarity(negative, prior)
    n_sim2 = cosin_similarity(negative, positive)

    # Triplet Loss（含动态 margin）
    # if loss_mode == 1:
    #     hard_mining=False
    # else:
    #     hard_mining=True
    if hard_mining:
        max_n_sim, _ = torch.max(torch.stack([n_sim1, n_sim2]), dim=0)
    else:
        max_n_sim = torch.maximum(n_sim1, n_sim2)

    dynamic_margin = margin * (1 + 0.1 * torch.sigmoid(p_sim.detach() - max_n_sim.detach()))
    triplet = F.relu(dynamic_margin + max_n_sim - p_sim).mean()


    # BCE Loss（对齐正负相似度）
    p_prob = (p_sim + 1) / 2
    n_prob = (n_sim1 + 1) / 2
    p_logit = prob_to_logit(p_prob)
    n_logit = prob_to_logit(n_prob)

    bce = 0.5 * (
        F.binary_cross_entropy_with_logits(p_logit, torch.ones_like(p_logit)) +
        F.binary_cross_entropy_with_logits(n_logit, torch.zeros_like(n_logit))
    )

    λ_dyn = torch.clamp(triplet.detach() / (bce.detach() + 1e-8), 0.1, 5.0)

    # InfoNCE Loss
    logits = positive @ negative.T
    labels = torch.arange(len(positive), device=positive.device)
    info_nce = F.cross_entropy(logits / temperature, labels, reduction=reduction)

    λ_info = torch.clamp((triplet.detach() + λ_dyn * bce.detach()) / (info_nce.detach() + 1e-8), 0.1, 5.0)

    total_loss = triplet + λ_dyn * bce + λ_info * info_nce
    if loss_mode == 2:
        return triplet + λ_dyn * bce
    if loss_mode == 1:
        return triplet
    if loss_mode == 3:
        return triplet + λ_info * info_nce
    return total_loss
