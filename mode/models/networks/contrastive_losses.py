import torch
import torch.nn.functional as F


def compute_semantic_weights(text_embeddings: torch.Tensor, keep_ratio: float = 0.1) -> torch.Tensor:
    """
    Compute continuous similarity weights from text embeddings (SMoDP Eq. 11-12).

    Args:
        text_embeddings: [B, d] frozen text encoder embeddings of skill labels
        keep_ratio: fraction of top-m positive pairs to keep per anchor
    Returns:
        weights: [B, B] non-negative semantic affinity matrix
    """
    u = F.normalize(text_embeddings, dim=-1)
    sim = torch.mm(u, u.t()).clamp(min=0)
    sim.fill_diagonal_(0)

    B = sim.shape[0]
    m = max(1, int(keep_ratio * (B - 1)))
    _, top_indices = sim.topk(m, dim=-1)
    mask = torch.zeros_like(sim)
    mask.scatter_(1, top_indices, 1.0)
    return sim * mask


def compute_inter_cl(
    z_skill_pred: torch.Tensor,
    text_embeddings: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """
    Inter-modal contrastive loss (SMoDP Eq. 13-14).
    Aligns predicted skill embeddings with frozen text encoder embeddings.

    Args:
        z_skill_pred: [B, d] predicted skill embeddings from skill predictor
        text_embeddings: [B, d] frozen text embeddings of VLM skill labels
        weights: [B, B] semantic affinity matrix
        temperature: contrastive temperature
    Returns:
        scalar loss
    """
    q = F.normalize(z_skill_pred, dim=-1)
    u = F.normalize(text_embeddings, dim=-1)
    logits = torch.mm(q, u.t()) / temperature
    log_softmax = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    w_sum = weights.sum(dim=1).clamp(min=1e-8)
    per_sample = -(weights * log_softmax).sum(dim=1) / w_sum
    return per_sample.mean()


def compute_intra_cl(
    routing_probs_per_layer: list,
    weights: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """
    Intra-modal contrastive loss (SMoDP Eq. 15-17).
    Enforces routing consistency across semantically similar skills.

    Args:
        routing_probs_per_layer: list of [B, T, E] routing probability tensors per layer
        weights: [B, B] semantic affinity matrix
        temperature: contrastive temperature
    Returns:
        scalar loss
    """
    total_loss = torch.tensor(0.0, device=weights.device)
    n_layers = 0

    for probs in routing_probs_per_layer:
        if probs is None:
            continue
        r = F.normalize(probs.mean(dim=1), dim=-1)
        logits = torch.mm(r, r.t()) / temperature
        log_softmax = logits - torch.logsumexp(logits, dim=1, keepdim=True)

        w_sum = weights.sum(dim=1).clamp(min=1e-8)
        layer_loss = -(weights * log_softmax).sum(dim=1) / w_sum
        total_loss = total_loss + layer_loss.mean()
        n_layers += 1

    if n_layers > 0:
        total_loss = total_loss / n_layers
    return total_loss
