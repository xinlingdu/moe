import torch
import torch.nn as nn
import torch.nn.functional as F


class SkillPredictor(nn.Module):
    """
    Lightweight cross-attention skill predictor (SMoDP Eq. 4).
    Extracts skill-relevant information from multimodal context tokens
    via a learnable query and projects into frozen text-embedding space.
    """

    def __init__(self, d_model: int, d_skill: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_skill = d_skill

        self.q_skill = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_skill),
        )

    def forward(self, context_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context_tokens: [B, T_ctx, d_model] concatenated obs + goal embeddings
        Returns:
            z_skill: [B, d_skill] predicted skill embedding
        """
        B = context_tokens.shape[0]
        q = self.q_skill.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(q, context_tokens, context_tokens)
        attn_out = self.norm(attn_out)
        z_skill = self.ffn(attn_out.squeeze(1))
        return z_skill
