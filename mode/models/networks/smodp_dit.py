"""
SMoDPDiT: Semantically Structured Mixture-of-Experts Diffusion Transformer.

Implements chunk-consistent skill-based routing and skill-conditioned
transformer layers as described in the SMoDP paper (RSS 2026).
"""

from typing import Optional
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

from mode.models.networks.modedit import (
    RMSNorm,
    SwishGLU,
    Attention,
    Mlp,
    CondRouterMLP,
)
from mode.models.networks.skill_predictor import SkillPredictor

logger = logging.getLogger(__name__)


class SMoDPRouter(nn.Module):
    """
    Simple MLP router for SMoDP (Eq. 7).
    No noise conditioning -- routing is purely based on token features
    (which include the skill token for action positions).
    """

    def __init__(
        self,
        n_embd: int,
        num_experts: int,
        top_k: int = 2,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.temperature = temperature
        self.router = nn.Sequential(
            nn.Linear(n_embd, 2 * n_embd),
            nn.SiLU(),
            nn.Linear(2 * n_embd, num_experts),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, token_features: torch.Tensor):
        """
        Args:
            token_features: [B, T, d]
        Returns:
            router_probs: [B, T, E] normalized probs for selected experts
            router_mask:  [B, T, E] binary mask
            raw_logits:   [B*T, E] for z-loss
            full_probs:   [B, T, E] full softmax probs for load balancing
        """
        B, T, d = token_features.shape
        raw_logits = self.router(token_features.reshape(-1, d))

        scaled = (raw_logits - raw_logits.max(dim=-1, keepdim=True).values) / self.temperature
        probs = torch.softmax(scaled, dim=-1).clamp(min=1e-9, max=1 - 1e-9)

        if self.training:
            top_k_idx = torch.multinomial(probs, self.top_k, replacement=False)
        else:
            top_k_idx = probs.topk(self.top_k, dim=-1).indices

        router_mask = torch.zeros_like(probs).scatter_(1, top_k_idx, 1.0)
        router_probs = probs * router_mask
        router_probs = router_probs / router_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        return (
            router_probs.view(B, T, -1),
            router_mask.view(B, T, -1),
            raw_logits,
            probs.view(B, T, -1),
        )


class SMoDPBlock(nn.Module):
    """
    Transformer block with chunk-consistent skill-based MoE routing (Eq. 5-10).
    """

    def __init__(
        self,
        n_embd: int,
        n_heads: int,
        attn_pdrop: float,
        mlp_pdrop: float,
        num_experts: int = 4,
        top_k: int = 2,
        d_skill: int = 512,
        router_temperature: float = 1.0,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.num_experts = num_experts

        self.ln_1 = RMSNorm(n_embd, eps=1e-6)
        self.attn = Attention(
            n_embd, n_heads,
            qk_norm=True,
            attn_pdrop=attn_pdrop,
            resid_pdrop=0,
            block_size=100,
            causal=True,
        )
        self.ln_2 = RMSNorm(n_embd, eps=1e-6)

        self.skill_proj = nn.Linear(d_skill, n_embd, bias=False)

        self.router = SMoDPRouter(n_embd, num_experts, top_k, router_temperature)

        self.experts = nn.ModuleDict({
            f"expert_{i}": Mlp(n_embd, bias=False, dropout=mlp_pdrop)
            for i in range(num_experts)
        })

        self.expert_usage = torch.zeros(num_experts)
        self.inference_expert_usage = torch.zeros(num_experts)
        self.total_tokens_processed = 0

        self.logits = None
        self.probs = None
        self.routing_probs_for_cl = None

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        context: torch.Tensor = None,
        custom_attn_mask: torch.Tensor = None,
        z_skill: torch.Tensor = None,
        n_action_tokens: int = 10,
    ):
        """
        Args:
            x: [B, T, d] input token sequence
            c: [B, 1, d] conditioning (skill-derived, Wc * z_skill)
            context: unused, kept for interface compatibility
            custom_attn_mask: optional attention mask
            z_skill: [B, d_skill] predicted skill embedding
            n_action_tokens: number of action tokens (H) at end of sequence
        """
        x = x + self.attn(self.ln_1(x) + c, custom_attn_mask=custom_attn_mask)
        x_ln = self.ln_2(x)

        B, T, d = x_ln.shape
        n_ctx = T - n_action_tokens
        batch_tokens = B * T

        if z_skill is not None and n_action_tokens > 0:
            h_skill = self.skill_proj(z_skill).unsqueeze(1)

            router_input = torch.cat([x_ln[:, :n_ctx, :], h_skill], dim=1)

            router_probs_compact, router_mask_compact, raw_logits, full_probs_compact = \
                self.router(router_input)

            ctx_mask = router_mask_compact[:, :n_ctx, :]
            skill_mask = router_mask_compact[:, n_ctx:n_ctx + 1, :].expand(-1, n_action_tokens, -1)
            router_mask = torch.cat([ctx_mask, skill_mask], dim=1)

            ctx_probs = router_probs_compact[:, :n_ctx, :]
            skill_probs = router_probs_compact[:, n_ctx:n_ctx + 1, :].expand(-1, n_action_tokens, -1)
            router_probs = torch.cat([ctx_probs, skill_probs], dim=1)

            full_probs = torch.cat([
                full_probs_compact[:, :n_ctx, :],
                full_probs_compact[:, n_ctx:n_ctx + 1, :].expand(-1, n_action_tokens, -1),
            ], dim=1)
        else:
            router_probs, router_mask, raw_logits, full_probs = self.router(x_ln)

        next_states = torch.zeros_like(x_ln)
        for idx in range(self.num_experts):
            token_indices = router_mask[:, :, idx].bool()
            if token_indices.any():
                expert = self.experts[f"expert_{idx}"]
                probs = router_probs[:, :, idx][token_indices].unsqueeze(-1)
                next_states[token_indices] += probs * expert(x_ln[token_indices]).to(next_states.dtype)

                if self.training:
                    self.expert_usage[idx] += token_indices.sum().item()
                else:
                    self.inference_expert_usage[idx] += token_indices.sum().item()

        if self.training:
            self.logits = raw_logits
            self.routing_probs_for_cl = full_probs
            self.probs = {
                "probs": full_probs,
                "top_k_hot": router_mask,
                "load_balancing_term": self.num_experts * (
                    router_probs.mean(dim=(0, 1)) *
                    (router_mask.sum(dim=(0, 1)) / batch_tokens)
                ).sum(),
            }
        self.total_tokens_processed += batch_tokens
        return x_ln + next_states

    def get_expert_usage(self):
        return self.inference_expert_usage

    def reset_expert_usage(self):
        self.expert_usage.zero_()
        self.inference_expert_usage.zero_()
        self.total_tokens_processed = 0


class SMoDPDiT(nn.Module):
    """
    Semantically Structured Mixture-of-Experts Diffusion Transformer.
    Extends MoDeDiT with skill prediction and chunk-consistent routing.
    """

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        device: str,
        goal_conditioned: bool,
        action_dim: int,
        embed_dim: int,
        embed_pdrob: float,
        attn_pdrop: float,
        n_layers: int,
        n_heads: int,
        goal_seq_len: int,
        obs_seq_len: int,
        action_seq_len: int,
        state_dim: int,
        d_skill: int = 512,
        skill_n_heads: int = 4,
        mlp_pdrop: float = 0.1,
        goal_drop: float = 0.1,
        linear_output: bool = True,
        use_proprio: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
        router_temperature: float = 1.0,
        use_noise_token_as_input: bool = True,
        init_style: str = "default",
    ):
        super().__init__()
        self.device = device
        self.use_proprio = use_proprio
        self.obs_dim = obs_dim
        self.embed_dim = embed_dim
        self.d_skill = d_skill
        self.num_experts = num_experts
        self.top_k = top_k
        self.goal_conditioned = goal_conditioned
        self.goal_seq_len = goal_seq_len
        self.action_seq_len = action_seq_len
        self.use_noise_token_as_input = use_noise_token_as_input
        self.init_style = init_style
        self.linear_output = linear_output

        seq_size = goal_seq_len + obs_seq_len - 1 + action_seq_len
        self.sigma_emb = nn.Linear(1, embed_dim)
        self.sigma_linear = nn.Linear(embed_dim, embed_dim, bias=False)
        self.tok_emb = nn.Linear(obs_dim, embed_dim, bias=False)
        self.gripper_embed = nn.Linear(obs_dim, embed_dim, bias=False)
        self.goal_emb = nn.Linear(goal_dim, embed_dim, bias=False)
        self.action_emb = nn.Linear(action_dim, embed_dim, bias=False)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_size, embed_dim))
        self.drop = nn.Dropout(embed_pdrob)
        self.cond_mask_prob = goal_drop

        if self.use_proprio:
            self.state_embed = nn.Linear(state_dim, embed_dim, bias=False)

        self.skill_predictor = SkillPredictor(embed_dim, d_skill, skill_n_heads)
        self.skill_cond_proj = nn.Linear(d_skill, embed_dim, bias=False)

        self.blocks = nn.ModuleList([
            SMoDPBlock(
                embed_dim, n_heads, attn_pdrop, mlp_pdrop,
                num_experts=num_experts,
                top_k=top_k,
                d_skill=d_skill,
                router_temperature=router_temperature,
            )
            for _ in range(n_layers)
        ])

        self.ln = RMSNorm(embed_dim, eps=1e-6)
        if self.linear_output:
            self.out = nn.Linear(embed_dim, action_dim)
        else:
            self.out = Mlp(embed_dim, bias=False, dropout=mlp_pdrop)

        self.logits_per_layer = None
        self.probs_per_layer = None
        self.routing_probs_per_layer = None
        self.last_z_skill = None

        logger.info(
            "SMoDPDiT: %d layers, %d experts, top-%d, d_skill=%d",
            n_layers, num_experts, top_k, d_skill,
        )

    def forward(
        self,
        states,
        actions,
        goals,
        sigma,
        uncond: Optional[bool] = False,
    ):
        t = 1
        emb_t = self.process_sigma_embeddings(sigma)
        goals = self.preprocess_goals(goals, 1, uncond=uncond)

        if len(goals.shape) == 2:
            goals = einops.rearrange(goals, "b d -> b 1 d")

        state_embed = self.tok_emb(states["state_images"])
        goal_embed = self.goal_emb(goals)
        action_embed = self.action_emb(actions)

        if "robot_obs" in states and self.use_proprio:
            proprio_embed = self.process_state_obs(states["robot_obs"].to(goals.dtype))
        else:
            proprio_embed = None

        context_tokens = torch.cat([goal_embed, state_embed], dim=1)
        z_skill = self.skill_predictor(context_tokens)
        self.last_z_skill = z_skill

        c = self.skill_cond_proj(z_skill)
        if len(c.shape) == 2:
            c = einops.rearrange(c, "b d -> b 1 d")

        if self.goal_conditioned:
            position_embeddings = self.pos_emb[
                :, : (t + self.goal_seq_len + self.action_seq_len - 1), :
            ]
        else:
            position_embeddings = self.pos_emb[:, :t, :]

        goal_x = self.drop(goal_embed + position_embeddings[:, : self.goal_seq_len, :])
        state_x = self.drop(
            state_embed + position_embeddings[:, self.goal_seq_len : (self.goal_seq_len + t), :]
        )
        action_x = self.drop(
            action_embed + position_embeddings[:, (self.goal_seq_len + t - 1) :, :]
        )

        if "robot_obs" in states and self.use_proprio:
            proprio_x = self.drop(
                proprio_embed + position_embeddings[:, self.goal_seq_len : (self.goal_seq_len + t)]
            )
        else:
            proprio_x = None

        input_seq = self.build_input_seq(state_x, action_x, goal_x, emb_t, proprio_x)

        x = self.forward_smodp(input_seq, c, z_skill)

        action_outputs = x[:, -self.action_seq_len :, :]
        pred_actions = self.out(action_outputs)
        return pred_actions

    def forward_smodp(self, x, c, z_skill):
        logits_per_layer = []
        probs_per_layer = []
        routing_probs_per_layer = []
        for layer in self.blocks:
            x = layer(
                x, c, z_skill=z_skill,
                n_action_tokens=self.action_seq_len,
            )
            logits_per_layer.append(layer.logits)
            probs_per_layer.append(layer.probs)
            routing_probs_per_layer.append(layer.routing_probs_for_cl)
        x = self.ln(x)
        self.logits_per_layer = logits_per_layer
        self.probs_per_layer = probs_per_layer
        self.routing_probs_per_layer = routing_probs_per_layer
        return x

    def process_sigma_embeddings(self, sigma):
        sigmas = sigma.log() / 4
        if sigmas.dim() == 0:
            sigmas = sigmas.unsqueeze(0)
        sigmas = einops.rearrange(sigmas, "b -> b 1")
        emb_t = self.sigma_emb(sigmas)
        emb_t = self.sigma_linear(emb_t)
        if len(emb_t.shape) == 2:
            emb_t = einops.rearrange(emb_t, "b d -> b 1 d")
        return emb_t

    def build_input_seq(self, state_x, action_x, goal_x=None, emb_t=None, proprio_embed=None):
        sequences = []
        if self.use_noise_token_as_input and emb_t is not None:
            sequences.append(emb_t)
        if self.goal_conditioned and goal_x is not None:
            sequences.append(goal_x)
        if proprio_embed is not None:
            sequences.append(proprio_embed)
        sequences.extend([state_x, action_x])
        return torch.cat(sequences, dim=1)

    def preprocess_goals(self, goals, states_length, uncond=False):
        if len(goals.shape) == 2:
            goals = einops.rearrange(goals, "b d -> b 1 d")
        if goals.shape[1] == states_length and self.goal_seq_len == 1:
            goals = goals[:, 0, :]
            goals = einops.rearrange(goals, "b d -> b 1 d")
        if goals.shape[-1] == 2 * self.obs_dim:
            goals = goals[:, :, : self.obs_dim]
        if self.training:
            goals = self.mask_cond(goals)
        if uncond:
            goals = torch.zeros_like(goals).to(self.device)
        return goals

    def mask_cond(self, cond, force_mask=False):
        bs, t, d = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_mask_prob > 0.0:
            mask = torch.bernoulli(
                torch.ones((bs, t, d), device=cond.device) * self.cond_mask_prob
            )
            return cond * (1.0 - mask)
        return cond

    def process_state_obs(self, state_obs):
        proprio = state_obs[:, :, :-2]
        gripper_state = state_obs[:, :, -2:]
        proprio_emb = self.tok_emb(proprio)
        gripper_emb = self.gripper_embed(gripper_state)
        combined_embed = self.combine_embed(torch.cat([proprio_emb, gripper_emb], dim=-1))
        return combined_embed

    # ---- MoE utility methods (matching MoDeDiT interface) ----

    def load_balancing_loss(self):
        total_loss = 0.0
        count = 0
        for layer in self.blocks:
            if layer.probs is not None and "load_balancing_term" in layer.probs:
                total_loss += layer.probs["load_balancing_term"]
                count += 1
        return total_loss / max(count, 1)

    def compute_router_z_loss(self, eps=1e-6):
        total = 0.0
        count = 0
        for logits in (self.logits_per_layer or []):
            if logits is None:
                continue
            exp_logits = torch.exp(logits)
            log_sum_exp = torch.log(exp_logits.sum(dim=-1) + eps)
            total += (log_sum_exp ** 2).mean()
            count += 1
        return total / max(count, 1)

    def get_routing_probs_for_contrastive(self):
        return self.routing_probs_per_layer

    def get_predicted_skill_embedding(self):
        return self.last_z_skill

    def freeze_experts(self):
        for layer in self.blocks:
            for expert in layer.experts.values():
                for param in expert.parameters():
                    param.requires_grad = False

    def unfreeze_skill_predictor_and_router(self):
        for param in self.skill_predictor.parameters():
            param.requires_grad = True
        for param in self.skill_cond_proj.parameters():
            param.requires_grad = True
        for layer in self.blocks:
            for param in layer.router.parameters():
                param.requires_grad = True
            for param in layer.skill_proj.parameters():
                param.requires_grad = True

    def freeze_router(self):
        for layer in self.blocks:
            layer.router.eval()
            for param in layer.router.parameters():
                param.requires_grad = False

    def prepare_for_transfer(self):
        """Freeze experts, unfreeze skill predictor and router for few-shot transfer."""
        for param in self.parameters():
            param.requires_grad = False
        self.unfreeze_skill_predictor_and_router()
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info("Transfer mode: %d / %d params trainable (%.1f%%)", trainable, total, 100 * trainable / total)

    def get_params(self):
        return self.parameters()

    def _init_weights(self, module):
        if self.init_style == "olmoe":
            if isinstance(module, (nn.Linear, nn.Embedding)):
                torch.nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
                if module.weight is not None:
                    torch.nn.init.ones_(module.weight)
            elif isinstance(module, SMoDPDiT):
                torch.nn.init.trunc_normal_(module.pos_emb, mean=0.0, std=0.02, a=-0.04, b=0.04)
        else:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
                if hasattr(module, "out_features") and module.out_features == self.num_experts:
                    torch.nn.init.zeros_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
                if module.weight is not None:
                    torch.nn.init.ones_(module.weight)
            elif isinstance(module, SMoDPDiT):
                torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
