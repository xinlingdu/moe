"""
SMoDPAgent: Semantically Structured Mixture-of-Experts Diffusion Policy Agent.

Extends MoDEAgent with:
- Frozen text encoder for skill label embeddings
- Lightweight skill predictor for inference-time skill estimation
- Dual contrastive alignment (InterCL + IntraCL)
- Support for VLM-generated skill annotations
"""

import logging
import math
import os
from typing import Any, Dict, Optional, Tuple, List
from functools import partial

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_info, rank_zero_only
import einops
import wandb
import json

from mode.models.edm_diffusion.gc_sampling import *
import mode.models.edm_diffusion.utils as utils
from mode.utils.lr_schedulers.tri_stage_scheduler import TriStageLRScheduler
from mode.callbacks.ema import EMA
from mode.models.perceptual_encoders.resnets import ResNetEncoderWithFiLM
from mode.models.perceptual_encoders.pretrained_resnets import FiLMResNet34Policy, FiLMResNet50Policy
from mode.models.networks.smodp_dit import SMoDPDiT, SMoDPBlock
from mode.models.networks.contrastive_losses import (
    compute_semantic_weights,
    compute_inter_cl,
    compute_intra_cl,
)
from mode.utils.lang_buffer import AdvancedLangEmbeddingBuffer

logger = logging.getLogger(__name__)


class SMoDPAgent(pl.LightningModule):
    """
    SMoDP Agent lightning module for training and inference.
    """

    def __init__(
        self,
        language_goal: DictConfig,
        model: DictConfig,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        latent_dim: int = 512,
        multistep: int = 10,
        sampler_type: str = "ddim",
        num_sampling_steps: int = 10,
        sigma_data: float = 0.5,
        sigma_min: float = 0.001,
        sigma_max: float = 80,
        noise_scheduler: str = "exponential",
        sigma_sample_density_type: str = "loglogistic",
        obs_enc_dim: int = 512,
        cond_dim: int = 512,
        use_lr_scheduler: bool = True,
        ckpt_path=None,
        seed: int = 42,
        entropy_gamma: float = 0.0,
        router_z_delta: float = 0.001,
        use_text_not_embedding: bool = True,
        use_proprio: bool = False,
        act_window_size: int = 10,
        action_dim: int = 7,
        resnet_type: str = "18",
        # SMoDP-specific
        lambda_inter: float = 0.1,
        lambda_intra: float = 0.1,
        contrastive_temperature: float = 0.1,
        keep_ratio: float = 0.1,
        skill_annotations_path: str = None,
        transfer_mode: bool = False,
    ):
        super(SMoDPAgent, self).__init__()
        obs_dim = 2048 if resnet_type == "50" else 512
        self.latent_dim = latent_dim
        model.inner_model.obs_dim = obs_dim
        self.model = hydra.utils.instantiate(model).to(self.device)

        if resnet_type == "18":
            ResNetClass = ResNetEncoderWithFiLM
        elif resnet_type == "34":
            ResNetClass = FiLMResNet34Policy
        elif resnet_type == "50":
            ResNetClass = FiLMResNet50Policy
        else:
            raise ValueError(f"Unsupported ResNet type: {resnet_type}")

        self.static_resnet = ResNetClass(cond_dim)
        self.gripper_resnet = ResNetClass(cond_dim)
        self.use_text_not_embedding = use_text_not_embedding
        self.act_window_size = act_window_size
        self.action_dim = action_dim
        self.seed = seed
        self.use_lr_scheduler = use_lr_scheduler
        self.use_proprio = use_proprio

        self.language_goal = hydra.utils.instantiate(language_goal) if language_goal else None
        self.modality_scope = "lang"
        self.optimizer_config = optimizer
        self.lr_scheduler = lr_scheduler
        self.entropy_gamma = entropy_gamma
        self.router_z_delta = router_z_delta

        self.sampler_type = sampler_type
        self.num_sampling_steps = num_sampling_steps
        self.noise_scheduler = noise_scheduler
        self.sigma_data = sigma_data
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_sample_density_type = sigma_sample_density_type

        self.rollout_step_counter = 0
        self.multistep = multistep
        self.latent_goal = None

        # SMoDP-specific
        self.lambda_inter = lambda_inter
        self.lambda_intra = lambda_intra
        self.contrastive_temperature = contrastive_temperature
        self.keep_ratio = keep_ratio
        self.transfer_mode = transfer_mode

        self.skill_annotations = None
        if skill_annotations_path and os.path.exists(skill_annotations_path):
            with open(skill_annotations_path, "r") as f:
                self.skill_annotations = json.load(f)
            logger.info("Loaded skill annotations from %s", skill_annotations_path)

        self.ema_callback_idx = None
        self.save_hyperparameters()

        self.lang_buffer = AdvancedLangEmbeddingBuffer(self.language_goal, 10000)

        if self.transfer_mode:
            self.model.inner_model.prepare_for_transfer()

    def configure_optimizers(self):
        optim_groups = self.get_optim_groups()
        optim_groups.extend([
            {"params": self.static_resnet.parameters(), "weight_decay": self.optimizer_config.transformer_weight_decay},
            {"params": self.gripper_resnet.parameters(), "weight_decay": self.optimizer_config.transformer_weight_decay},
        ])
        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=self.optimizer_config.learning_rate,
            betas=self.optimizer_config.betas,
        )
        if self.use_lr_scheduler:
            lr_configs = OmegaConf.create(self.lr_scheduler)
            scheduler = TriStageLRScheduler(optimizer, lr_configs)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
            }
        return optimizer

    def get_optim_groups(self):
        def use_weight_decay(name):
            return all(x not in name for x in ["bias", "LayerNorm", "embedding"])

        decay, no_decay = [], []
        for name, param in self.model.inner_model.named_parameters():
            if not param.requires_grad:
                continue
            if use_weight_decay(name):
                decay.append(param)
            else:
                no_decay.append(param)

        return [
            {"params": decay, "weight_decay": self.optimizer_config.transformer_weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def training_step(self, batch: Dict[str, Dict], batch_idx: int) -> torch.Tensor:
        total_loss = torch.tensor(0.0, device=self.device)
        action_loss = torch.tensor(0.0, device=self.device)
        total_bs = 0

        for self.modality_scope, dataset_batch in batch.items():
            perceptual_emb, latent_goal = self.compute_input_embeddings(dataset_batch)

            skill_labels = dataset_batch.get("skill_label", None)
            if skill_labels is None:
                skill_labels = dataset_batch.get("lang_text", None)

            act_loss = self.diffusion_loss(perceptual_emb, latent_goal, dataset_batch["actions"])

            if self.entropy_gamma > 0:
                lb_loss = self.model.inner_model.load_balancing_loss()
                total_loss += self.entropy_gamma * lb_loss

            if self.router_z_delta > 0:
                rz_loss = self.model.inner_model.compute_router_z_loss()
                total_loss += self.router_z_delta * rz_loss

            # Dual contrastive alignment
            if skill_labels is not None and (self.lambda_inter > 0 or self.lambda_intra > 0):
                cl_loss = self._compute_contrastive_losses(skill_labels)
                total_loss += cl_loss

            action_loss += act_loss
            total_loss += act_loss
            total_bs += dataset_batch["actions"].shape[0]

        batch_len = len(batch)
        total_loss = total_loss / batch_len
        action_loss = action_loss / batch_len

        self._log_training_metrics(action_loss, total_loss, total_bs)
        return total_loss

    def _compute_contrastive_losses(self, skill_labels: List[str]) -> torch.Tensor:
        """Compute InterCL + IntraCL losses."""
        z_skill = self.model.inner_model.get_predicted_skill_embedding()
        if z_skill is None:
            return torch.tensor(0.0, device=self.device)

        with torch.no_grad():
            if isinstance(skill_labels, (list, tuple)):
                skill_text_emb = self.lang_buffer.get_goal_instruction_embeddings(skill_labels)
            else:
                skill_text_emb = skill_labels
            skill_text_emb = skill_text_emb.squeeze(1).to(z_skill.device)

        weights = compute_semantic_weights(skill_text_emb, self.keep_ratio)

        cl_loss = torch.tensor(0.0, device=self.device)

        if self.lambda_inter > 0:
            inter_loss = compute_inter_cl(
                z_skill, skill_text_emb, weights, self.contrastive_temperature
            )
            cl_loss += self.lambda_inter * inter_loss
            self.log("train/inter_cl_loss", inter_loss, on_step=False, on_epoch=True, sync_dist=True)

        if self.lambda_intra > 0:
            routing_probs = self.model.inner_model.get_routing_probs_for_contrastive()
            if routing_probs is not None:
                intra_loss = compute_intra_cl(
                    routing_probs, weights, self.contrastive_temperature
                )
                cl_loss += self.lambda_intra * intra_loss
                self.log("train/intra_cl_loss", intra_loss, on_step=False, on_epoch=True, sync_dist=True)

        return cl_loss

    @torch.no_grad()
    def validation_step(self, batch: Dict[str, Dict], batch_idx: int) -> None:
        output = {}
        dataset_batch = batch
        perceptual_emb, latent_goal = self.compute_input_embeddings(dataset_batch)

        action_pred = self.denoise_actions(
            torch.zeros_like(latent_goal).to(self.device),
            perceptual_emb, latent_goal, inference=True,
        )

        actions = dataset_batch["actions"].to(self.device)
        pred_loss = torch.nn.functional.mse_loss(action_pred, actions)
        self.log(f"val_act/{self.modality_scope}_act_loss_pp", pred_loss, sync_dist=True)

        output[f"idx_{self.modality_scope}"] = dataset_batch["idx"]
        output["validation_loss"] = pred_loss
        return output

    def compute_input_embeddings(self, dataset_batch):
        rgb_static = dataset_batch["rgb_obs"]["rgb_static"]
        rgb_gripper = dataset_batch["rgb_obs"]["rgb_gripper"]

        if self.use_text_not_embedding:
            latent_goal = self.lang_buffer.get_goal_instruction_embeddings(
                dataset_batch["lang_text"]
            ).to(rgb_static.dtype)
        else:
            latent_goal = self.language_goal(dataset_batch["lang"]).to(rgb_static.dtype)

        perceptual_emb = self.embed_visual_obs(rgb_static, rgb_gripper, latent_goal)

        if self.use_proprio:
            perceptual_emb["robot_obs"] = dataset_batch["robot_obs"]

        return perceptual_emb, latent_goal

    def embed_visual_obs(self, rgb_static, rgb_gripper, latent_goal):
        rgb_static = einops.rearrange(rgb_static, "b t c h w -> (b t) c h w")
        rgb_gripper = einops.rearrange(rgb_gripper, "b t c h w -> (b t) c h w")

        static_tokens = self.static_resnet(rgb_static, latent_goal)
        gripper_tokens = self.gripper_resnet(rgb_gripper, latent_goal)

        static_tokens = einops.rearrange(static_tokens, "(b t) d -> b t d", b=rgb_static.shape[0])
        gripper_tokens = einops.rearrange(gripper_tokens, "(b t) d -> b t d", b=rgb_gripper.shape[0])
        token_seq = torch.cat([static_tokens, gripper_tokens], dim=1)
        return {"state_images": token_seq}

    def _log_training_metrics(self, action_loss, total_loss, total_bs):
        self.log("train/action_loss", action_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=total_bs)
        self.log("train/total_loss", total_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=total_bs)

    def reset(self):
        self.latent_goal = None
        self.rollout_step_counter = 0

    def forward(self, obs, goal):
        if self.use_text_not_embedding:
            latent_goal = self.lang_buffer.get_goal_instruction_embeddings(goal["lang_text"])
            latent_goal = latent_goal.to(torch.float32)
        else:
            latent_goal = self.language_goal(goal["lang"]).unsqueeze(0).to(torch.float32).to(
                obs["rgb_obs"]["rgb_static"].device
            )

        rgb_static = obs["rgb_obs"]["rgb_static"]
        rgb_gripper = obs["rgb_obs"]["rgb_gripper"]
        perceptual_emb = self.embed_visual_obs(rgb_static, rgb_gripper, latent_goal)

        act_seq = self.denoise_actions(
            torch.zeros_like(latent_goal).to(latent_goal.device),
            perceptual_emb, latent_goal, inference=True,
        )
        return act_seq

    def step(self, obs, goal):
        if self.rollout_step_counter % self.multistep == 0:
            pred_action_seq = self(obs, goal)
            self.pred_action_seq = pred_action_seq

        current_action = self.pred_action_seq[0, self.rollout_step_counter]
        if len(current_action.shape) == 2:
            current_action = einops.rearrange(current_action, "b d -> b 1 d")
        self.rollout_step_counter += 1
        if self.rollout_step_counter == self.multistep:
            self.rollout_step_counter = 0
        return current_action

    def diffusion_loss(self, perceptual_emb, latent_goal, actions):
        self.model.train()
        sigmas = self.make_sample_density()(shape=(len(actions),), device=self.device).to(self.device)
        noise = torch.randn_like(actions).to(self.device)
        loss, _ = self.model.loss(perceptual_emb, actions, latent_goal, noise, sigmas)
        return loss

    def denoise_actions(self, latent_plan, perceptual_emb, latent_goal, inference=False, extra_args={}):
        if inference:
            sampling_steps = self.num_sampling_steps
        else:
            sampling_steps = 10
        self.model.eval()
        if len(latent_goal.shape) < len(
            perceptual_emb["state_images"].shape if isinstance(perceptual_emb, dict) else perceptual_emb.shape
        ):
            latent_goal = latent_goal.unsqueeze(1)
        sigmas = self.get_noise_schedule(sampling_steps, self.noise_scheduler)
        x = torch.randn((len(latent_goal), self.act_window_size, self.action_dim), device=self.device) * self.sigma_max
        actions = self.sample_loop(sigmas, x, perceptual_emb, latent_goal, latent_plan, self.sampler_type, extra_args)
        return actions

    def on_train_start(self) -> None:
        self.model.to(dtype=self.dtype)
        self.static_resnet.to(dtype=self.dtype)
        self.gripper_resnet.to(dtype=self.dtype)
        self.language_goal.to(dtype=torch.float32)
        for idx, callback in enumerate(self.trainer.callbacks):
            if isinstance(callback, EMA):
                self.ema_callback_idx = idx
                break

    def make_sample_density(self):
        if self.sigma_sample_density_type == "loglogistic":
            loc = math.log(self.sigma_data)
            return partial(utils.rand_log_logistic, loc=loc, scale=0.5, min_value=self.sigma_min, max_value=self.sigma_max)
        if self.sigma_sample_density_type == "loguniform":
            return partial(utils.rand_log_uniform, min_value=self.sigma_min, max_value=self.sigma_max)
        if self.sigma_sample_density_type == "uniform":
            return partial(utils.rand_uniform, min_value=self.sigma_min, max_value=self.sigma_max)
        raise ValueError("Unknown sample density type")

    def sample_loop(self, sigmas, x_t, state, goal, latent_plan, sampler_type, extra_args={}):
        s_churn = extra_args.get("s_churn", 0)
        s_min = extra_args.get("s_min", 0)
        use_scaler = extra_args.get("use_scaler", False)
        scaler = None

        if sampler_type == "ddim":
            return sample_ddim(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == "euler":
            return sample_euler(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == "heun":
            return sample_heun(self.model, state, x_t, goal, sigmas, scaler=scaler, s_churn=s_churn, s_tmin=s_min, disable=True)
        elif sampler_type == "dpmpp_2m":
            return sample_dpmpp_2m(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == "euler_ancestral":
            return sample_euler_ancestral(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == "lms":
            return sample_lms(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == "dpmpp_2s":
            return sample_dpmpp_2s(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        else:
            raise ValueError(f"Unknown sampler type: {sampler_type}")

    def get_noise_schedule(self, n_sampling_steps, noise_schedule_type):
        if noise_schedule_type == "karras":
            return get_sigmas_karras(n_sampling_steps, self.sigma_min, self.sigma_max, 7, self.device)
        elif noise_schedule_type == "exponential":
            return get_sigmas_exponential(n_sampling_steps, self.sigma_min, self.sigma_max, self.device)
        elif noise_schedule_type == "vp":
            return get_sigmas_vp(n_sampling_steps, device=self.device)
        elif noise_schedule_type == "linear":
            return get_sigmas_linear(n_sampling_steps, self.sigma_min, self.sigma_max, device=self.device)
        raise ValueError("Unknown noise schedule type")

    @rank_zero_only
    def on_train_epoch_start(self) -> None:
        logger.info(f"Start training epoch {self.current_epoch}")

    @rank_zero_only
    def on_train_epoch_end(self, unused: Optional = None) -> None:
        logger.info(f"Finished training epoch {self.current_epoch}")

    @rank_zero_only
    def on_validation_epoch_end(self) -> None:
        logger.info(f"Finished validation epoch {self.current_epoch}")
