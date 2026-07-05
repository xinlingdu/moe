# Notes on current MoE / MoDE / SMoDP repository

Repository cloned from:

`https://github.com/zhuolifeng/moe.git`

Local path:

`/home/dxl/MOE`

## Top-level structure observed

- `README.md`: identifies the upstream base as `MoDE_Diffusion_Policy`.
- `setup.py`, `requirements.txt`: package/install metadata.
- `conf/`: Hydra configs for LIBERO MoDE and SMoDP variants.
- `mode/`: training, dataset, model, rollout, evaluation code.
- `preprocess/`: contains an existing prototype `skill_annotation.py`.
- `LIBERO/`: LIBERO submodule/directory.

## 1. Existing skill annotation / semantic skill / VLM annotation modules

There is already a prototype file:

`preprocess/skill_annotation.py`

It describes “Offline VLM-based skill annotation for SMoDP” and contains:

- a basic skill extraction prompt;
- a temporal partition prompt;
- fallback heuristic annotations;
- LIBERO HDF5 traversal;
- optional local HuggingFace VLM loading.

However, this prototype is not the requested independent pipeline. It outputs a benchmark-level JSON-style annotation, uses frame-index boundaries, has fallback behavior that can silently replace failed VLM output with task-level labels, and does not implement the requested first-demo template + later-demo template reuse workflow. The new `skill_annotation/` directory is intentionally separate and does not modify this original prototype.

## 2. Main training entry points

Observed training entry points:

- `mode/training_libero.py`: Hydra config `conf/config_libero.yaml`, model target `mode.models.mode_agent.MoDEAgent`.
- `mode/training_libero_smodp.py`: Hydra config `conf/config_libero_smodp.yaml`, model target `mode.models.smodp_agent.SMoDPAgent`.

The README still mentions `python mode/training.py`, but the cloned repository contains `training_libero.py` and `training_libero_smodp.py` rather than `mode/training.py`.

## 3. Dataset episode/demo organization

For LIBERO, dataset paths are obtained from LIBERO benchmark metadata:

- `mode/datasets/libero_dataset.py`
- `mode/datasets/libero_data_module.py`

Both call `get_benchmark(benchmark_name)()` and use `benchmark_instance.get_task_demonstration(i)` to locate demonstration HDF5 files under either LIBERO default dataset path or `custom_data_path` from config.

The prototype `preprocess/skill_annotation.py` assumes HDF5 layout:

- `data/demo_*`
- each demo has `actions`
- optionally `obs/agentview_rgb`

The active dataloader uses LIBERO helper functions from:

`mode/datasets/utils/libero_utils.py`

and wraps returned datasets with LIBERO `SequenceVLDataset` or this repo's `TranslatedSequenceVLDataset`.

## 4. Current data reading logic

Primary data reading path for training:

1. `conf/datamodule/libero.yaml` selects `_target_: mode.datasets.libero_data_module.LiberoDataModule`.
2. `LiberoDataModule._initialize_datasets()` calls `get_dataset(...)` for each LIBERO task demonstration HDF5.
3. The returned LIBERO sequence dataset is wrapped in `TranslatedSequenceVLDataset`.
4. `TranslatedSequenceVLDataset.__getitem__()` returns a dictionary with:
   - `rgb_obs/rgb_static`
   - `rgb_obs/rgb_gripper`
   - `robot_obs`
   - `actions`
   - `lang_text`
   - `idx`

There is also `mode/datasets/libero_dataset.py`, but the current `conf/datamodule/libero.yaml` target goes through `libero_data_module.py`.

## 5. Best place to save per-frame skill labels

For the requested offline pipeline, the safest place is outside the original dataset HDF5 files:

`/home/dxl/MOE/annotations/<task_name>/<episode_id>_frame_labels.json`

and compact numpy arrays:

`/home/dxl/MOE/annotations/<task_name>/<episode_id>_skill_ids.npy`

This avoids mutating LIBERO data files and preserves the original repository/dataset structure. Later training integration can load these labels as sidecar metadata.

## 6. Files to modify later for training integration

Priority order for connecting labels to training:

1. `mode/datasets/libero_data_module.py`
   - Add config args such as `skill_annotation_dir` and `use_skill_labels`.
   - Extend `TranslatedSequenceVLDataset` to know task name / demo id / sequence start frame, then attach `skill_id` and `skill_label` to each batch item.

2. `conf/datamodule/libero.yaml`
   - Add annotation directory and enable flag.

3. `mode/models/smodp_agent.py`
   - It already checks `dataset_batch.get("skill_label", None)` and falls back to `lang_text`. Once loader returns real `skill_label`, the agent can use them for contrastive alignment.

4. `conf/model/smodp_agent.yaml`
   - It already has `skill_annotations_path: null`. If the integration uses a single aggregate JSON, set this path; if labels are loaded in the dataloader, this may remain optional.

5. Optional evaluation/routing diagnostics:
   - `mode/models/networks/smodp_dit.py`
   - `mode/models/networks/skill_predictor.py`
   - logging callbacks or rollout/evaluation code.

## 7. MoDE_Diffusion_Policy vs full SMoDP official implementation

The README identifies the base project as `MoDE_Diffusion_Policy` and cites the MoDE paper. The repository also contains SMoDP-labeled additions:

- `mode/training_libero_smodp.py`
- `conf/config_libero_smodp.yaml`
- `conf/model/smodp_agent.yaml`
- `mode/models/smodp_agent.py`
- `mode/models/networks/smodp_dit.py`
- `mode/models/networks/skill_predictor.py`
- `mode/models/networks/contrastive_losses.py`
- `preprocess/skill_annotation.py`

So the current code is best understood as a MoDE_Diffusion_Policy-derived implementation with SMoDP-style extensions, not a clean official full SMoDP release.

## 8. MoE expert routing related code

MoDE routing:

- `mode/models/networks/modedit.py`
  - Contains MoDE transformer and routing-related classes, including `CondRouterMLP` and MoE expert logic used by `conf/model/mode_agent.yaml`.

SMoDP routing:

- `mode/models/networks/smodp_dit.py`
  - `SMoDPRouter`: MLP router returning selected expert probabilities/masks.
  - `SMoDPBlock`: uses `z_skill` and `skill_proj`; action-token routing is made chunk-consistent by expanding the skill-token route across action tokens.
  - `SMoDPDiT`: owns `SkillPredictor`, `skill_cond_proj`, SMoDP blocks, load-balancing loss, router z-loss, and contrastive-routing probability accessors.

Skill prediction:

- `mode/models/networks/skill_predictor.py`
  - Cross-attention skill predictor producing `z_skill` from context tokens.

Training use:

- `mode/models/smodp_agent.py`
  - Uses `dataset_batch.get("skill_label")`, falls back to `lang_text`, computes InterCL/IntraCL losses when skill labels are available, and calls inner model routing/skill embedding methods.

## New independent pipeline added

The new requested pipeline lives under:

`/home/dxl/MOE/skill_annotation/`

It produces sidecar outputs under:

`/home/dxl/MOE/annotations/`

No original repository files were deleted or structurally modified.
