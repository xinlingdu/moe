# GitHub submission log

Date: 2026-07-05

## Goal

Submit the current offline semantic skill annotation pipeline to the GitHub repository and open a pull request.

## Repository

- Local repo: `/home/dxl/MOE`
- Remote origin: `https://github.com/zhuolifeng/moe.git`
- Base branch: `main`
- Feature branch: `feat/offline-skill-annotation-pipeline`

## Local actions performed

1. Verified the working tree contained the new `skill_annotation/` pipeline plus generated local outputs under `annotations/` and `data/lerobot_libero_sample/`.
2. Added `.gitignore` entries for generated local artifacts:
   - `/annotations/`
   - `/data/lerobot_libero_sample/`
3. Ran syntax and mock pipeline checks:
   - `python -m compileall -q skill_annotation`
   - `python skill_annotation/run_skill_annotation.py --mode dry_run --output_dir /tmp/moe_skill_annotation_pr_check --vlm_mode mock`
4. Verified dry-run outputs included:
   - `skill_template.json`
   - `demo_000001_skill_segments.json`
   - `demo_000001_frame_labels.json`
   - `demo_000001_skill_ids.npy`
   - `demo_000002_skill_segments.json`
   - `demo_000002_frame_labels.json`
   - `demo_000002_skill_ids.npy`
5. Created local commit:
   - `024036c feat: add offline skill annotation pipeline`

## Push / PR status

Attempted to push:

```bash
git push -u origin feat/offline-skill-annotation-pipeline
```

Result:

```text
fatal: could not read Username for 'https://github.com': 没有那个设备或地址
```

The environment does not currently have GitHub authentication configured:

- `gh` CLI is not installed.
- `GITHUB_TOKEN` is not set.
- `~/.git-credentials` does not exist.
- `~/.config/gh/hosts.yml` does not exist.
- `~/.netrc` exists but does not contain `github.com` credentials.

Therefore the branch and commits are ready locally, but the push and pull request creation cannot be completed until GitHub credentials are provided.

## Next command after credentials are configured

After configuring GitHub authentication, run:

```bash
cd /home/dxl/MOE
git push -u origin feat/offline-skill-annotation-pipeline
```

Then create a PR from:

```text
feat/offline-skill-annotation-pipeline -> main
```

Suggested PR title:

```text
feat: add offline semantic skill annotation pipeline
```

Suggested PR summary:

```text
## Summary
- Add an independent offline semantic skill annotation pipeline under skill_annotation/
- Support first-demo open-vocabulary skill discovery and template-based later-demo segmentation
- Export temporal skill segments, frame-level labels, and compact NumPy skill-id arrays
- Add mock VLM mode, OpenAI-compatible/Gemini/Anthropic-style VLM hooks, video utilities, postprocessing checks, and usage docs
- Ignore generated local annotations and sample video artifacts

## Test Plan
- python -m compileall -q skill_annotation
- python skill_annotation/run_skill_annotation.py --mode dry_run --output_dir /tmp/moe_skill_annotation_pr_check --vlm_mode mock
```
