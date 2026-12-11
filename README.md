# XIRL Robosuite Experiments

XIRL-style representation pretraining and SAC reinforcement learning for two robosuite tasks:

- `assembly` (`TwoArmAssembly`)
- `handover` (`TwoArmHandover`)

The code supports configurable branches for observation type, reward type, observation masking, and learned-reward image masking.

## Setup

### 1. Create a conda environment

Tested with Python 3.10:

```bash
conda create -n xirl_robo python=3.10
conda activate xirl_robo
```

### 2. Install Python dependencies

From the repository root:

```bash
pip install -r requirements.txt
```

This installs PyTorch, robosuite simulation dependencies (MuJoCo, mink, etc.), R3M, torchkit, and the other packages used by this repo.

### 3. Install robosuite (editable)

robosuite is **not** listed in `requirements.txt`. Install your local robosuite clone in editable mode:

```bash
pip install -e /path/to/robosuite
```

Use a robosuite version compatible with this codebase (MuJoCo 3.x, two-arm tasks). All other commands below assume you are in the repo root with this environment activated:

```bash
cd /path/to/xirl
```

## Repository Layout

| Path | Description |
|------|-------------|
| `pretrain.py` | Core representation pretraining loop |
| `pretrain_assembly.py`, `pretrain_handover.py` | Task-specific pretraining launchers |
| `compute_goal_embedding.py` | Compute goal embeddings after pretraining |
| `train_policy.py` | Core SAC training loop |
| `rl_assembly_learned_reward.py`, `rl_handover_learned_reward.py` | RL with learned visual reward |
| `rl_assembly_env_reward.py`, `rl_handover_env_reward.py` | RL with robosuite environment reward |
| `rollout_ckpts_r3m.py` | Roll out saved checkpoints and log trajectories |
| `visualize_rollout_reward.py` | Visualize learned rewards on rollouts |
| `configs/constants.py` | Task names, branch settings, mask rules, env kwargs |
| `configs/robosuite/pretraining/` | Pretraining configs |
| `configs/robosuite/rl/` | RL configs |
| `utils.py` | Environment creation, masking, replay-buffer helpers |
| `sac/` | SAC agent, wrappers (R3M obs, learned reward), replay buffers |
| `xirl/` | Core XIRL pretraining library |
| `datasets/mydata/` | Demonstrations, pretrain runs, RL runs |
| `scripts/run_selected_experiments.sh` | Run the main 11-experiment suite |

## Experiment Branches

RL launchers use absl flags with PascalCase names. Key branches:

**Observation (`--Obs`)**

| Value | Description |
|-------|-------------|
| `lowdim` | Low-dimensional object observations |
| `r3m` | R3M image embeddings |

**Observation mask (`--ObsMask`)** — only when `--Obs=r3m`

| Value | Description |
|-------|-------------|
| `Masked` | Keep task objects and robot geoms |
| `Raw` | Keep all geoms |

**Reward (`--Reward`)**

| Value | Description |
|-------|-------------|
| `LearnedRew` | Learned visual reward only |
| `LearnedWSparseRew` | Learned reward + sparse success/drop bonuses |
| `SparseRew` | Robosuite sparse environment reward |
| `EnvRew` | Robosuite dense environment reward (handover only) |

**Learned reward image (`--RewardImg`)** — learned-reward launchers only

| Value | Description |
|-------|-------------|
| `Masked` | Object-masked rendered images |
| `Raw` | Full rendered images |

**Visual encoder (`--VisEnc`)** — learned-reward launchers only

| Value | Description |
|-------|-------------|
| `MaskedDr` | Encoder from `pretrain_runs_MaskedDr` |
| `RawDr` | Encoder from `pretrain_runs_RawDr` |
| `auto` | Infer from `--pretrained_path` |

Reward behavior:

- `LearnedRew`: uses pretrained encoder, `success_bonus=0`, `drop_bonus=0`
- `LearnedWSparseRew`: uses pretrained encoder, `success_bonus=1`, `drop_bonus=-30`
- `SparseRew`: no pretrained path, sparse env reward
- `EnvRew`: no pretrained path, dense env reward

## Pretraining

Pretraining launchers use absl flags to resolve the experiment name and output path.

| Flag | Description |
|------|-------------|
| `--algo` | `xirl`, `lifs`, `tcn`, `goal_classifier`, `raw_imagenet` |
| `--VisEnc` | `MaskedDr` or `RawDr` — selects the parent folder (`pretrain_runs_MaskedDr` / `pretrain_runs_RawDr`) |
| `--unique_name` | Append a unique id to the run folder name |
| `--dry_run` | Print resolved name and paths without launching training |
| `--pretrain_dir` | Optional override for the parent output directory |

The run folder name is auto-generated as `dataset=<task>_algo=<algo>` (same naming scheme RL expects).

Assembly, MaskedDr:

```bash
python pretrain_assembly.py --algo=xirl --VisEnc=MaskedDr
```

Handover, RawDr:

```bash
python pretrain_handover.py --algo=xirl --VisEnc=RawDr
```

Check what the parser resolves without training:

```bash
python pretrain_assembly.py --algo=xirl --VisEnc=MaskedDr --dry_run
```

Pretrained checkpoints are saved under:

```text
datasets/mydata/<task>/pretrain_runs_MaskedDr/dataset=<task>_algo=<algo>/
datasets/mydata/<task>/pretrain_runs_RawDr/dataset=<task>_algo=<algo>/
```

## Reinforcement Learning

### Run the main experiment suite

The script `scripts/run_selected_experiments.sh` runs 11 experiments (seeds `0,1,2` by default):

```bash
bash scripts/run_selected_experiments.sh
```

Override seeds or device:

```bash
SEEDS=0,3 DEVICE=cuda:0 bash scripts/run_selected_experiments.sh
```

Pretrained paths default to the `MaskedDr` / `RawDr` runs under `datasets/mydata/`. Override with environment variables if needed:

```bash
export HANDOVER_MASKEDDR_PRETRAIN=datasets/mydata/handover/pretrain_runs_MaskedDr/dataset=handover_algo=xirl
export ASSEMBLY_RAWDR_PRETRAIN=datasets/mydata/assembly/pretrain_runs_RawDr/dataset=assembly_algo=xirl
```

### Example commands

Handover learned reward with masked observations and masked reward images:

```bash
python rl_handover_learned_reward.py \
  --VisEnc=MaskedDr \
  --Reward=LearnedWSparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Masked \
  --seeds=0,3
```

Assembly sparse environment reward, low-dimensional observations:

```bash
python rl_assembly_env_reward.py \
  --Reward=SparseRew \
  --Obs=lowdim \
  --seeds=0,3
```

You can pass `--pretrained_path` explicitly instead of `--VisEnc` when needed. RL runs are saved under `datasets/mydata/<task>/rl_runs/`.

### Seed syntax

- `--seeds=0,3` runs seeds `0`, `1`, and `2`
- `--seeds=0,1` runs seed `0` only
- `--seeds=0,0` runs no training jobs (useful for parser smoke tests)

Experiment names are generated automatically from task, reward, visual encoder, observation, masks, and optional `--unique_name`.

## Rollouts and Visualization

Roll out checkpoints (settings inferred from experiment folder):

```bash
python rollout_ckpts_r3m.py --exp_dir datasets/mydata/handover/rl_runs/<experiment>/0
```

Visualize learned rewards on rollout frames:

```bash
python visualize_rollout_reward.py --rollout_dir <path_to_rollout_frames>
```

## Notes

- Low-dimensional policies (`--Obs=lowdim`) do not use `--ObsMask`.
- Learned-reward runs can still use `--RewardImg` with lowdim policies; the reward is computed from rendered images.
- Assembly does not support `--Reward=EnvRew`.
- For mask debugging, see the visual mask check snippets in git history or run `utils.make_env` with `render_masked_observation` as in `utils.py`.

## Citation

This codebase extends [XIRL: Cross-embodiment Inverse Reinforcement Learning](https://x-irl.github.io/). If you use the original XIRL method or dataset, please cite:

```bibtex
@article{zakka2021xirl,
    title = {XIRL: Cross-embodiment Inverse Reinforcement Learning},
    author = {Zakka, Kevin and Zeng, Andy and Florence, Pete and Tompson, Jonathan and Bohg, Jeannette and Dwibedi, Debidatta},
    journal = {Conference on Robot Learning (CoRL)},
    year = {2021}
}
```
