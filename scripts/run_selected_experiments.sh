#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SEEDS="${SEEDS:-0,3}"
DEVICE="${DEVICE:-cuda:0}"

ASSEMBLY_MASKEDDR_PRETRAIN="${ASSEMBLY_MASKEDDR_PRETRAIN:-$ROOT_DIR/datasets/mydata/assembly/pretrain_runs_MaskedDr/dataset=assembly_algo=xirl}"
ASSEMBLY_RAWDR_PRETRAIN="${ASSEMBLY_RAWDR_PRETRAIN:-$ROOT_DIR/datasets/mydata/assembly/pretrain_runs_RawDr/dataset=assembly_algo=xirl}"
HANDOVER_MASKEDDR_PRETRAIN="${HANDOVER_MASKEDDR_PRETRAIN:-$ROOT_DIR/datasets/mydata/handover/pretrain_runs_MaskedDr/dataset=handover_algo=xirl}"
HANDOVER_RAWDR_PRETRAIN="${HANDOVER_RAWDR_PRETRAIN:-$ROOT_DIR/datasets/mydata/handover/pretrain_runs_RawDr/dataset=handover_algo=xirl}"

run() {
  echo
  echo ">>> $*"
  "$@"
}

echo "Running selected RL experiments with --seeds=${SEEDS}"
echo "Starting with pretrain_runs_RawDr experiments."

# Handover RawDr: masked R3M observations, raw learned-reward images.
run python rl_handover_learned_reward.py \
  --pretrained_path="$HANDOVER_RAWDR_PRETRAIN" \
  --VisEnc=RawDr \
  --Reward=LearnedWSparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Raw \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_handover_learned_reward.py \
  --pretrained_path="$HANDOVER_RAWDR_PRETRAIN" \
  --VisEnc=RawDr \
  --Reward=LearnedRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Raw \
  --seeds="$SEEDS" \
  --device="$DEVICE"

# Assembly RawDr: masked R3M observations, raw learned-reward images.
run python rl_assembly_learned_reward.py \
  --pretrained_path="$ASSEMBLY_RAWDR_PRETRAIN" \
  --VisEnc=RawDr \
  --Reward=LearnedWSparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Raw \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_assembly_learned_reward.py \
  --pretrained_path="$ASSEMBLY_RAWDR_PRETRAIN" \
  --VisEnc=RawDr \
  --Reward=LearnedRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Raw \
  --seeds="$SEEDS" \
  --device="$DEVICE"

# Handover MaskedDr: masked R3M observations; learned rewards use masked reward images.
run python rl_handover_learned_reward.py \
  --pretrained_path="$HANDOVER_MASKEDDR_PRETRAIN" \
  --VisEnc=MaskedDr \
  --Reward=LearnedWSparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_handover_env_reward.py \
  --Reward=SparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_handover_learned_reward.py \
  --pretrained_path="$HANDOVER_MASKEDDR_PRETRAIN" \
  --VisEnc=MaskedDr \
  --Reward=LearnedRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_handover_env_reward.py \
  --Reward=EnvRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

# Assembly MaskedDr: masked R3M observations; learned rewards use masked reward images.
run python rl_assembly_learned_reward.py \
  --pretrained_path="$ASSEMBLY_MASKEDDR_PRETRAIN" \
  --VisEnc=MaskedDr \
  --Reward=LearnedWSparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_assembly_env_reward.py \
  --Reward=SparseRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

run python rl_assembly_learned_reward.py \
  --pretrained_path="$ASSEMBLY_MASKEDDR_PRETRAIN" \
  --VisEnc=MaskedDr \
  --Reward=LearnedRew \
  --Obs=r3m \
  --ObsMask=Masked \
  --RewardImg=Masked \
  --seeds="$SEEDS" \
  --device="$DEVICE"

echo
echo "All selected experiment commands completed."
