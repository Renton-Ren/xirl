# coding=utf-8
# Copyright 2025 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Environment wrappers."""

import abc
import collections
import os
import time
import typing
import cv2
from configs.constants import MASK_BRANCHES, OBJECT_MASK_RULES, TASKS
import gym
import imageio
import numpy as np
import torch
from xirl.models import SelfSupervisedModel

# ========r3m=========
from r3m import load_r3m
# ==================================

TimeStep = typing.Tuple[np.ndarray, float, bool, dict]
ModelType = SelfSupervisedModel
TensorType = torch.Tensor
DistanceFuncType = typing.Callable[[float], float]
InfoMetric = typing.Mapping[str, typing.Mapping[str, typing.Any]]


class FrameStack(gym.Wrapper):
  """Stack the last k frames of the env into a flat array.

  This is useful for allowing the RL policy to infer temporal information.

  Reference: https://github.com/ikostrikov/jaxrl/
  """

  def __init__(self, env, k):
    """Constructor.

    Args:
      env: A gym env.
      k: The number of frames to stack.
    """
    super().__init__(env)

    assert isinstance(k, int), "k must be an integer."

    self._k = k
    self._frames = collections.deque([], maxlen=k)

    shp = env.observation_space.shape
    self.observation_space = gym.spaces.Box(
        low=env.observation_space.low.min(),
        high=env.observation_space.high.max(),
        shape=((shp[0] * k,) + shp[1:]),
        dtype=env.observation_space.dtype,
    )
    # this is the obs space that containg the max and min of each obs vector and the shape

  def reset(self):
    obs = self.env.reset()
    if isinstance(obs, tuple):
      obs = obs[0]
    #obs = np.asarray(obs, dtype=np.float32).ravel() 
    for _ in range(self._k):
      self._frames.append(obs)
    return self._get_obs()

  def step(self, action):
    obs, reward, done, info = self.env.step(action)
    #obs = np.asarray(obs, dtype=np.float32).ravel()
    self._frames.append(obs)
    return self._get_obs(), reward, done, info

  def _get_obs(self):
    assert len(self._frames) == self._k
    return np.concatenate(list(self._frames), axis=0)


class ActionRepeat(gym.Wrapper):
  """Repeat the agent's action N times in the environment.

  Reference: https://github.com/ikostrikov/jaxrl/
  """

  def __init__(self, env, repeat):
    """Constructor.

    Args:
      env: A gym env.
      repeat: The number of times to repeat the action per single underlying env
        step.
    """
    super().__init__(env)

    assert repeat > 1, "repeat should be greater than 1."
    self._repeat = repeat

  def step(self, action):
    total_reward = 0.0
    for _ in range(self._repeat):
      obs, rew, done, info = self.env.step(action)
      total_reward += rew
      if done:
        break
    return obs, total_reward, done, info


class RewardScale(gym.Wrapper):
  """Scale the environment reward."""

  def __init__(self, env, scale):
    """Constructor.

    Args:
      env: A gym env.
      scale: How much to scale the reward by.
    """
    super().__init__(env)

    self._scale = scale

  def step(self, action):
    obs, reward, done, info = self.env.step(action)
    reward *= self._scale
    return obs, reward, done, info


class EpisodeMonitor(gym.ActionWrapper):
  """A class that computes episode metrics.

  At minimum, episode return, length and duration are computed. Additional
  metrics that are logged in the environment's info dict can be monitored by
  specifying them via `info_metrics`.

  Reference: https://github.com/ikostrikov/jaxrl/
  """

  def __init__(self, env):
    super().__init__(env)

    self._reset_stats()
    self.total_timesteps: int = 0

  def _reset_stats(self):
    self.reward_sum: float = 0.0
    self.episode_length: int = 0
    self.start_time = time.time()

  def step(self, action):
    obs, rew, terminated, truncated, info = self.env.step(action)
    done = terminated or truncated

    self.reward_sum += rew
    self.episode_length += 1
    self.total_timesteps += 1
    info["total"] = {"timesteps": self.total_timesteps}

    if done:
      info["episode"] = dict()
      info["episode"]["return"] = self.reward_sum
      info["episode"]["length"] = self.episode_length
      info["episode"]["duration"] = time.time() - self.start_time

    return obs, rew, done, info

  def reset(self):
    self._reset_stats()
    return self.env.reset()


class VideoRecorder(gym.Wrapper):
  """Wrapper for rendering and saving rollouts to disk.

  Reference: https://github.com/ikostrikov/jaxrl/
  """

  def __init__(
      self,
      env,
      save_dir,
      resolution = (512, 512), # originally (128, 128)
      fps = 30,
  ):
    super().__init__(env)

    self.save_dir = save_dir
    os.makedirs(save_dir, exist_ok=True)

    self.height, self.width = resolution
    self.fps = fps
    self.enabled = True
    self.current_episode = 0
    self.frames = []

  def step(self, action):
    frame = np.flipud(self.env.sim.render(camera_name="frontview", width=1280, height=720))
    if frame.shape[:2] != (self.height, self.width):
      frame = cv2.resize(
          frame,
          dsize=(self.width, self.height),
          interpolation=cv2.INTER_CUBIC,
      )
    self.frames.append(frame)
    observation, reward, done, info = self.env.step(action)
    if done:
      filename = os.path.join(self.save_dir, f"{self.current_episode}.mp4")
      imageio.mimsave(filename, self.frames, fps=self.fps)
      self.frames = []
      self.current_episode += 1
    return observation, reward, done, info


# ========================================= #
# Learned reward wrappers.
# ========================================= #

# Note: While the below classes provide a nice wrapper API, they are not
# efficient for training RL policies as rewards are computed individually at
# every `env.step()` and so cannot take advantage of batching on the GPU.
# For actually training policies, it is better to use the learned replay buffer
# implementations in `sac.replay_buffer.py`. These store transitions in a
# staging buffer which is forwarded as a batch through the GPU.

class LearnedVisualReward(abc.ABC, gym.Wrapper):
  """Base wrapper class that replaces the env reward with a learned one.

  Subclasses should implement the `_get_reward_from_image` method.
  """

  def __init__(
      self,
      env,
      model,
      device,
      res_hw = None,
  ):
    """Constructor.

    Args:
      env: A gym env.
      model: A model that ingests RGB frames and returns embeddings. Should be a
        subclass of `xirl.models.SelfSupervisedModel`.
      device: Compute device.
      res_hw: Optional (H, W) to resize the environment image before feeding it
        to the model.
    """
    super().__init__(env)

    self._device = device
    self._model = model.to(device).eval()
    self._res_hw = res_hw

  def _to_tensor(self, x):
    x = torch.from_numpy(x).permute(2, 0, 1).float()[None, None, Ellipsis]
    # TODO(kevin): Make this more generic for other preprocessing.
    x = x / 255.0
    x = x.to(self._device)
    return x

  def _render_obs(self):
    """Render the pixels at the desired resolution."""
    # TODO(kevin): Make sure this works for mujoco envs.
    pixels = self.env.render(mode="rgb_array")
    if self._res_hw is not None:
      h, w = self._res_hw
      pixels = cv2.resize(pixels, dsize=(w, h), interpolation=cv2.INTER_CUBIC)
    return pixels

  @abc.abstractmethod
  def _get_reward_from_image(self, image):
    """Forward the pixels through the model and compute the reward."""

  def step(self, action):
    obs, env_reward, done, info = self.env.step(action)
    # We'll keep the original env reward in the info dict in case the user would
    # like to use it in conjunction with the learned reward.
    info["env_reward"] = env_reward
    pixels = self._render_obs()
    learned_reward = self._get_reward_from_image(pixels)
    return obs, learned_reward, done, info


class DistanceToGoalLearnedVisualReward(LearnedVisualReward):
  """Replace the environment reward with distances in embedding space."""

  def __init__(
      self,
      goal_emb,
      distance_scale = 1.0,
      **base_kwargs,
  ):
    """Constructor.

    Args:
      goal_emb: The goal embedding.
      distance_scale: Scales the distance from the current state embedding to
        that of the goal state. Set to `1.0` by default.
      **base_kwargs: Base keyword arguments.
    """
    super().__init__(**base_kwargs)

    self._goal_emb = np.atleast_2d(goal_emb)
    self._distance_scale = distance_scale

  def _get_reward_from_image(self, image):
    """Forward the pixels through the model and compute the reward."""
    image_tensor = self._to_tensor(image)
    emb = self._model.infer(image_tensor).numpy().embs
    dist = -1.0 * np.linalg.norm(emb - self._goal_emb)
    dist *= self._distance_scale
    return dist


class GoalClassifierLearnedVisualReward(LearnedVisualReward):
  """Replace the environment reward with the output of a goal classifier."""

  def _get_reward_from_image(self, image):
    """Forward the pixels through the model and compute the reward."""
    image_tensor = self._to_tensor(image)
    prob = torch.sigmoid(self._model.infer(image_tensor).embs)
    return prob.item()

class ResetObs0Only:
  def __init__(self, env):
    self.env = env
  def reset(self):
    obs, _ = self.env.reset()
    return obs
  def __getattr__(self, name):
    return getattr(self.env, name)

class FrozenDOFWrapper:
  def __init__(self, env):
        self.env = env

  def step(self, action):
        if self.env.frozen_arm0:
            #action[0:7] = 0
            action[6] = 1

        obs, _, done, info = self.env.step(action)

        reward = self.reward()
        return obs, reward, done, info


  def __getattr__(self, name):
        return getattr(self.env, name)


# ===========R3M==============
class R3MEmbeddingWrapper(gym.ObservationWrapper):
    def __init__(self, env, shape=(224, 224), device="cuda", task="assembly", mask="Masked"):
        super().__init__(env)
        self._device = device
        self._shape = shape  # (H, W) for R3M input
        self._task = task
        self._mask = mask
        
        # 1. Load R3M
        # Ensure you match the model size (resnet18 = 512 dim)
        self._r3m = load_r3m("resnet18")
        self._r3m.to(self._device)
        self._r3m.eval()
        
        # 2. Define Output Space (R3M ResNet18 output is 512)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(512,), dtype=np.float32
        )

        # 3. Setup Masking Logic
        self.sim = self.env.unwrapped.sim
        self.mask_ids = self._get_safe_mask_ids(self.sim)

    def _get_safe_mask_ids(self, sim):
        """Return segmentation geom IDs for raw or task-specific object masking."""
        if self._mask == "Raw":
            return list(range(sim.model.ngeom))
        if self._mask not in MASK_BRANCHES:
            raise ValueError(f"Unsupported masking branch: {self._mask}")
        if self._task not in TASKS:
            raise ValueError(f"Unsupported task: {self._task}")

        rules = OBJECT_MASK_RULES[self._task]
        valid_ids = []
        for i, name in enumerate(sim.model.geom_names):
            is_target = any(k in name for k in rules["keep"])
            is_garbage = any(k in name for k in rules["ignore"])
            if is_target and not is_garbage:
                valid_ids.append(i)
        return valid_ids

    def _render_masked_obs(self):
        """
        Manually renders the scene to get the Masked RGB Image.
        """
        # Ensure physics are up to date
        self.sim.forward()
        
        # 1. Render RGB and Segmentation manually
        render_h, render_w = 224, 224
        
        img = self.sim.render(camera_name="agentview", width=render_w, height=render_h, depth=False)
        seg = self.sim.render(camera_name="agentview", width=render_w, height=render_h, depth=False, segmentation=True)

        # 2. Flip upright (Mujoco renders upside down)
        img = np.flipud(img)
        seg = np.flipud(seg)

        # 3. Extract Geom IDs from segmentation
        if seg.ndim == 3 and seg.shape[-1] == 2:
            seg = seg[..., 1]
        elif seg.ndim == 3 and seg.shape[-1] == 1:
            seg = seg[..., 0]
        
        # 4. Create Boolean Mask
        mask = np.isin(seg, self.mask_ids)
        
        # 5. Apply Mask to Image (Broadcast mask to 3 channels)
        mask_3d = np.repeat(mask[..., None], 3, axis=-1)
        masked_img = np.where(mask_3d, img, 0) # Set background to black (0)

        # 6. Resize to R3M input size (224, 224)
        final_img = cv2.resize(masked_img, self._shape, interpolation=cv2.INTER_AREA)
        
        return final_img

    def reset(self, **kwargs):
        ret = self.env.reset(**kwargs)
        if isinstance(ret, tuple) and len(ret) == 2:
            return self.observation(ret[0]), ret[1]
        else:
            return self.observation(ret)

    def step(self, action):
        ret = self.env.step(action)
        
        if len(ret) == 5:
            obs, reward, terminated, truncated, info = ret
            extras = (reward, terminated, truncated, info)
        else:
            obs, reward, done, info = ret
            extras = (reward, done, info)

        # Compute Embedding
        embedding = self.observation(obs)
        
        return (embedding,) + extras

    def observation(self, obs):
        """
        Input:  obs (Ignored)
        Output: R3M Embedding of the MASKED image
        """
        # 1. GENERATE MASKED IMAGE
        image = self._render_masked_obs()

        # 2. FAST INFERENCE (Direct to Tensor)
        try:
            # Numpy -> GPU Tensor immediately
            img_tensor = torch.from_numpy(image).to(self._device, non_blocking=True).float()
            
            # (H, W, C) -> (1, C, H, W)
            img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
            
            # 3. PASS RAW TENSOR (0-255) TO MODEL
            # R3M normalizes internally.
            with torch.no_grad():
                embedding = self._r3m(img_tensor)

            return embedding.cpu().numpy().squeeze()
            
        except Exception as e:
            print(f"[R3M Critical Error] {e}")
            return np.zeros(512, dtype=np.float32)