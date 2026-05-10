import random
import re
from typing import List, Sequence, Tuple
from PIL import Image
from google import genai
import numpy as np
from google.genai import types

BASE_PROMPT = """You are an expert roboticist tasked to predict task completion percentages for frames of a robot for the task of {task_description}.
The task completion percentages are between 0 and 100, where 100 corresponds to full task completion. We provide several examples of the robot performing the task at various stages and their corresponding task completion percentages. 
Note that these frames are in random order, so please pay attention to the individual frames when reasoning about task completion percentage."""

INSTRUCTION_PROMPT = """In the initial robot scene, the task completion percentage is 0.
If the task is completed, the task completion percentage is 100.
Now, for the task of {task_description}, output the task completion percentage for the following frames that are presented in random order. 
For each frame, format your response as follows: 

Frame [idx]: Frame Description: [frame_description], Task Completion Percentages: [task_completion_percentage]%
"""

class GVLRewardModel:
    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash", frame_freq: int = 5, task_description: str = None):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.frame_freq = frame_freq
        self.task_description = task_description
        
    def _subsample(self, frames: Sequence[Image.Image]) -> Tuple[List[Image.Image], List[int]]:
        if len(frames) == 0:
            return [], []
        if len(frames) == 1:
            return [frames[0]], [0]
        indices = list(range(0, len(frames), self.frame_freq))
        if indices[-1] != len(frames) - 1:
            indices.append(len(frames) - 1)
        sampled = [frames[i] for i in indices]
        return sampled, indices
      
    def _shuffle(self, frames: Sequence[Image.Image]):
        idx = list(range(len(frames)))
        random.shuffle(idx)
        shuffled = [frames[i] for i in idx]
        inv = [0] * len(idx)
        for new_i, old_i in enumerate(idx):
            inv[old_i] = new_i
        return shuffled, inv
      
    def _build_prompt(self, frames: Sequence[Image.Image]):
        prompt_sequence = [BASE_PROMPT.format(task_description=self.task_description)]
        initial_frame = frames[0]
        prompt_sequence.append("Initial robot scene:")
        prompt_sequence.append(initial_frame)
        prompt_sequence.append("Task completion percentage:")
        prompt_sequence.append(INSTRUCTION_PROMPT.format(task_description=self.task_description))
        shuffled_frames, inv = self._shuffle(frames[1:])
        for i, frame in enumerate(shuffled_frames):
            prompt_sequence.append(f"Frame {i}:")
            prompt_sequence.append(frame)
        return prompt_sequence, inv
      
    def _parse_response(self, response: str) -> List[float]:
        matches = re.findall(r"Task Completion Percentages:\s*([0-9]*\.?[0-9]+)\s*%", response)
        return [float(m) for m in matches]

    def _interpolate_rewards(self, length: int, sampled_indices: List[int], sampled_rewards: List[float]) -> List[float]:
        if length == 0:
            return []
        if len(sampled_indices) == 1:
            return [sampled_rewards[0]] * length
        full = [0.0] * length
        for seg in range(len(sampled_indices) - 1):
            left_idx = sampled_indices[seg]
            right_idx = sampled_indices[seg + 1]
            left_val = sampled_rewards[seg]
            right_val = sampled_rewards[seg + 1]
            span = right_idx - left_idx
            if span == 0:
                full[left_idx] = left_val
                continue
            for i in range(left_idx, right_idx + 1):
                alpha = (i - left_idx) / span
                full[i] = left_val + (right_val - left_val) * alpha
        return full
      
    def get_reward(self, frames: Sequence[Image.Image]) -> List[float]:
        frames = frames[:, ::-1, :, :]
        frames = [Image.fromarray(im.astype("uint8")) for im in frames]
        sampled_frames, sampled_indices = self._subsample(frames)
        if len(sampled_frames) == 0:
            return []
        if len(sampled_frames) == 1:
            return [0.0]
        prompt_sequence, inv = self._build_prompt(sampled_frames)
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt_sequence,
            config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=128), 
                media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW),
        )
        print(response.usage_metadata)
        rewards = self._parse_response(response.text or "")
        if len(rewards) < len(inv):
            rewards = rewards + [rewards[-1] if rewards else 0.0] * (len(inv) - len(rewards))
        rewards = rewards[: len(inv)]
        ordered = [0.0] * len(sampled_frames)
        ordered[0] = 0.0
        for i in range(len(inv)):
            ordered[i + 1] = rewards[inv[i]]
        return np.array(self._interpolate_rewards(len(frames), sampled_indices, ordered))
