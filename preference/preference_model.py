import numpy as np
import google.generativeai as genai
from PIL import Image, ImageTk
import imageio
import re
import tkinter as tk
from abc import ABC, abstractmethod
from utils import *
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
import logging

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class VLMPreferenceModel:
    
    def __init__(self, 
                 task_description,
                 example_frames_path=None,
                 example_response=None,
                 max_workers=4):
        genai.configure(api_key="AIzaSyAC6CXTgbfE96TLDp_sSXkt3YLnP9YpoXI")
        self.model = genai.GenerativeModel("models/gemini-2.0-flash")
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        
        self.PROMPT = f"""The goal for the robotic arm is to {task_description}.
        You are given two frames (Frame 1 and Frame 2), each consisting of two views showing the robot and the object.
        Your task is to compare the two frames and determine which one shows the robot arm closer to successfully completing the task.
        
        Please provide your answer in the following format:

        Frame 1 Description:
        Frame 2 Description:
        Frame of choice: Frame 1, Frame 2, or Indifferent
        Reasoning:
        """ 
        self.EXAMPLE_FRAME_1 = None
        self.EXAMPLE_FRAME_2 = None
        self.EXAMPLE_RESPONSE = None
        if example_frames_path is not None:
            self.EXAMPLE_FRAME_1 = imageio.imread(example_frames_path[0])
            self.EXAMPLE_FRAME_2 = imageio.imread(example_frames_path[1])
        if example_response is not None:
            self.EXAMPLE_RESPONSE = example_response
    
    @retry(wait=wait_exponential(min=2, max=10), stop=stop_after_attempt(5), retry=retry_if_exception_type(Exception))
    def get_gemini_response(self, frame1, frame2):
        message = [self.PROMPT]
        if self.EXAMPLE_FRAME_1 is not None and self.EXAMPLE_FRAME_2 is not None:
            message.extend([
                "Here is an example response:",
                "Frame 1 front view:", 
                Image.fromarray(self.EXAMPLE_FRAME_1[:, :128, :]), 
                "Frame 1 wrist view:",
                Image.fromarray(self.EXAMPLE_FRAME_1[:, 128:, :]),
                "Frame 2 front view:", 
                Image.fromarray(self.EXAMPLE_FRAME_2[:, :128, :]),
                "Frame 2 wrist view:",
                Image.fromarray(self.EXAMPLE_FRAME_2[:, 128:, :]),
                "Response:",
                self.EXAMPLE_RESPONSE,
            ])
        message.extend(["Frame 1 front view:", 
                        Image.fromarray(frame1[:, :128, :]), 
                        "Frame 1 wrist view:",
                        Image.fromarray(frame1[:, 128:, :]),
                        "Frame 2 front view:", 
                        Image.fromarray(frame2[:, :128, :]),
                        "Frame 2 wrist view:",
                        Image.fromarray(frame2[:, 128:, :])])
        response = self.model.generate_content(message)
        return response

    def parse_best_frame(self, response_text):
        response_text = response_text.lower()
        pattern = r"frame of choice:\s*(frame 1|frame 2|indifferent)"
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            return match.group(1)
        else:
            return "indifferent"

    def get_preference(self, frame1, frame2, state1, state2):
        try:
            response = self.get_gemini_response(frame1, frame2)
            #print(response.usage_metadata)
            result = self.parse_best_frame(response.text)
            return dict(frame1=state1, frame2=state2, result=result, response=response.text)
        except Exception as e:
            logger.warning(f"Failed to get preference due to: {e}")
            return dict(frame1=state1, frame2=state2, result="error", response=str(e))
        
    def sample_pairs(self, obs, state, num_samples):
        idx = np.random.choice(len(obs), size=2 * num_samples, replace=False)
        return obs[idx[:len(idx)//2]], obs[idx[len(idx)//2:]], state[idx[:len(idx)//2]], state[idx[len(idx)//2:]]

    def sample_preference(self, obs, state, num_samples):
        futures = []
        frame1, frame2, state1, state2 = self.sample_pairs(obs, state, num_samples)
        def sample_task(i):
            return self.get_preference(frame1[i], frame2[i], state1[i], state2[i])
        for i in range(num_samples):
            futures.append(self.executor.submit(sample_task, i))
        results = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                logger.error(f"Unrecoverable exception in sampling: {e}")
                results.append(dict(result="error", response=str(e)))
        return results
