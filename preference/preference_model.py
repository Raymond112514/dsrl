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
                 prompt,
                 task_description,
                 max_workers=4):
        genai.configure(api_key="AIzaSyAC6CXTgbfE96TLDp_sSXkt3YLnP9YpoXI")
        self.model = genai.GenerativeModel("models/gemini-2.0-flash")
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        
        self.prompt = prompt.format(task_description=task_description)
    
    @retry(wait=wait_exponential(min=2, max=10), stop=stop_after_attempt(5), retry=retry_if_exception_type(Exception))
    def get_gemini_response(self, traj1, traj2):
        n = len(traj1)
        content = [
            self.prompt,
            "Sequence 1:",
            ] + [Image.fromarray(traj1[i][:, :128, :]) for i in range(n)] + ["Sequence 2:"] + [Image.fromarray(traj2[i][:, :128, :]) for i in range(n)] 
        response = self.model.generate_content(content)
        print(response.usage_metadata)
        choice_pattern = r"Frame of choice:\s*(Sequence 1|Sequence 2|Indifferent)".lower()
        match = re.search(choice_pattern, response.text.lower(), re.IGNORECASE)
        if match:
            choice = match.group(1)
            return response.text, choice
        else:
            return response.text, None

    def get_preference(self, traj1, traj2, obs1, obs2):
        try:
            response, result = self.get_gemini_response(traj1, traj2)
            return dict(obs1=obs1, obs2=obs2, traj1=traj1, traj2=traj2, result=result, response=response)
        except Exception as e:
            logger.warning(f"Failed to get preference due to: {e}")
            return dict(obs1=obs1, obs2=obs2, traj1=traj1, traj2=traj2, result="error", response=str(e))
        
    def sample_pairs(self, traj1_buffer, traj2_buffer, num_samples):
        obss1, obss2, images1, images2 = [], [], [], []
        for i in range(num_samples):
            obs1, image1 = traj1_buffer.sample()
            obs2, image2 = traj2_buffer.sample()
            obss1.append(obs1)
            obss2.append(obs2)
            images1.append(image1)
            images2.append(image2)
        return obss1, obss2, images1, images2

    def sample_preference(self, traj1_buffer, traj2_buffer, num_samples):
        futures = []
        obs1, obs2, images1, images2 = self.sample_pairs(traj1_buffer, traj2_buffer, num_samples)
        def sample_task(i):
            if np.random.rand() < 0.5:
                return self.get_preference(images1[i], images2[i], obs1[i], obs2[i])
            return self.get_preference(images2[i], images1[i], obs2[i], obs1[i])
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
