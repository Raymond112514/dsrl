import torch
import numpy as np
import os
import pickle
from utils import process_observations, extract_frames

def print_green(text):
    print(f"\033[92m{text}\033[0m")

class PreferenceDataset(torch.utils.data.Dataset):

    PREFERENCE_MAP = {
      "frame 1": 0,
      "frame 2": 1,
      "indifferent": -1,
    }
  
    def __init__(self, 
                 demo_path=None,
                 trajectory_max_length=100,
                 sampling_rate=2):
        self.expert_preference = []
        self.online_preference = []
        self.expert_frames = []
        self.online_frames = []
        self.expert_pointer = 0
        self.online_pointer = 0
        self.preference_count = {"frame 1": 0, "frame 2": 0, "indifferent": 0}
        if demo_path:
            with open(demo_path, "rb") as f:
                demo_data = pickle.load(f)
                self.load_expert_data(demo_data, trajectory_max_length=trajectory_max_length, sampling_rate=sampling_rate)
                print_green(f"Loaded {len(demo_data)} transitions from expert demo, {len(self.expert_preference)} preference data points added")
                print_green(f"Preference distribution: {self.get_preference_distribution()}")
        
    def __len__(self):
        return len(self.expert_preference) + len(self.online_preference)
    
    def __getitem__(self, idx):
        if idx < len(self.expert_preference):
            item = self.expert_preference[idx]
        else:
            item = self.online_preference[idx - len(self.expert_preference)]
        segment0 = torch.tensor(item["frame1"] / 255.0, dtype=torch.float32).permute(2, 0, 1) 
        segment1 = torch.tensor(item["frame2"] / 255.0, dtype=torch.float32).permute(2, 0, 1)
        preference = self.get_preference(item["result"])
        return segment0, segment1, preference
      
    def add_preference(self, data):
        """
        Adds data to the online preference dataset.
        Data can be a dictionary or a list of dictionaries.
        Dictionary must contain "frame1", "frame2", "result", and "response" keys.
        """
        if type(data) == dict:
            self.online_preference.append(data)
            self.online_frames.append(data["frame1"])
            self.online_frames.append(data["frame2"])
            self.preference_count[data["result"].lower()] += 1 if data["result"].lower() in self.preference_count else 0
        else:
            self.online_preference.extend(data)
            for item in data:
                self.online_frames.append(item["frame1"])
                self.online_frames.append(item["frame2"])
                self.preference_count[item["result"].lower()] += 1 if item["result"].lower() in self.preference_count else 0
                
    def add_frames(self, frames):
        """
        Adds frames to the online frames dataset.
        """
        self.online_frames.extend(frames)
            
    def sample(self, batch_size, expert_ratio=0.5):
        """
        Samples a batch of preference data from the expert and online datasets, with a specified ratio of expert data
        Returns a tuple of (frame1s, frame2s, preferences)
        """
        expert_batch_size = int(batch_size * expert_ratio)
        online_batch_size = batch_size - expert_batch_size
        if len(self.online_preference) < online_batch_size:
            online_batch_size = 0
            expert_batch_size = batch_size
        expert_indices = [(self.expert_pointer + i) % len(self.expert_preference) for i in range(expert_batch_size)]
        self.expert_pointer = (self.expert_pointer + expert_batch_size) % len(self.expert_preference) if len(self.expert_preference) > 0 else 0
        online_indices = [(self.online_pointer + i) % len(self.online_preference) for i in range(online_batch_size)]
        self.online_pointer = (self.online_pointer + online_batch_size) % len(self.online_preference) if len(self.online_preference) > 0 else 0
        
        #print(f"Expert pointer: {self.expert_pointer}, Online pointer: {self.online_pointer}")
        data = [self.expert_preference[i] for i in expert_indices]
        data.extend([self.online_preference[i] for i in online_indices])
        return self.sample_helper(data)
    
    def sample_helper(self, data):
        """
        Takes in a list of prefernece data (dictionary with "frame1", "frame2", and "result" keys) and batches them into a single tensor
        Returns a tuple of (frame1s, frame2s, preferences)
        """
        frame1s, frame2s, preferences = [], [], []
        for item in data:
            frame1s.append(torch.tensor(item["frame1"] / 255.0, dtype=torch.float32).permute(2, 0, 1) )
            frame2s.append(torch.tensor(item["frame2"] / 255.0, dtype=torch.float32).permute(2, 0, 1))
            preferences.append(self.get_preference(item["result"]))
        frame1s = torch.stack(frame1s)
        frame2s = torch.stack(frame2s)
        preferences = torch.tensor(preferences, dtype=torch.long)
        return frame1s, frame2s, preferences
    
    def get_preference(self, result):
        """
        Returns the preference for a given result, should be one of "frame 1", "frame 2", or "indifferent"
        If the result is not one of the above, returns -1 (indifferent), which is masked during training
        """
        if result.lower() in self.PREFERENCE_MAP:
            return self.PREFERENCE_MAP[result.lower()]
        else:
            return -1
    
    def load_expert_data(self, expert_data, trajectory_max_length=100, sampling_rate=2):
        """
        1. Extracts trajectories from the demo data.
        2. Downsamples the trajectories based on the sampling_rate.
        3. Adds each pair of non-success transitions in the trajectory to the preference dataset
        """
        trajectories = self.extract_trajectories(expert_data)
        for trajectory in trajectories:
            if len(trajectory) <= trajectory_max_length:
                trajectory = trajectory[::sampling_rate]
                for i in range(len(trajectory)):
                    for j in range(i, len(trajectory)):
                        frame1 = process_observations(trajectory[i]['observations'])[-1]
                        frame2 = process_observations(trajectory[j]['observations'])[-1]
                        done1 = trajectory[i]['dones']
                        done2 = trajectory[j]['dones']
                        if not (done1 and done2):
                            if np.random.rand() < 0.5:
                                self.expert_preference.append(dict(frame1=frame1, frame2=frame2, result="frame 2", response="Expert demo"))
                                self.preference_count["frame 2"] += 1
                            else:
                                self.expert_preference.append(dict(frame1=frame2, frame2=frame1, result="frame 1", response="Expert demo"))
                                self.preference_count["frame 1"] += 1
                        else:
                            self.preference_count["indifferent"] += 1
                self.expert_frames.extend(extract_frames(trajectory))       
                    
    def extract_trajectories(self, demo_data):
        """
        Extracts trajectories from the demo data.
        A trajectory is a list of transitions that ends with a success transition
        """
        trajectories = []
        current_trajectory = []
        in_success = False
        for i, transition in enumerate(demo_data):
            current_trajectory.append(transition)
            if not in_success and transition["dones"]:
                in_success = True
            elif in_success and not transition["dones"]:
                trajectories.append(list(current_trajectory[:-1]))
                current_trajectory = [transition]
                in_success = False
        if in_success and current_trajectory:
            trajectories.append(list(current_trajectory))
        return trajectories
        
    def save_preference_data(self, path):
        """
        Saves all preference data to a pickle file.
        """
        preference_data = []
        preference_data.extend(self.expert_preference)
        preference_data.extend(self.online_preference)
        path = os.path.join(path, "preference_data.pkl")
        with open(path, "wb") as f:
            pickle.dump(preference_data, f)
            
    def get_preference_distribution(self, print=False):
        """
        Returns the preference distribution as a dictionary.
        """
        preference_distribution = {k: v / sum(self.preference_count.values()) for k, v in self.preference_count.items()}
        if print:
            print_green(f"Preference distribution: {preference_distribution}")
        return preference_distribution
    
class PreferenceStateDataset(torch.utils.data.Dataset):
    
    PREFERENCE_MAP = {
      "frame 1": 0,
      "frame 2": 1,
      "indifferent": -1,
    }
  
    def __init__(self, 
                 demo_path=None,
                 trajectory_max_length=100,
                 sampling_rate=5):
        self.expert_preference = []
        self.online_preference = []
        self.expert_observations = []
        self.online_observations = []
        ## {"frame1": {"state": [], "frame": []}, "frame2": {"state": [], "frame": []}, "result": "", "response": ""}
        self.expert_pointer = 0
        self.online_pointer = 0
        self.preference_count = {"frame 1": 0, "frame 2": 0, "indifferent": 0}
        if demo_path:
            with open(demo_path, "rb") as f:
                demo_data = pickle.load(f)[:1000]
                self.load_expert_data(demo_data, trajectory_max_length=trajectory_max_length, sampling_rate=sampling_rate)
                print_green(f"Loaded {len(demo_data)} transitions from expert demo, {len(self.expert_preference)} preference data points added")
        
    def __len__(self):
        return len(self.expert_preference) + len(self.online_preference)
    
    def __getitem__(self, idx):
        if idx < len(self.expert_preference):
            item = self.expert_preference[idx]
        else:
            item = self.online_preference[idx - len(self.expert_preference)]
        state0 = item["frame1"]["state"]
        state1 = item["frame2"]["state"]
        preference = self.get_preference(item["result"])
        return state0, state1, preference
      
    def add_preference(self, data):
        """
        Adds data to the online preference dataset.
        Data can be a dictionary or a list of dictionaries.
        Dictionary must contain "frame1", "frame2", "result", and "response" keys.
        """
        if type(data) == dict:
            self.online_preference.append(data)
            self.online_observations.append(data["frame1"])
            self.online_observations.append(data["frame2"])
            self.preference_count[data["result"].lower()] += 1 if data["result"].lower() in self.preference_count else 0
        else:
            self.online_preference.extend(data)
            for item in data:
                self.online_observations.append(item["frame1"])
                self.online_observations.append(item["frame2"])
                self.preference_count[item["result"].lower()] += 1 if item["result"].lower() in self.preference_count else 0
                
    def add_observations(self, observations):
        """
        Adds observations to the online observations dataset.
        """
        self.online_observations.extend(observations)
            
    def sample(self, batch_size, expert_ratio=0.5):
        """
        Samples a batch of preference data from the expert and online datasets, with a specified ratio of expert data
        Returns a tuple of (state0s, state1s, preferences)
        """
        expert_batch_size = int(batch_size * expert_ratio)
        online_batch_size = batch_size - expert_batch_size
        if len(self.online_preference) < online_batch_size:
            online_batch_size = 0
            expert_batch_size = batch_size
        expert_indices = [(self.expert_pointer + i) % len(self.expert_preference) for i in range(expert_batch_size)]
        self.expert_pointer = (self.expert_pointer + expert_batch_size) % len(self.expert_preference) if len(self.expert_preference) > 0 else 0
        online_indices = [(self.online_pointer + i) % len(self.online_preference) for i in range(online_batch_size)]
        self.online_pointer = (self.online_pointer + online_batch_size) % len(self.online_preference) if len(self.online_preference) > 0 else 0
        data = [self.expert_preference[i] for i in expert_indices]
        data.extend([self.online_preference[i] for i in online_indices])
        return self.sample_helper(data)
    
    def sample_helper(self, data):
        """
        Takes in a list of prefernece data (dictionary with "frame1", "frame2", and "result" keys) and batches them into a single tensor
        Returns a tuple of (frame1s, frame2s, preferences)
        """
        state0s, state1s, preferences = [], [], []
        for item in data:
            state0s.append(torch.tensor(item["frame1"]["state"], dtype=torch.float32))
            state1s.append(torch.tensor(item["frame2"]["state"], dtype=torch.float32))
            preferences.append(self.get_preference(item["result"]))
        state0s = torch.stack(state0s)
        state1s = torch.stack(state1s)
        preferences = torch.tensor(preferences, dtype=torch.long)
        return state0s, state1s, preferences
    
    def get_preference(self, result):
        """
        Returns the preference for a given result, should be one of "frame 1", "frame 2", or "indifferent"
        If the result is not one of the above, returns -1 (indifferent), which is masked during training
        """
        if result.lower() in self.PREFERENCE_MAP:
            return self.PREFERENCE_MAP[result.lower()]
        else:
            return -1
    
    def load_expert_data(self, expert_data, trajectory_max_length=100, sampling_rate=2):
        """
        1. Extracts trajectories from the demo data.
        2. Downsamples the trajectories based on the sampling_rate.
        3. Adds each pair of non-success transitions in the trajectory to the preference dataset
        """
        trajectories = self.extract_trajectories(expert_data)
        for trajectory in trajectories:
            if len(trajectory) <= trajectory_max_length:
                trajectory = trajectory[::sampling_rate]
                for i in range(len(trajectory)):
                    for j in range(i, len(trajectory)):
                        frame1 = process_observations(trajectory[i]['observations'])[-1]
                        frame2 = process_observations(trajectory[j]['observations'])[-1]
                        state1 = trajectory[i]['observations']['state']
                        state2 = trajectory[j]['observations']['state']
                        observation1 = dict(state=state1, frame=frame1)
                        observation2 = dict(state=state2, frame=frame2)
                        self.expert_observations.append(observation1)
                        self.expert_observations.append(observation2)
                        done1 = trajectory[i]['dones']
                        done2 = trajectory[j]['dones']
                        if not (done1 and done2):
                            if np.random.rand() < 0.5:
                                self.expert_preference.append(dict(frame1=observation1, frame2=observation2, result="frame 2", response="Expert demo"))
                                self.preference_count["frame 2"] += 1
                            else:
                                self.expert_preference.append(dict(frame1=observation2, frame2=observation1, result="frame 1", response="Expert demo"))
                                self.preference_count["frame 1"] += 1
                        else:
                            self.preference_count["indifferent"] += 1    
    
    def extract_trajectories(self, demo_data):
        """
        Extracts trajectories from the demo data.
        A trajectory is a list of transitions that ends with a success transition
        """
        trajectories = []
        current_trajectory = []
        in_success = False
        for i, transition in enumerate(demo_data):
            current_trajectory.append(transition)
            if not in_success and transition["dones"]:
                in_success = True
            elif in_success and not transition["dones"]:
                trajectories.append(list(current_trajectory[:-1]))
                current_trajectory = [transition]
                in_success = False
        if in_success and current_trajectory:
            trajectories.append(list(current_trajectory))
        return trajectories
    
    def save_preference_data(self, path):
        """
        Saves all preference data to a pickle file.
        """
        preference_data = []
        preference_data.extend(self.expert_preference)
        preference_data.extend(self.online_preference)
        path = os.path.join(path, "preference_data.pkl")
        with open(path, "wb") as f:
            pickle.dump(preference_data, f)