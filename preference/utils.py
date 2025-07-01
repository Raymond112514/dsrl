import numpy as np
import cv2
from PIL import Image
import imageio
import os

### Preference learning utilities

def process_observations(obs, camera_keys=["front", "wrist"]):
    camera_1, camera_2 = camera_keys
    if camera_1 in obs.keys():
        camera_1_frame = obs[camera_1]
        camera_2_frame = obs[camera_2]
        if len(camera_1_frame.shape) == 4:
            camera_1_frame = camera_1_frame[0]
        if len(camera_2_frame.shape) == 4:
            camera_2_frame = camera_2_frame[0]
    else:
        camera_1_frame = obs["images"][camera_1]
        camera_2_frame = obs["images"][camera_2]
    assert len(camera_1_frame.shape) == 3 and len(camera_2_frame.shape) == 3
    combined_frame = np.concatenate([camera_1_frame, camera_2_frame], axis=1)
    return camera_1_frame, camera_2_frame, combined_frame

def process_batch_observations(obs, camera_keys=["front", "wrist"]):
    camera_1, camera_2 = camera_keys
    camera_1_frames = obs[camera_1][:, 0, :, :, :]
    camera_2_frames = obs[camera_2][:, 0, :, :, :]
    combined_frames = np.concatenate([camera_1_frames, camera_2_frames], axis=2)
    return camera_1_frames, camera_2_frames, combined_frames
    
def extract_frames(trajectory_buffer, camera_keys=["front", "wrist"], camera_view="both"):
    frames = []
    camera_1, camera_2 = camera_keys
    for transition in trajectory_buffer:
        camera_1_frame, camera_2_frame, combined_frame = process_observations(transition["observations"], camera_keys=camera_keys)
        if camera_view == camera_1:
            frames.append(camera_1_frame)
        elif camera_view == camera_2:
            frames.append(camera_2_frame)
        else:
            frames.append(combined_frame)
    return np.array(frames)

def extract_observations(trajectory_buffer):
    observations = []
    for transition in trajectory_buffer:
        state = transition["observations"]["state"]
        front = transition["observations"]["front"]
        wrist = transition["observations"]["wrist"]
        frame = np.concatenate([front, wrist], axis=1)
        observation = dict(state=state, frame=frame)
        observations.append(observation)
    return observations

### Annotation utilities

def save_frames_with_rewards(frames, rewards, path="reward_video.mp4"):
    os.makedirs("reward_videos", exist_ok=True)
    path = os.path.join("reward_videos", path)
    frames_with_text = []
    for frame, reward in zip(frames, rewards):
        frame_copy = frame.copy()
        frame_height, frame_width = frame_copy.shape[:2]
        text = f"Reward: {reward:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_x = (frame_width - text_width) // 2
        frame_copy = cv2.putText(frame_copy, text, (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        frames_with_text.append(frame_copy)
    imageio.mimsave(path, frames_with_text, fps=30)
    print(f"Saved video to {path}")
    
def add_border(frame, color=[0, 255, 0], border_thickness=5):
    h, w, c = frame.shape
    frame_with_border = frame.copy()
    frame_with_border[:border_thickness, :, :] = color  
    frame_with_border[-border_thickness:, :, :] = color 
    frame_with_border[:, :border_thickness, :] = color  
    frame_with_border[:, -border_thickness:, :] = color  
    return frame_with_border
    
def save_comparison_images(frame1, frame2, better_frame, id=0):
    os.makedirs("comparison_images", exist_ok=True)
    if better_frame == "frame 1":
        frame1 = add_border(frame1)
    elif better_frame == "frame 2":
        frame2 = add_border(frame2)
    else:
        print("Indifferent!")
    image = np.concatenate([frame1, frame2], axis=1)
    imageio.imwrite(f"comparison_images/comparison_{id}.png", image)