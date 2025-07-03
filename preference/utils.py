import numpy as np
import cv2
import imageio
import os

### Reward learning utilities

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
    
def get_frames(trajectory_buffer, camera_keys=["front", "wrist"], camera_view="both"):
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

def load_expert_data(expert_data, num_traj=1000, trajectory_max_length=100, sampling_rate=2):
    trajectories = extract_trajectories(expert_data)[:num_traj]
    expert_preference = []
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
                            expert_preference.append(dict(frame1=frame1, frame2=frame2, result="frame 2", response="Expert demo"))
                        else:
                            expert_preference.append(dict(frame1=frame2, frame2=frame1, result="frame 1", response="Expert demo"))
    return expert_preference

def extract_trajectories(demo_data):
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

### Annotation utilities

def add_text(frame, text, color=(255, 0, 0)):
    frame_copy = frame.copy()
    frame_height, frame_width = frame_copy.shape[:2]
    text_width, text_height = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    text_x = (frame_width - text_width) // 2
    frame_copy = cv2.putText(frame_copy, text, (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame_copy

def save_frames_with_rewards(frames, rewards, reward_std=None, path="reward_video.mp4"):
    frames_with_text = []
    for frame, reward, reward_std in zip(frames, rewards, reward_std):
        frame_copy = frame.copy()
        frame_height, frame_width = frame_copy.shape[:2]
        text = f"Reward: {reward:.3f}/{reward_std:.3f}"
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_x = (frame_width - text_width) // 2
        frame_copy = cv2.putText(frame_copy, text, (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)  # Blue color
        frames_with_text.append(frame_copy)
    imageio.mimsave(path, frames_with_text, fps=30)
    print(f"Saved video to {path}")
    
def save_comparison_with_rewards(frames1, frames2, rewards1, rewards2, reward_std1, reward_std2, path="comparison_video.mp4"):
    frames_with_text = []
    for frame1, frame2, reward1, reward2, reward_std1, reward_std2 in zip(frames1, frames2, rewards1, rewards2, reward_std1, reward_std2):
        frame1_copy = add_text(frame1, f"Reward: {reward1:.3f}/{reward_std1:.3f}")
        frame2_copy = add_text(frame2, f"Reward: {reward2:.3f}/{reward_std2:.3f}")
        frames_with_text.append(np.concatenate([frame1_copy, frame2_copy], axis=1))
    imageio.mimsave(path, frames_with_text, fps=30)
    print(f"Saved video to {path}")
    
def add_border(frame, color=[0, 255, 0], border_thickness=5):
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
