import os
import numpy as np
import cv2
from matplotlib import cm

def project_world_points_to_pixels(points_world, env, camera_name='agentview', image_size=(128, 128), K=None, T_world_cam=None):
	points_world = np.asarray(points_world, dtype=np.float32)
	sim = env.sim
	H, W = int(image_size[0]), int(image_size[1])

	# Resolve camera id
	def _camera_id(sim_obj, name):
		try:
			return sim_obj.model.camera_name2id(name)
		except Exception:
			try:
				import mujoco
				return mujoco.mj_name2id(sim_obj.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
			except Exception as e:
				raise RuntimeError(f"Failed to resolve camera id for '{name}': {e}")

	cid = _camera_id(sim, camera_name)

	# Build intrinsics if not provided (MuJoCo camera looks along -Z; fx/fy from fovy)
	if K is None:
		fovy_rad = float(sim.model.cam_fovy[cid]) * np.pi / 180.0
		fy = 0.5 * H / np.tan(0.5 * fovy_rad)
		fx = fy  # square pixels and symmetric fov assumption
		cx = 0.5 * W
		cy = 0.5 * H
		K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

	# Build world-to-camera extrinsics if not provided
	if T_world_cam is None:
		cam_pos_world = np.array(sim.data.cam_xpos[cid], dtype=np.float32)
		cam_xmat = np.array(sim.data.cam_xmat[cid], dtype=np.float32).reshape(3, 3)
		R_c2w = cam_xmat
		R_w2c = R_c2w.T
		t_w2c = -R_w2c @ cam_pos_world
		T_world_cam = np.eye(4, dtype=np.float32)
		T_world_cam[:3, :3] = R_w2c
		T_world_cam[:3, 3] = t_w2c

	# Homogeneous transform to camera frame
	N = points_world.shape[0]
	points_h = np.concatenate([points_world, np.ones((N, 1), dtype=np.float32)], axis=1)
	points_cam = (T_world_cam @ points_h.T).T[:, :3]

	# MuJoCo uses -Z as the viewing direction; use -Z for perspective divide
	z = points_cam[:, 2]
	denom = -z
	valid = np.abs(denom) > 1e-8
	x_norm = np.empty_like(denom)
	y_norm = np.empty_like(denom)
	x_norm[:] = np.nan
	y_norm[:] = np.nan
	x_norm[valid] = points_cam[valid, 0] / denom[valid]
	y_norm[valid] = points_cam[valid, 1] / denom[valid]

	u = K[0, 0] * x_norm + K[0, 2]
	# Flip sign on y to account for image coordinates increasing downward
	v = -K[1, 1] * y_norm + K[1, 2]
	pixels = np.stack([u, v], axis=1).astype(np.float32)
	return pixels

def plot_frame_with_ee_pose(frame, ee_pose_pixel_coords, save_path=None, cmap_name="magma"):
    frame_rgb = np.flipud(frame.copy())
    frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    H, W, _ = frame_rgb.shape
    out_img = frame_rgb.copy()
    n_env = len(ee_pose_pixel_coords)

    colormap = cm.get_cmap(cmap_name)

    for env_idx in range(n_env):
        traj = np.array(ee_pose_pixel_coords[env_idx], dtype=np.int32)
        if len(traj) < 2:
            continue
        T = len(traj) - 1
        for t in range(1, len(traj)-1):
            pt1 = tuple(traj[t - 1])
            pt2 = tuple(traj[t])
            # Normalize progress from 0.0 (early) to 1.0 (late)
            progress = (t - 1) / max(T, 1)
            rgba = colormap(progress)
            # Convert RGBA (0-1) to BGR (0-255) for OpenCV
            bgr = (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))
            cv2.line(out_img, pt1, pt2, bgr, thickness=2)
            cv2.circle(out_img, pt2, 2, bgr, thickness=-1)
    out_img = cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)
    if save_path is not None:
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        cv2.imwrite(save_path, cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))

    return out_img

def plot_frame_with_ee_pose_reward(
    frame,
    ee_pose_pixel_coords,   # list[list[(x, y)]]
    rewards,                # list[list[float]] with len == len(traj) for each traj
    cmap_name="magma",
    thickness=2,
    dot_radius=2,
    save_prefix=None,       # e.g., "out/scene"; writes "..._per_traj.png" and "..._global.png"
    global_min=-20.0,
    global_max=20.0,
):
    # Base image prep (match your original: flip then draw in BGR for OpenCV)
    frame_rgb = np.flipud(frame.copy())
    base_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    per_bgr   = base_bgr.copy()
    global_bgr = base_bgr.copy()

    cmap = cm.get_cmap(cmap_name)

    def seg_rewards_from_points(r):
        r = np.asarray(r, dtype=np.float32)
        return 0.5 * (r[:-1] + r[1:])  # segment i = avg of endpoints i and i+1

    # Draw helper
    def draw_colored_segments(img_bgr, traj, norm_vals):
        for i in range(len(traj) - 1):
            pt1 = tuple(traj[i])
            pt2 = tuple(traj[i + 1])
            rgba = cmap(float(norm_vals[i]))
            bgr = (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))
            cv2.line(img_bgr, pt1, pt2, bgr, thickness=thickness)
            cv2.circle(img_bgr, pt2, dot_radius, bgr, thickness=-1)

    # Process each trajectory
    for traj, rew in zip(ee_pose_pixel_coords, rewards):
        traj = traj[:-1]
        traj = np.asarray(traj, dtype=np.int32)
        if len(traj) < 2:
            continue

        seg_vals = seg_rewards_from_points(rew)

        # --- Per-trajectory normalization ---
        finite = np.isfinite(seg_vals)
        if finite.any():
            rmin, rmax = float(seg_vals[finite].min()), float(seg_vals[finite].max())
        else:
            rmin, rmax = 0.0, 1.0

        if rmax == rmin:
            norm_per = np.zeros_like(seg_vals, dtype=np.float32)
        else:
            cleaned = np.where(np.isfinite(seg_vals), seg_vals, rmin)
            norm_per = np.clip((cleaned - rmin) / max(rmax - rmin, 1e-12), 0.0, 1.0)

        # --- Global fixed normalization to [-20, 20] (or provided range) ---
        if global_max == global_min:
            norm_global = np.zeros_like(seg_vals, dtype=np.float32)
        else:
            cleaned_g = np.where(np.isfinite(seg_vals), seg_vals, global_min)
            norm_global = np.clip((cleaned_g - global_min) / (global_max - global_min), 0.0, 1.0)

        # Draw
        draw_colored_segments(per_bgr, traj,   norm_per)
        draw_colored_segments(global_bgr, traj, norm_global)

    # Convert back to RGB
    per_rgb    = cv2.cvtColor(per_bgr, cv2.COLOR_BGR2RGB)
    global_rgb = cv2.cvtColor(global_bgr, cv2.COLOR_BGR2RGB)

    # Optional save
    if save_prefix is not None:
        os.makedirs(os.path.dirname(save_prefix) or ".", exist_ok=True)
        cv2.imwrite(f"{save_prefix}_per_traj.png", cv2.cvtColor(per_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{save_prefix}_global.png",   cv2.cvtColor(global_rgb, cv2.COLOR_RGB2BGR))

    return per_rgb, global_rgb


def plot_heatmap_helper(image, ee_pose_pixel_coords, save_path=None, cmap_name="magma"):
    image = np.flipud(image.copy())
    if image is None:
        raise ValueError("image must not be None")
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return img
    if pts.ndim == 3 and pts.shape[-1] == 2:
        pts = pts.reshape(-1, 2)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2) or list of such, got {pts.shape}")
    H, W = img.shape[:2]
    heat = np.zeros((H, W), dtype=np.float32)
    sigma = 6.0
    radius = int(3 * sigma)
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma * sigma)).astype(np.float32)
    for x, y in pts:
        cx = int(round(x))
        cy = int(round(y))
        if cx < -radius or cy < -radius or cx >= W + radius or cy >= H + radius:
            continue
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(W, cx + radius + 1)
        y2 = min(H, cy + radius + 1)
        kx1 = x1 - (cx - radius)
        ky1 = y1 - (cy - radius)
        kx2 = kx1 + (x2 - x1)
        ky2 = ky1 + (y2 - y1)
        heat[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]
    if heat.max() > 0:
        heat = np.log1p(heat)
        heat = heat / heat.max()
    cmap = cm.get_cmap("magma")
    heat_rgb = (cmap(heat)[..., :3] * 255).astype(np.uint8)
    alpha = 0.5
    overlay = cv2.addWeighted(img, 1.0 - alpha, heat_rgb, alpha, 0)
    return overlay
