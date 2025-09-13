import json
import hashlib
import os
import wandb
import yaml
import hydra
from omegaconf import OmegaConf
import numpy as np
import random
import torch


def create_unique_job_id(cfg):
	"""Create a unique job ID from configuration using hash"""
	# Convert cfg to dict and ensure it's serializable
	cfg_dict = OmegaConf.to_container(cfg, resolve=True)
	
	# Sort keys to ensure consistent hashing
	cfg_json = json.dumps(cfg_dict, sort_keys=True, default=str)
	
	# Create hash
	hash_obj = hashlib.md5(cfg_json.encode())
	unique_id = hash_obj.hexdigest()[:12]  # Use first 12 characters
	
	return unique_id

def save_wandb_metadata(cfg, path):
	"""Save Wandb run metadata for resumption"""
	if cfg.use_wandb and wandb.run is not None:
		wandb_metadata = {
			'run_id': wandb.run.id,
			'run_name': wandb.run.name,
			'project': wandb.run.project,
			'unique_job_id': create_unique_job_id(cfg)
		}
		metadata_path = os.path.join(path, 'wandb_metadata.json')
		with open(metadata_path, 'w') as f:
			json.dump(wandb_metadata, f, indent=2)
		print(f"Saved Wandb metadata: {wandb_metadata}")

def load_wandb_metadata(path):
	"""Load Wandb run metadata for resumption"""
	metadata_path = os.path.join(path, 'wandb_metadata.json')
	if os.path.exists(metadata_path):
		with open(metadata_path, 'r') as f:
			return json.load(f)
	return None

