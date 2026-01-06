# utils.py
import numpy as np
from config import TORQUE_BINS

def action_indices_to_torques(action_indices, joint_torque_limits=None):
    """
    action_indices: array-like [num_joints] of ints in 0..num_bins-1
    joint_torque_limits: optional list of max torque for each joint to scale bins
    Returns torque list of same length.
    """
    bins = np.array(TORQUE_BINS, dtype=np.float32)
    action_indices = np.array(action_indices, dtype=np.int64)
    torques = bins[action_indices]  # base bins

    if joint_torque_limits is not None:
        # joint_torque_limits: array-like (abs max torque) -> scale bins elementwise
        limits = np.array(joint_torque_limits, dtype=np.float32)
        # broadcast multiply: torques scaled per joint
        torques = torques * limits

    return torques.tolist()

def load_pose_library(path):
    """
    Basic loader that expects numpy .npz/.npy or json files per pose.
    Returns list of dicts with 'joint_positions' arrays.
    """
    import os, json
    poses = []
    if not os.path.exists(path):
        return poses

    for fname in os.listdir(path):
        f = os.path.join(path, fname)
        if f.endswith(".npy"):
            arr = np.load(f, allow_pickle=True)
            # either array of positions or dict
            if isinstance(arr, np.ndarray) and arr.dtype == object:
                poses.append(arr.item())
            else:
                poses.append({'joint_positions': arr.tolist()})
        elif f.endswith(".npz"):
            data = np.load(f, allow_pickle=True)
            if 'joint_positions' in data:
                poses.append({'joint_positions': data['joint_positions'].tolist()})
        elif f.endswith(".json"):
            with open(f, 'r') as fh:
                poses.append(json.load(f))
    return poses
