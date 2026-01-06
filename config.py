# config.py
import os

# Path settings
PROJECT_DIR = os.path.dirname(__file__)
ATLAS_URDF_PATH = os.path.join(PROJECT_DIR, "atlas", "atlas.urdf")  # update if needed

# Environment settings
SIMULATION_STEP = 1.0 / 240.0
MAX_EPISODE_STEPS = 2000

# DQN / model
NUM_BINS = 5
TORQUE_BINS = [-1.0, -0.5, 0.0, 0.5, 1.0]  # scale will be multiplied by joint torque limit later
HIDDEN_SIZE = 512

# Replay buffer
REPLAY_CAPACITY = 150000
BATCH_SIZE = 128

# Training
NUM_EPISODES = 3000
GAMMA = 0.99
LR = 1e-4
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 200000  # in steps
TARGET_UPDATE_FREQ = 2000  # in steps
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# Reward weights (tweak these)
W_VEL = 1.0
W_LIVE = 0.5
W_ENERGY = 1e-3
FALL_PENALTY =  -100.0
MIN_TORSO_HEIGHT = 0.8  # threshold to consider as fallen

# Logging / saving
SAVE_DIR = os.path.join(PROJECT_DIR, "checkpoints")
os.makedirs(SAVE_DIR, exist_ok=True)
SAVE_EVERY = 100  # episodes

# Pose library (optional) - directory containing .npy pose files or jsons
POSE_LIBRARY_PATH = os.path.join(PROJECT_DIR, "pose_library")
