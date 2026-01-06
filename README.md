
Intelligent Systems Lab 
Student: Mounika (CS23B027)

This project implements a vision-integrated humanoid locomotion system using Deep Reinforcement Learning (DQN). The agent learns to walk in a physics-based simulation environment, generalizing across various initial poses extracted from images.

## Project Structure
```
HumanoidDQN/
├─ __pycache__/
├─ .venv_new/
├─ checkpoints/   # Folder to save trained models during training.
├─ tests/     # Test scripts for individual modules or environment debugging
├─ config.py    # Configuration parameters for training and environment setup.
├─ dqn_agent.py   # DQN agent implementation with network architecture, replay buffer, and action selection.
├─ env.py      # Base environment utilities.
├─ humanoid_env.py  #  Custom PyBullet environment class (HumanoidWalkEnv) that handles physics, initial pose reset, and  step/reward computation.
├─ humanoid_test.py
├─ humanoid_walk.py    # Script to test walking policies in the simulation.
├─ minimal_test.py   # Test scripts for verifying environment and agent setup.
├─ train.py       # Main training script implementing DQN learning with experience replay and randomized initial poses.

├─ trained_model.pth  #  Example pretrained model.
├─ utils.py  # Helper functions for pose processing, data loading, and math utilities.
├─ module1_3_pose_to_r...
├─ module1_pose_extrac...  # Pose estimation and initial pose extraction modules using OpenPose or custom pose extraction.


```


## ** . Dependencies & Environment Setup **
```
1.Python 3.10+

2.PyTorch

3.PyBullet

4.Gymnasium

5.NumPy, OpenCV, or Pillow

6.OpenPose Python API (for pose estimation)
```
## Setup virtual environment
python3.12 -m venv myenv

# Activate it
# Windows:
myenv\Scripts\activate

# Mac/Linux:
source myenv/bin/activate

# Install required packages
pip install -r requirements.txt


## Usage
```
1.Pose Extraction
python module1_pose_extraction.py --image path/to/image.jpg
2.Train the DQN Agent
python train.py
3.Test Pretrained Model
python humanoid_test.py --model trained_model.pth
4.Visualize Walking
python humanoid_walk.py --model trained_model.pth
 
 ```
## Modules Overview
## Module 1: Pose Estimation & Initial Pose Extraction
- Image Acquisition and Preprocessing
- Load input images using OpenCV or PIL.
- Convert images to a format suitable for pose estimation (NumPy arrays).
- Multi-Person 25-Keypoint Extraction
- Detect multiple people and extract 25 keypoints per person using OpenPose or similar tools.
- Target Selection and Kinematic Conversion
- Select the main person using heuristics (e.g., largest bounding box).
- Convert Cartesian coordinates of joints to initial joint angles (θ_init) for the humanoid simulation.

## Module 2: Simulation (Physics Environment)

- Humanoid Asset Definition (Rigging)
- Define links, joints, masses, collision shapes in URDF or MJCF.
- Environment Instantiation and API (HumanoidWalkEnv)
- __init__(): Initialize PyBullet, load humanoid URDF, define observation and action spaces.
- reset(initial_pose=None): Reset simulation; apply initial joint angles if provided.
- step(action): Apply actions, compute rewards, check termination, return observations.

## Module 3: Control (DQN Agent)

- Network Architecture
- MLP with 2–3 hidden layers (256–512 neurons), ReLU activation.
- Input: State vector (joint angles, velocities, torso orientation).
- Output: Discrete action probabilities for all joints.
- Action Space Discretization
- Continuous torque values discretized into bins per joint.
- Rewards drive the agent to walk forward while staying stable.
They also ensure fluid motions and energy efficiency.
- Output : layer reshaped to [#joints, #bins]; argmax selects joint actions.

## Reward Function
 
- r_vel: Forward torso velocity reward.

- r_live: Small reward for not falling.

- r_energy: Penalty for excessive torque.

- Large negative reward for falling.
