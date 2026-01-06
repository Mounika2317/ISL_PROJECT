# walking_humanoid_visual.py
# Simple visual "walking" animation in PyBullet
# Usage: python walking_humanoid_visual.py
#
# Note:
#  - This script creates separate rigid bodies for head/torso/limbs (no joint physics).
#  - It animates them by resetting each part's pose per-frame using simple sinusoidal gait.
#  - Good for previewing a walking pose/animation without full joint/physics complexity.

import pybullet as p
import pybullet_data
import time
import math

# ---------- CONFIG ----------
STEP_TIME = 1.0/240.0   # simulation step time (visual)
WALK_SPEED = 0.6        # forward speed (units/sec)
GAIT_FREQ = 2.0         # gait frequency (Hz)
HIP_SWING = 0.6         # hip swing amplitude (radians)
KNEE_BEND = 0.9         # knee bend amplitude (radians)
ARM_SWING = 0.8         # arm swing amplitude (radians)
SCALE = 0.6             # overall scale of robot size
# ----------------------------

p.connect(p.GUI)
p.setGravity(0,0,-9.8)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
p.resetDebugVisualizerCamera(cameraDistance=3.5, cameraYaw=20, cameraPitch=-30, cameraTargetPosition=[0.5,0,0.8])

# plane
plane = p.loadURDF("plane.urdf")

# helper to create coloured capsules / spheres
def make_capsule(radius, length, color, position):
    col = p.createCollisionShape(p.GEOM_CAPSULE, radius=radius, height=length)
    vis = p.createVisualShape(p.GEOM_CAPSULE, radius=radius, length=length, rgbaColor=color)
    body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis, basePosition=position)
    return body

def make_sphere(radius, color, position):
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color)
    body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis, basePosition=position)
    return body

# scale sizes
head_r = 0.18 * SCALE
torso_r = 0.20 * SCALE
limb_r = 0.07 * SCALE
limb_len = 0.36 * SCALE
thigh_len = 0.35 * SCALE
shin_len = 0.35 * SCALE
foot_len = 0.16 * SCALE

# initial robot root (pelvis) world position
root_pos = [0, 0, 0.9 * SCALE]

# create parts (each part is separate body we will manually position each frame)
head = make_sphere(head_r, [1,0.85,0,1], [0,0,0])
torso = make_sphere(torso_r, [0,0.7,0,1], [0,0,0])

# arms (upper + lower as single capsules here)
left_upper_arm = make_capsule(limb_r, limb_len, [1,0,0,1], [0,0,0])
right_upper_arm = make_capsule(limb_r, limb_len, [1,1,0,1], [0,0,0])
left_lower_arm = make_capsule(limb_r, limb_len, [1,0,0,1], [0,0,0])
right_lower_arm = make_capsule(limb_r, limb_len, [1,1,0,1], [0,0,0])

# legs: thighs and shins and feet
left_thigh = make_capsule(limb_r, thigh_len, [0,0,1,1], [0,0,0])
right_thigh = make_capsule(limb_r, thigh_len, [0,0,1,1], [0,0,0])
left_shin = make_capsule(limb_r, shin_len, [0,0,0.7,1], [0,0,0])
right_shin = make_capsule(limb_r, shin_len, [0,0,0.7,1], [0,0,0])
left_foot = make_capsule(limb_r*0.9, foot_len, [0.1,0.1,0.6,1], [0,0,0])
right_foot = make_capsule(limb_r*0.9, foot_len, [0.1,0.1,0.6,1], [0,0,0])

parts = {
    'head': head,
    'torso': torso,
    'l_up_arm': left_upper_arm,
    'r_up_arm': right_upper_arm,
    'l_low_arm': left_lower_arm,
    'r_low_arm': right_lower_arm,
    'l_thigh': left_thigh,
    'r_thigh': right_thigh,
    'l_shin': left_shin,
    'r_shin': right_shin,
    'l_foot': left_foot,
    'r_foot': right_foot
}

# offsets in robot local frame (pelvis is origin)
offsets = {
    'head': [0, 0, 0.55 * SCALE],
    'torso': [0, 0, 0.3 * SCALE],
    'l_up_arm': [0.25 * SCALE, 0.0, 0.32 * SCALE],
    'r_up_arm': [-0.25 * SCALE, 0.0, 0.32 * SCALE],
    'l_low_arm': [0.25 * SCALE, 0.0, 0.05 * SCALE],
    'r_low_arm': [-0.25 * SCALE, 0.0, 0.05 * SCALE],
    'l_thigh': [0.12 * SCALE, 0.0, -0.05 * SCALE],
    'r_thigh': [-0.12 * SCALE, 0.0, -0.05 * SCALE],
    'l_shin': [0.12 * SCALE, 0.0, -0.45 * SCALE],
    'r_shin': [-0.12 * SCALE, 0.0, -0.45 * SCALE],
    'l_foot': [0.12 * SCALE, 0.08 * SCALE, -0.7 * SCALE],
    'r_foot': [-0.12 * SCALE, 0.08 * SCALE, -0.7 * SCALE]
}

# rotate helper (create quaternion from yaw,pitch,roll)
def q_from_rpy(roll, pitch, yaw):
    return p.getQuaternionFromEuler([roll, pitch, yaw])

# animate loop
t = 0.0
start_time = time.time()

while True:
    # compute gait phase
    dt = STEP_TIME
    t += dt
    # root forward motion
    forward = WALK_SPEED * t
    root_x = forward
    root_y = 0.0
    root_z = root_pos[2]

    # half phase: left leg forward when phase in [0,pi)
    phase = 2.0 * math.pi * GAIT_FREQ * t

    # hip swings (left/right opposite)
    left_hip = math.sin(phase) * HIP_SWING
    right_hip = math.sin(phase + math.pi) * HIP_SWING

    # knees: bend more when leg is in stance or swing (use rectified sine)
    left_knee = max(0.0, math.sin(phase + math.pi/2)) * KNEE_BEND
    right_knee = max(0.0, math.sin(phase + 3*math.pi/2)) * KNEE_BEND

    # arm swings opposite to hips
    left_shoulder = math.sin(phase + math.pi) * ARM_SWING
    right_shoulder = math.sin(phase) * ARM_SWING

    # compute transforms for each part (simple planar rotation around Y for legs/arms)
    # Torso & head
    torso_world = [root_x + offsets['torso'][0], root_y + offsets['torso'][1], root_z + offsets['torso'][2]]
    p.resetBasePositionAndOrientation(parts['torso'], torso_world, q_from_rpy(0, 0, 0))
    head_world = [root_x + offsets['head'][0], root_y + offsets['head'][1], root_z + offsets['head'][2]]
    p.resetBasePositionAndOrientation(parts['head'], head_world, q_from_rpy(0, 0, 0))

    # Arms: rotate about shoulder: apply small pitch rotation (around X) and swing yaw (around Z)
    # We'll simulate by rotating capsule so it points roughly in the intended direction.
    # Left upper arm
    l_arm_pos = [root_x + offsets['l_up_arm'][0], root_y + offsets['l_up_arm'][1], root_z + offsets['l_up_arm'][2]]
    l_arm_ori = q_from_rpy(0.0, left_shoulder * 0.4, left_shoulder * 0.2)  # roll,pitch,yaw
    p.resetBasePositionAndOrientation(parts['l_up_arm'], l_arm_pos, l_arm_ori)

    r_arm_pos = [root_x + offsets['r_up_arm'][0], root_y + offsets['r_up_arm'][1], root_z + offsets['r_up_arm'][2]]
    r_arm_ori = q_from_rpy(0.0, right_shoulder * 0.4, right_shoulder * 0.2)
    p.resetBasePositionAndOrientation(parts['r_up_arm'], r_arm_pos, r_arm_ori)

    # lower arms follow a bit behind (simple offset downwards)
    l_low_pos = [root_x + offsets['l_low_arm'][0], root_y + offsets['l_low_arm'][1], root_z + offsets['l_low_arm'][2] - 0.08 * SCALE]
    r_low_pos = [root_x + offsets['r_low_arm'][0], root_y + offsets['r_low_arm'][1], root_z + offsets['r_low_arm'][2] - 0.08 * SCALE]
    p.resetBasePositionAndOrientation(parts['l_low_arm'], l_low_pos, l_arm_ori)
    p.resetBasePositionAndOrientation(parts['r_low_arm'], r_low_pos, r_arm_ori)

    # Thighs: rotate around Y axis (pitch forward/back)
    # Build orientation quaternion from (roll,pitch,yaw)
    l_thigh_pos = [root_x + offsets['l_thigh'][0], root_y + offsets['l_thigh'][1], root_z + offsets['l_thigh'][2]]
    r_thigh_pos = [root_x + offsets['r_thigh'][0], root_y + offsets['r_thigh'][1], root_z + offsets['r_thigh'][2]]
    l_thigh_ori = q_from_rpy(0.0, left_hip, 0.0)
    r_thigh_ori = q_from_rpy(0.0, right_hip, 0.0)
    p.resetBasePositionAndOrientation(parts['l_thigh'], l_thigh_pos, l_thigh_ori)
    p.resetBasePositionAndOrientation(parts['r_thigh'], r_thigh_pos, r_thigh_ori)

    # Shins: place below thigh with knee bend applied (we'll approximate orientation)
    # vertical offset for shin relative to thigh (approx)
    l_shin_pos = [root_x + offsets['l_shin'][0], root_y + offsets['l_shin'][1], root_z + offsets['l_shin'][2]]
    r_shin_pos = [root_x + offsets['r_shin'][0], root_y + offsets['r_shin'][1], root_z + offsets['r_shin'][2]]
    # Knee bends positively when leg swings forward (approx)
    l_shin_ori = q_from_rpy(0.0, -left_knee, 0.0)
    r_shin_ori = q_from_rpy(0.0, -right_knee, 0.0)
    p.resetBasePositionAndOrientation(parts['l_shin'], l_shin_pos, l_shin_ori)
    p.resetBasePositionAndOrientation(parts['r_shin'], r_shin_pos, r_shin_ori)

    # Feet: place near shins and rotate to match contacting ground when stance
    l_foot_pos = [root_x + offsets['l_foot'][0] + 0.02*math.sin(phase), root_y + offsets['l_foot'][1], root_z + offsets['l_foot'][2]]
    r_foot_pos = [root_x + offsets['r_foot'][0] + 0.02*math.sin(phase+math.pi), root_y + offsets['r_foot'][1], root_z + offsets['r_foot'][2]]
    l_foot_ori = q_from_rpy(0.0, 0.2*math.cos(phase), 0.0)
    r_foot_ori = q_from_rpy(0.0, 0.2*math.cos(phase+math.pi), 0.0)
    p.resetBasePositionAndOrientation(parts['l_foot'], l_foot_pos, l_foot_ori)
    p.resetBasePositionAndOrientation(parts['r_foot'], r_foot_pos, r_foot_ori)

    # small torso bob (up-down) to give more life
    bob = 0.02 * math.sin(phase * 2.0)
    torso_world_bob = [torso_world[0], torso_world[1], torso_world[2] + bob]
    p.resetBasePositionAndOrientation(parts['torso'], torso_world_bob, q_from_rpy(0, 0, 0))
    # shift head with torso bob
    head_world_bob = [head_world[0], head_world[1], head_world[2] + bob * 0.6]
    p.resetBasePositionAndOrientation(parts['head'], head_world_bob, q_from_rpy(0, 0, 0))

    p.stepSimulation()
    # real-time delay
    time.sleep(STEP_TIME)

