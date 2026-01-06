import pybullet as p
import pybullet_data
import time
import math

# Connect to PyBullet GUI
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Load floor
planeId = p.loadURDF("plane.urdf")

# Load humanoid upright
startPos = [0, 0, 1]
startOrientation = p.getQuaternionFromEuler([math.pi/2, 0, 0])
humanoidId = p.loadURDF(
    "humanoid/humanoid.urdf",
    startPos,
    startOrientation,
    globalScaling=0.5,
    useFixedBase=True
)

# Gravity
p.setGravity(0, 0, -9.8)


def compute_rotation(angle):
    """Quaternion for standing upright + rotation around Z-axis"""
    return p.getQuaternionFromEuler([math.pi/2, 0, angle])


def animate_humanoid_rotation_once(humanoid_id, base_pos, speed=0.01):
    """Rotate humanoid 360° once and stop"""
    angle = 0
    target_angle = 2 * math.pi  # 360 degrees

    while angle < target_angle:
        angle += speed
        if angle > target_angle:
            angle = target_angle  # clamp to exactly 360°
        
        quat = compute_rotation(angle)
        p.resetBasePositionAndOrientation(humanoid_id, base_pos, quat)
        p.stepSimulation()
        time.sleep(1/240)

    print("[INFO] Rotation complete.")


# Run rotation once
animate_humanoid_rotation_once(humanoidId, startPos)

# Keep the window open indefinitely after rotation
print("[INFO] Humanoid stopped. Simulation window remains open.")
while True:
    p.stepSimulation()
    time.sleep(1/240)

