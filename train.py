import pybullet as p
import pybullet_data
import time
import math

# -----------------------------------------
# 1️⃣ Connect to PyBullet GUI
# -----------------------------------------
physicsClient = p.connect(p.GUI)
if physicsClient < 0:
    print("Failed to connect to PyBullet!")
    exit()

# -----------------------------------------
# 2️⃣ Set URDF search path and gravity
# -----------------------------------------
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)

# -----------------------------------------
# 3️⃣ Load floor plane
# -----------------------------------------
planeId = p.loadURDF("plane.urdf")

# -----------------------------------------
# 4️⃣ Load humanoid robot
# -----------------------------------------
startPos = [0, 0, 1.6]  # Increased z for floor contact & visibility
startOrientation = p.getQuaternionFromEuler([0, 0, 0])

robotId = p.loadURDF("humanoid/humanoid.urdf", startPos, startOrientation)

# -----------------------------------------
# 5️⃣ Reset base and joints for upright pose
# -----------------------------------------
pos, orn = p.getBasePositionAndOrientation(robotId)
p.resetBasePositionAndOrientation(robotId, [pos[0], pos[1], startPos[2]], p.getQuaternionFromEuler([0,0,0]))

num_joints = p.getNumJoints(robotId)
for j in range(num_joints):
    p.resetJointState(robotId, j, targetValue=0.0)

# -----------------------------------------
# 6️⃣ Adjust camera
# -----------------------------------------
p.resetDebugVisualizerCamera(cameraDistance=4.0,
                             cameraYaw=50,
                             cameraPitch=-30,
                             cameraTargetPosition=[0,0,1.6])

# -----------------------------------------
# 7️⃣ Initial steps to settle robot
# -----------------------------------------
for _ in range(200):
    p.stepSimulation()
    time.sleep(1./240.)

# -----------------------------------------
# 8️⃣ Walking motion loop
# -----------------------------------------
# Example joint indices (check URDF for actual)
hip_left = 2
knee_left = 3
hip_right = 5
knee_right = 6

for t in range(10000):
    # Hip swing
    p.setJointMotorControl2(robotId, hip_left, p.POSITION_CONTROL,
                            targetPosition=0.3*math.sin(0.01*t), force=100)
    p.setJointMotorControl2(robotId, hip_right, p.POSITION_CONTROL,
                            targetPosition=-0.3*math.sin(0.01*t), force=100)
    
    # Knee bend opposite to hip
    p.setJointMotorControl2(robotId, knee_left, p.POSITION_CONTROL,
                            targetPosition=0.2*math.cos(0.01*t), force=100)
    p.setJointMotorControl2(robotId, knee_right, p.POSITION_CONTROL,
                            targetPosition=0.2*math.cos(0.01*t + math.pi), force=100)
    
    p.stepSimulation()
    time.sleep(1./240.)

# -----------------------------------------
# 9️⃣ Disconnect
# -----------------------------------------
p.disconnect()









