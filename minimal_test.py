import pybullet as p
import pybullet_data
import time

physicsClient = p.connect(p.GUI)
if physicsClient < 0:
    print("Failed to connect to PyBullet!")
    exit()

p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.loadURDF("plane.urdf")

# Try loading simpler kuka robot first
kukaId = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0])

# Then try atlas
startPos = [0, 0, 1.5]
startOrientation = p.getQuaternionFromEuler([0, 0, 0])
atlasID = p.loadURDF("atlas/atlas.urdf", startPos, startOrientation, globalScaling=1.8)

p.setGravity(0, 0, -9.8)

while True:
    p.stepSimulation()
    time.sleep(1/240)

