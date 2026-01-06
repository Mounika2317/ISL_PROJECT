import pybullet as p
import pybullet_data
import numpy as np
import time


class HumanoidEnv:

    def __init__(self, urdf_file="atlas/atlas_v4_with_multisense.urdf"):
        self.urdf_file = urdf_file
        self.robot = None

        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")

        self.action_dim = 30  # Atlas has many joints

    def reset(self):
        if self.robot is not None:
            p.removeBody(self.robot)

        startPos = [0, 0, 1.2]  # atlas default height
        startOrientation = p.getQuaternionFromEuler([0, 0, 0])

        self.robot = p.loadURDF(
            self.urdf_file,
            startPos,
            startOrientation,
            flags=p.URDF_USE_SELF_COLLISION
        )

        return self.get_observation()

    def get_observation(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        lin, ang = p.getBaseVelocity(self.robot)
        return np.array(list(pos) + list(orn) + list(lin) + list(ang))

    def step(self, action):
        # simple velocity control on all joints
        for j in range(min(self.action_dim, p.getNumJoints(self.robot))):
            p.setJointMotorControl2(
                bodyUniqueId=self.robot,
                jointIndex=j,
                controlMode=p.VELOCITY_CONTROL,
                targetVelocity=float(action) * 2.0,
                force=200
            )

        p.stepSimulation()

        vel = p.getBaseVelocity(self.robot)[0][0]
        reward = vel

        pos = p.getBasePositionAndOrientation(self.robot)[0]
        done = pos[2] < 0.7  # atlas fell down

        return self.get_observation(), reward, done

    def render(self):
        pass

