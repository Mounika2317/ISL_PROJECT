import pybullet as p
import pybullet_data
import numpy as np
import time
import os

class AtlasEnv:
    def __init__(self):
        # Always open GUI
        self.client = p.connect(p.GUI)

        # Allow loading URDFs
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Gravity
        p.setGravity(0, 0, -9.8)

        # Load ground
        self.plane = p.loadURDF("plane.urdf")

        # Correct Atlas path
        atlas_path = os.path.join(os.getcwd(), "atlas", "atlas.urdf")
        print("Loading Atlas from:", atlas_path)

        # Spawn position
        self.startPos = [0, 0, 1.4]
        self.startOrientation = p.getQuaternionFromEuler([0, 0, 0])

        # Load robot
        self.robot = p.loadURDF(
            atlas_path,
            self.startPos,
            self.startOrientation,
            useFixedBase=False,
            globalScaling=1.0,
            flags=p.URDF_MAINTAIN_LINK_ORDER
        )

        # Fix camera
        p.resetDebugVisualizerCamera(
            cameraDistance=3.0,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 1]
        )

        # Collect movable joints
        self.joint_indices = []
        for j in range(p.getNumJoints(self.robot)):
            info = p.getJointInfo(self.robot, j)
            if info[2] == p.JOINT_REVOLUTE:
                self.joint_indices.append(j)

        print("Controllable joints:", self.joint_indices)

        # Action bins (torques)
        self.torque_bins = np.array([-1.0, -0.5, 0, 0.5, 1.0])

    def get_state(self):
        """Return joint angles + joint velocities + torso orientation."""
        state = []

        # Joint angles & velocities
        for j in self.joint_indices:
            js = p.getJointState(self.robot, j)
            state.append(js[0])  # angle
            state.append(js[1])  # velocity

        # Torso position
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        state.extend(list(pos))
        state.extend(list(orn))

        return np.array(state, dtype=np.float32)

    def step(self, action_bins):
        """Apply torque actions."""
        for i, j in enumerate(self.joint_indices):
            torque = self.torque_bins[action_bins[i]]
            p.setJointMotorControl2(
                bodyUniqueId=self.robot,
                jointIndex=j,
                controlMode=p.TORQUE_CONTROL,
                force=torque
            )

        p.stepSimulation()

        # Reward = forward velocity
        lin_vel, ang_vel = p.getBaseVelocity(self.robot)
        reward = lin_vel[0]

        # Fall check
        pos, _ = p.getBasePositionAndOrientation(self.robot)
        done = pos[2] < 0.7

        return self.get_state(), reward, done

    def reset(self):
        """Reset robot to default standing pose."""
        p.resetBasePositionAndOrientation(
            self.robot,
            self.startPos,
            self.startOrientation
        )
        return self.get_state()

