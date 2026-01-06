# dqn_agent.py
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from config import BATCH_SIZE, REPLAY_CAPACITY, LR, GAMMA, DEVICE, NUM_BINS, HIDDEN_SIZE, TORQUE_BINS

class ReplayBuffer:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action_inds, reward, next_state, done):
        # action_inds: list or np array of length num_joints (each int in [0, num_bins-1])
        self.buffer.append((state, np.array(action_inds, dtype=np.int64), reward, next_state, done))

    def sample(self, batch_size=BATCH_SIZE):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards, dtype=np.float32), np.array(next_states), np.array(dones, dtype=np.float32)

    def __len__(self):
        return len(self.buffer)

class QNetwork(nn.Module):
    def __init__(self, state_dim, num_joints, num_bins=NUM_BINS, hidden=HIDDEN_SIZE):
        super(QNetwork, self).__init__()
        self.num_joints = num_joints
        self.num_bins = num_bins
        self.action_dim = num_joints * num_bins
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.action_dim)
        )

    def forward(self, x):
        # x: [batch, state_dim]
        q = self.net(x)  # [batch, num_joints * num_bins]
        q = q.view(-1, self.num_joints, self.num_bins)  # [batch, num_joints, num_bins]
        return q

class DQNAgent:
    def __init__(self, state_dim, num_joints, num_bins=NUM_BINS, device=DEVICE):
        self.device = device
        self.num_joints = num_joints
        self.num_bins = num_bins
        self.q_net = QNetwork(state_dim, num_joints, num_bins).to(self.device)
        self.target_net = QNetwork(state_dim, num_joints, num_bins).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LR)
        self.replay = ReplayBuffer()
        self.steps_done = 0

    def select_action(self, state, eps):
        # state: numpy array [state_dim]
        self.steps_done += 1
        if random.random() < eps:
            # random action indices for each joint
            return np.random.randint(0, self.num_bins, size=(self.num_joints,), dtype=np.int64)
        else:
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.q_net(state_t)  # [1, num_joints, num_bins]
            # take argmax per joint
            action_inds = torch.argmax(q_values, dim=2).squeeze(0).cpu().numpy()
            return action_inds

    def store_transition(self, state, action_inds, reward, next_state, done):
        self.replay.push(state, action_inds, reward, next_state, done)

    def train_step(self):
        if len(self.replay) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(BATCH_SIZE)

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device)  # [batch, num_joints]
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # Q(s,a) for chosen actions: gather along bins
        q_values = self.q_net(states_t)  # [batch, num_joints, num_bins]
        # expand actions index to match shape for gather
        actions_expanded = actions_t.unsqueeze(-1)  # [batch, num_joints, 1]
        chosen_q = torch.gather(q_values, dim=2, index=actions_expanded).squeeze(-1)  # [batch, num_joints]
        q_of_action = chosen_q.mean(dim=1)  # aggregate per-joint Q into scalar per sample

        # target: r + gamma * max_a' Q_target(s', a') averaged across joints
        with torch.no_grad():
            next_q = self.target_net(next_states_t)  # [batch, num_joints, num_bins]
            max_next_q_per_joint, _ = torch.max(next_q, dim=2)  # [batch, num_joints]
            max_next_q = max_next_q_per_joint.mean(dim=1)  # [batch]

            target = rewards_t + (1.0 - dones_t) * GAMMA * max_next_q

        loss = nn.MSELoss()(q_of_action, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())
