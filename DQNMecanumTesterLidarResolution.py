import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import environment, playGame
import time
import random
import matplotlib.pyplot as plt
from RL import RLAgent


import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

seed = 2
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

state_dim = 5
action_dim = 11

agent = RLAgent(state_dim, action_dim, hidden_dim = 32, dueling = True)
agent.loadQNet("models\\model_obstacles.pt", strict = True)
#agent.use_device("cuda")

#agent.QNet = torch.compile(agent.QNet)

render = False

accuracies = []
crashes = []
obstacles = list(range(0, 15, 2))
#obstacles = list(range(0, 0, -2))
num_episodes = 100

dynamic = False


lidar_resolutions = [15, 45, 135, 270, 810]

for lidar_resolution in lidar_resolutions:
    acc = 0
    for _ in range(100):
        score, success, decision_time, traj = playGame(agent, 
                                                       epsilon = 0,
                                                       numObstacles=3,
                                                       maxStep= 100,
                                                       size_x = 2.0,
                                                       size_y = 1.5,
                                                       lidar_resolution = lidar_resolution,
                                                       device = "cpu",
                                                       render = render,
                                                       observation_noise = False,
                                                       assign_velocities = True,
                                                       assign_accelerations = True,
                                                       action_noise = True,
                                                       print_score = False,
                                                       show_Traj = False)
        acc += success
    print("Lidar Resolution: ", lidar_resolution, "Accuracy", acc)

