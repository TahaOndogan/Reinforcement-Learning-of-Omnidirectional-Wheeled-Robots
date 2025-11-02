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

render = True

accuracies = []
crashes = []

#obstacles = list(range(0, 0, -2))
num_episodes = 100

thetas = np.linspace(0, 2 * np.pi , 19)[:-1]
ATEs = np.asarray([])
for theta in thetas:

    goal = np.asarray([np.cos(theta), np.sin(theta)])
    
    traj = np.asarray([0,0,0]).reshape((1,3))
    
    orientation_error = np.asarray([]).reshape(-1, 2)
    
        
    score, success, decision_time, traj = playGame(agent, 
                                                   epsilon = 0,
                                                   numObstacles=0,
                                                   initial_state = traj[-1],
                                                   goal_state = goal,
                                                   maxStep= 100,
                                                   size_x = 3.0,
                                                   size_y = 2.0,
                                                   device = "cpu",
                                                   render = False,
                                                   observation_noise = False,
                                                   assign_velocities = False,
                                                   assign_accelerations = False,
                                                   action_noise = True,
                                                   print_score = False,
                                                   show_Traj = False)
    
    goal_unit = goal/np.linalg.norm(goal)
    traj_norm = np.linalg.norm(traj, axis = 1)
    
    
    proj = traj[:,:2] @ goal_unit
    ATE = np.mean(np.sqrt(traj_norm ** 2 - proj ** 2))
    print("Theta: ", theta * 180/np.pi, "ADE: ", ATE , "meters")

    ATEs = np.append(ATEs, ATE)

plt.figure(dpi=600, figsize=(6, 4))  # figsize adjusts the aspect ratio

# Title and labels with consistent and larger font sizes
plt.xlabel("Relative Angle (degrees)", fontsize=12)
plt.ylabel("ADE (m)", fontsize=12)

# Stem plot with thicker line and larger markers for better visibility
markerline, stemlines, baseline = plt.stem(thetas * 180 / np.pi, ATEs, basefmt=" ", use_line_collection=True)
plt.setp(markerline, markersize=8, markeredgewidth=1.5)  # Larger marker size and edge width
plt.setp(stemlines, linewidth=2)  # Thicker stems

# Set y-limits to control the vertical range and prevent excessive white space
plt.ylim([0, 0.2])

# Grid with lighter lines for better presentation
plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

# Font size adjustment for ticks
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

# Save with tight bounding box to ensure nothing is clipped
plt.savefig("figures\\ADE.png", bbox_inches="tight")

plt.show()