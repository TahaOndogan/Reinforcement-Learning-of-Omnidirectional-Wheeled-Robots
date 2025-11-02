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

seed = 3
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
obstacles = list(range(1, 6, 1))
#obstacles = list(range(0, 0, -2))
num_episodes = 100

dynamic = False



    
scores = np.asarray([])
acc = 0
crs = 0
for episode in range(num_episodes):
    score, success, decision_time, traj = playGame(agent, 
                                                   epsilon = 0,
                                                   numObstacles=3,
                                                   maxStep= 150,
                                                   size_x = 2.0,
                                                   size_y = 1.5,
                                                   device = "cpu",
                                                   render = render,
                                                   observation_noise = False,
                                                   assign_velocities = dynamic,
                                                   assign_accelerations = dynamic,
                                                   action_noise = True,
                                                   print_score = False,
                                                   show_Traj = False,
                                                   lidar_resolution = 20)
    
    scores = np.append(scores, score)
    acc += (success > 0.5) 
    crs += (success <-0.5)
    #render = False



acc /= num_episodes     
crs /= num_episodes
print("Average score is: ", np.mean(scores))
print("Success Ratio is: ", acc)
print("Crash ratio is: ", np.mean(crs))
print("Average decision time: ", decision_time * 1000, "ms")

accuracies.append(acc)
crashes.append(crs)

plt.figure(dpi = 600)
plt.grid("on")
plt.xlabel("Number of Obstacles")
plt.ylabel("Success Rate")
plt.plot(obstacles, accuracies, "b")
plt.plot(obstacles, crashes, "r")
plt.legend(["success", "collision"])

if dynamic:
    plt.title("Dynamic Obstacles")
    plt.savefig("figures\\dynamic.png")
else:
    plt.title("Static Obstacles")
    plt.savefig("figures\\static.png")
 