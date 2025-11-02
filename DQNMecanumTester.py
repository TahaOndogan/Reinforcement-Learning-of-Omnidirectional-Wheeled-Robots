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

seed = 4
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

accuracies_dynamic = []
collisions_dynamic = []

accuracies_static = []
collisions_static = []

obstacles = list(range(1, 6, 1))
#obstacles = list(range(0, 0, -2))
num_episodes = 100

dynamic = False

score, success, decision_time, traj = playGame(agent, 
                                               epsilon = 0,
                                               numObstacles=5,
                                               maxStep= 150,
                                               size_x = 2.0,
                                               size_y = 1.5,
                                               device = "cpu",
                                               render = False,
                                               observation_noise = False,
                                               assign_velocities = True,
                                               assign_accelerations = True,
                                               action_noise = True,
                                               print_score = False,
                                               show_Traj = True)

score, success, decision_time, traj = playGame(agent, 
                                               epsilon = 0,
                                               numObstacles=2,
                                               maxStep= 150,
                                               size_x = 2.0,
                                               size_y = 1.5,
                                               device = "cpu",
                                               render = False,
                                               observation_noise = False,
                                               assign_velocities = False,
                                               assign_accelerations = False,
                                               action_noise = True,
                                               print_score = False,
                                               show_Traj = True)





for numObstacles in obstacles:
    
    scores = np.asarray([])
    acc = 0
    crs = 0
    for episode in range(num_episodes):
        score, success, decision_time, traj = playGame(agent, 
                                                       epsilon = 0,
                                                       numObstacles=numObstacles,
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
                                                       show_Traj = False)
        
        scores = np.append(scores, score)
        acc += (success > 0.5) 
        crs += (success <-0.5)
        #render = False
    
    print("\nNumObstacles: ", numObstacles)


    acc /= num_episodes     
    crs /= num_episodes
    print("Average score is: ", np.mean(scores))
    print("Success Ratio is: ", acc)
    print("Crash ratio is: ", np.mean(crs))
    print("Average decision time: ", decision_time * 1000, "ms")
    
    accuracies_static.append(acc)
    collisions_static.append(crs)

dynamic = True

for numObstacles in obstacles:
    
    scores = np.asarray([])
    acc = 0
    crs = 0
    for episode in range(num_episodes):
        score, success, decision_time, traj = playGame(agent, 
                                                       epsilon = 0,
                                                       numObstacles=numObstacles,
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
                                                       show_Traj = False)
        
        scores = np.append(scores, score)
        acc += (success > 0.5) 
        crs += (success <-0.5)
        #render = False
    
    print("\nNumObstacles: ", numObstacles)


    acc /= num_episodes     
    crs /= num_episodes
    print("Average score is: ", np.mean(scores))
    print("Success Ratio is: ", acc)
    print("Crash ratio is: ", np.mean(crs))
    print("Average decision time: ", decision_time * 1000, "ms")
    
    accuracies_dynamic.append(acc)
    collisions_dynamic.append(crs)

epsilon = 0.01
collisions_static = np.asarray(collisions_static) + epsilon  # Add epsilon to zero values

# Create the barplot
plt.figure(figsize=(8, 6))

# Bar width
bar_width = 0.2

# Set position of bar on X axis
r1 = np.arange(len(obstacles))
r2 = [x + bar_width for x in r1]
r3 = [x + bar_width for x in r2]
r4 = [x + bar_width for x in r3]

# Accuracies (good performance)
plt.bar(r1, accuracies_dynamic, width=bar_width, edgecolor='grey', label='Accuracy in \n    Dynamic Env.')
plt.bar(r3, accuracies_static, width=bar_width, edgecolor='grey', label='Accucarcy in \n    Static Env.')

# Collisions (bad performance)
plt.bar(r2, collisions_dynamic, width=bar_width, edgecolor='grey', label='Collisions in \n    Dynamic Env.')
plt.bar(r4, collisions_static, width=bar_width, edgecolor='grey', label='Collisions in \n    Static Env.')

# Add titles and labels
plt.xlabel('Obstacle Number', fontsize=12)
plt.ylabel('Rate (%)', fontsize=12)
plt.xticks([r + bar_width*1.5 for r in range(len(obstacles))], obstacles)
plt.yticks(np.linspace(0, 1, 11))
plt.xlim([-0.5, 6.3])
# Positioning the legend inside the plot, in the upper right corner
plt.legend(loc='upper right', fontsize=12)

# Adjust layout for better spacing
plt.tight_layout()

# Save the figure (use high-resolution for journal publication)
plt.savefig('figures\\barplot_obstacle_performance.png', dpi=600, bbox_inches='tight')

# Show the plot
plt.show()