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


def point_to_segment_dist(p1, p2, p):
    # Vector from p1 to p2
    line_vec = p2 - p1
    # Vector from p1 to p
    p1_to_p = p - p1
    
    # Projection of p1_to_p onto the line (p1, p2)
    line_len_squared = np.dot(line_vec, line_vec)
    if line_len_squared == 0:
        # p1 and p2 are the same point
        return np.linalg.norm(p1 - p)
    
    # Calculate projection scalar t
    t = np.dot(p1_to_p, line_vec) / line_len_squared
    
    # Clamp t to the segment [0, 1]
    t = max(0, min(1, t))
    
    # Closest point on the line segment to the point p
    closest_point = p1 + t * line_vec
    
    # Distance from p to the closest point on the segment
    dist = np.linalg.norm(closest_point - p)
    
    return dist

def calculateADE(p1, p2, traj):
    err = []
    for i in range(len(traj)):
        err.append(point_to_segment_dist(p1, p2, traj[i,:2]))
    
    return sum(err)/len(err)


def followWaypoints(goals, agent):
    ATEs = np.asarray([])

    
    trajectories = np.asarray([0,0,0]).reshape((1,3))
    
    for g in range(len(goals)):
        goal = goals[g]

        
        orientation_error = np.asarray([]).reshape(-1, 2)
           
        score, success, decision_time, traj = playGame(agent, 
                                                       epsilon = 0,
                                                       numObstacles=0,
                                                       initial_state = trajectories[-1],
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
    
        #goal_unit = goal/np.linalg.norm(goal)
        #traj_norm = np.linalg.norm(traj[:2], axis = 1)
        
        
        #proj = traj[:,:2] @ goal_unit
        #ATE = np.mean(np.sqrt(traj_norm ** 2 - proj ** 2))
        if g == 0:
            ATE = calculateADE(goals[g-1], goals[g], traj)
        else:
            ATE = calculateADE(goals[g-1], goals[g], traj)
    
        ATEs = np.append(ATEs, ATE)
        trajectories = np.concatenate((trajectories, traj), axis = 0) 
    
    return ATEs, trajectories

seed = 2
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

state_dim = 5
action_dim = 11

agent = RLAgent(state_dim, action_dim, hidden_dim = 32, dueling = True)
agent.loadQNet("models\\model_obstacles.pt", strict = True)

l = 1
goals = np.asarray([[l, l]])

ADE, trajectories = followWaypoints(goals, agent)

plt.figure(dpi=600, figsize=(6, 4))  # figsize adjusts the aspect ratio
plt.plot(trajectories[:,0], trajectories[:,1])
plt.plot(goals[:,0], goals[:,1], "k")
plt.plot(goals[[0,-1],0], goals[[0,-1],1], "k")


