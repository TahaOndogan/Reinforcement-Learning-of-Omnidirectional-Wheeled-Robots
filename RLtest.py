import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import environment
from occupancyGridEnvironment import occupancyGridEnvironment
import time
import random
import matplotlib.pyplot as plt
from RL import RLAgent, replayBuffer

import gym

"""
This works for Cart Pole, do not touch, change DQNMecanumLearner.py instead.
2 FC layers of hidden size of 128 each
"""

random.seed(31)
np.random.seed(31)

def playGame(agent):
    env = gym.make('CartPole-v1', render_mode = "rgb_array")
    observation = env.reset()[0]
    terminal = False
    score = 0
    
    t = 0
    while not terminal:        
        action = agent.getAction(observation, epsilon = 0)    
    
        step = env.step(action)
        observation = step[0]
        reward = step[1]
        terminal = step[2]
        
        score += reward
        
        frame = env.render()
        
        if t % 2 == 0:
            plt.figure()
            plt.imshow(frame)
            plt.show()
        
        t += 1
    print("Final Score is: ", score)
        

num_episodes = 10000
state_dim = 4 #5
action_dim = 2 #11
learning_rate = 0.0005
batch_size = 64
discount = 0.99 #gamma
epsilon = 0.3
epsilon_min = 0.05
epsilon_decay = 0.995
buffer_size = 100000
update_frequency = 4 #learn in each "update_frequency" steps
#env = environment()


agent = RLAgent(state_dim, action_dim)
memory = replayBuffer(buffer_size, state_dim, action_dim)

optimizer = optim.Adam(agent.QNet.parameters(), lr = learning_rate)
loss_criterion = nn.MSELoss()

q_loss = np.array([])
scores = np.array([])


#play the game before training just to see what the environment and random action looks like
playGame(agent)    




env = gym.make('CartPole-v1')
global_iterations = 0
for episode in range(num_episodes):
    """
    observation, reward, terminal, _ = env.reset()[0]
    while terminal:
        observation, reward, terminal, _ = env.reset()[0]
    """
    observation = env.reset()[0]
    terminal = False
    score = 0
    
    episode_iterations = 0

    while not terminal:
        global_iterations += 1
        episode_iterations += 1
        old_observation = np.asarray(observation).copy()
        action = agent.getAction(observation, epsilon)

        

        step = env.step(action)
        observation = step[0]
        reward = step[1]
        terminal = step[2]
        
        score += reward
        #print(old_observation)
        #print(observation)
        #print()
        memory.push(old_observation, action, reward, observation, terminal)
        #env.render()
    

        if global_iterations % update_frequency == 0:
            s, a, r, s_, done = memory.sample(batch_size)
            Q = agent.QNet(s)
            Q = Q.gather(1, a.unsqueeze(1)) #see DQN implementation in the website
            #print(Q.shape)
            Q = Q.squeeze(1)
            Q_target = torch.max(agent.QTargetNet(s_), dim = 1)[0].detach()
        
            target = r + discount * Q_target * (1 - done)
        
            loss = loss_criterion(target, Q)
        
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
            q_loss = np.append(q_loss, loss.item())
        
        if global_iterations % 100:
            agent.updateTargetNetwork()
        
        if episode_iterations >= 1000:
            break
    
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    
    scores = np.append(scores, score)
    if episode % 10 == 0:
        plt.figure(0)
        plt.plot(scores, "k")
        plt.show()
        
        plt.figure(1)
        plt.plot(np.log(q_loss), "r")
        plt.show()
     
        
playGame(agent)