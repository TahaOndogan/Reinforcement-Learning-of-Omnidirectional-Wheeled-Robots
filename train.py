import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import environment, playGame
from occupancyGridEnvironment import occupancyGridEnvironment
import time
import random
import matplotlib.pyplot as plt
from RL import RLAgent
from RLmemory import replayBuffer

def train(agent,   
          num_episodes = 10000,
          state_dim = 5,
          action_dim = 11,
          learning_rate = 0.0001,
          batch_size = 128,
          discount = 0.98, #gamma
          epsilon = 0.9,
          epsilon_decay = 0.999,
          epsilon_min = 0.2,
          buffer_size = 2500000,
          update_frequency = 8, #learn in each "update_frequency" steps
          target_update_frequency = 512, # update target Q network in each "target_update_frequency" steps
          num_maxObstacles = 4, 
          max_episode_len = 50,
          N = 3,
          device = "cpu",
          noisy_observations = True,
          noisy_action = True,
          save_model = False):
    
    
      
    
    optimizer = optim.Adam(agent.QNet.parameters(), lr = learning_rate, weight_decay = 0.001)
    loss_criterion = nn.MSELoss()
          
    env = environment()
    env.reset(initial_state = None, 
              goal_state = None, 
              size_x = 2,
              size_y = 1.5,
              numObstacles = 0,
              max_step = max_episode_len,
              assign_velocities = np.random.rand() > 0.5,
              N = 3,
              assign_accelerations = False,
              noisy_observations = noisy_observations,
              action_noise = noisy_action)
    
    memory = replayBuffer(buffer_size,  state_dim + (N * 2 * env.lidar_resolution), action_dim)
    
    global_iterations = 0
    best_seen_reward = -100

    q_loss = np.array([])
    scores = np.array([])
    avg_scores = np.array([])
    
    for episode in range(num_episodes):
        numObstacles = random.randint(0, num_maxObstacles)


        observation = env.reset(initial_state = None, 
                                goal_state = None, 
                                size_x = 2,
                                size_y = 1.5,
                                numObstacles = numObstacles,
                                max_step = max_episode_len,
                                assign_velocities = np.random.rand() > 0.5,
                                N = 3,
                                assign_accelerations = False,
                                noisy_observations = noisy_observations,
                                action_noise = noisy_action)[0]
    
        terminal = False
        score = 0
    
        episode_iterations = 0

        while not terminal:
            global_iterations += 1
            episode_iterations += 1
            old_observation = np.asarray(observation).copy()
            action = agent.getAction(observation, epsilon, device)
    
            
            step = env.step(action)
            observation = step[0]
            reward = step[1]
            terminal = step[2]
            numObstacles = step[3]
            score += reward
            
            memory.push(old_observation, action, reward, observation, terminal, numObstacles)
    
            if global_iterations % update_frequency == 0:
                s, a, r, s_, done, numObstacles = memory.sample(batch_size)
                s = s.to(device)
                a = a.to(device)
                r = r.to(device)
                s_ = s_.to(device)
                done = done.to(device)
                
                Q = agent.QNet(s)
                Q = Q.gather(1, a.unsqueeze(1)) #see DQN implementation in Torch website
                Q = Q.squeeze(1)
                
                with torch.no_grad():
                    Q_target = torch.max(agent.QTargetNet(s_), dim = 1)[0].detach()
            
                target = r + discount * Q_target * (1 - done)
            
                loss = loss_criterion(target, Q)
            
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
                q_loss = np.append(q_loss, loss.item())
                

                    
            if global_iterations % target_update_frequency:
                agent.updateTargetNetwork()
            
            if episode_iterations >= max_episode_len:
                break
        
        epsilon *= epsilon_decay
        epsilon = max(epsilon_min, epsilon)
        
        scores = np.append(scores, score)


        if  episode > 51:
            average_score = np.mean(scores[scores.shape[0] - 50:])
            avg_scores = np.append(avg_scores, average_score)
            if best_seen_reward < average_score:
                if save_model:
                    torch.save(agent.QNet.state_dict(), "models\\model_obstacles_best.pt")
                best_seen_reward = average_score
        
    
        if episode % 100 == 0:
            #torch.save(agent.QNet.state_dict(), f"models\\model_obstacles_ckpt{episode%1000}.pt")  
    
            plt.figure(0, dpi = 300)
            #plt.plot(np.log(q_loss), "r")
            plt.plot(q_loss, "r")
            plt.grid("on")
            plt.title("Q function Loss")
            plt.show()
            
            plt.figure(1, dpi = 300)
            plt.plot(avg_scores, "k")
            plt.grid("on")
            plt.title("Average score of last 50 episodes")
            plt.show()
        
    
    if save_model:
        torch.save(agent.QNet.state_dict(), "models\\model_obstacles.pt")