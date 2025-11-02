import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from train import train
from environment import environment, playGame
import time
import random
import matplotlib.pyplot as plt
from RL import RLAgent
from RLmemory import replayBuffer

random.seed(31)
np.random.seed(31)

import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

#TODO: make it argparse
#use_pretrained_backbone = False
#device = "cpu"
#save_model = False

def parse_arguments():
    parser = argparse.ArgumentParser(description="Reinforcement Learning Script")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run the model on (cpu or cuda)")
    parser.add_argument("--use_dueling", type=bool, default = True, help="Use Dueling DQN")
    parser.add_argument("--save_model", type=bool, default = True, help="Save the trained model")
    parser.add_argument("--observation_noise", type=bool, default = False, help="observation observation")
    parser.add_argument("--action_noise", type=bool, default = False, help="action observation")
    args = parser.parse_args()
    return args

#play the game before training just to see what the environment and random action looks like
#playGame(agent, epsilon = 0, numObstacles=7, maxStep=1000, device = "cuda")  
        

args = parse_arguments()

device = args.device
save_model = args.save_model
use_dueling = args.use_dueling
observation_noise = args.observation_noise
action_noise = args.action_noise


state_dim = 5
action_dim = 11

agent = RLAgent(state_dim, action_dim, hidden_dim = 32, dueling = use_dueling)
agent.use_device(device)


train(agent,
      num_episodes = 25000,
      state_dim = state_dim,
      action_dim = action_dim,
      learning_rate = 0.0001,
      batch_size = 128,
      discount = 0.96, #gamma # Larger gamma = It's ok to take immideate negative rewards, as long as you tolerate in the future (A.K.A ok to take risks)
      epsilon = 0.9,                                            # But 0.99 discount becomes too hard to train, and becomes unstable 
      epsilon_decay = 0.9999,                                        #TODO: why? https://eitca.org/artificial-intelligence/eitc-ai-arl-advanced-reinforcement-learning/deep-reinforcement-learning/deep-reinforcement-learning-agents/examination-review-deep-reinforcement-learning-agents/what-is-the-significance-of-the-discount-factor-gamma-in-the-context-of-reinforcement-learning-and-how-does-it-influence-the-training-and-performance-of-a-drl-agent/
      epsilon_min = 0.2,
      buffer_size = 500000,
      update_frequency = 2, #learn in each "update_frequency" steps
      target_update_frequency = 64, # update target Q network in each "target_update_frequency" steps
      num_maxObstacles = 10, 
      max_episode_len = 100,
      device = device,
      noisy_observations = observation_noise,
      noisy_action = action_noise,
      save_model = save_model)