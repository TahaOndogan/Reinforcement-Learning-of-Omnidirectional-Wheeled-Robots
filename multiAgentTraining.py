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

from train import train
import multiprocessing






def run_training(thread_index):
    agent = RLAgent(2, 11, hidden_dim = 64, dueling = True) 
    agent.loadQNet("models\\model_obstacles_backbone.pt")
    agent.use_device("cpu")
    print(thread_index)
    train(agent, thread=thread_index)

if __name__ == "__main__":
    num_threads = 5  # Number of threads (0 to 4)
    
    num_processes = 4
    threads = list(range(num_processes))
    

    
    with multiprocessing.Pool(processes=num_threads) as pool:
        pool.map(run_training, range(num_threads))