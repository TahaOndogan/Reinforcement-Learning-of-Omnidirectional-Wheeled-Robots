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

from torchviz import make_dot

#TODO: This file is unfinished


state_dim = 2
action_dim = 11

agent = RLAgent(state_dim, action_dim, hidden_dim = 64, dueling = True)
agent.loadQNet("models\\model_obstacles_best.pt", strict = True)


x = torch.randn(1, 102)
y = agent.QNet(x)
make_dot(y, params=dict(agent.QNet.named_parameters())).render("simple_nn", format="png")