from environment import environment, playGame
import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
import scipy.sparse.csgraph as csgraph
import random
from RL import RLAgent

import matplotlib.pyplot as plt

random.seed(1)
np.random.seed(1)


env = environment()
observation = env.reset(numObstacles = 8, assign_velocities = False)[0]

obs = env.maze.obstacles[:,:2]
print(obs)

vor = Voronoi(obs)

V = vor.vertices

fig = voronoi_plot_2d(vor)
plt.show()



state_dim = 5
action_dim = 11

agent = RLAgent(state_dim, action_dim, hidden_dim = 32, dueling = True)
agent.loadQNet("models\\model_obstacles.pt", strict = True)
playGame(agent, device = "cpu", env = env, observation = observation)


