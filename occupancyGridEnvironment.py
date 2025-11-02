import numpy as np
import matplotlib.pyplot as plt


class occupancyGridEnvironment:
    def __init__(self, initial_state, goal_state, grid, discretization, size):
        self.agent_state = initial_state
        self.goal_state = goal_state
        self.grid = grid
        self.discretization = discretization
        self.size = size
    
    def render(self):
        image = self.grid.copy()
        image[self.agent_state[0], self.agent_state[1]] = 2
        image[self.goal_state[0], self.goal_state[1]] = 3
        
        plt.figure(dpi = 600)
        plt.title("Occupancy Grid Representatiton")
        plt.axis("off")
        plt.imshow(image)
        plt.show()