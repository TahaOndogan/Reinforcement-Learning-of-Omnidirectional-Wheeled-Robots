import numpy as np
import random
import copy

import torch
import torch.nn as nn
import torch.optim as optim

class replayBuffer:
    def __init__(self, buffer_size, state_dim, action_dim):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.states = np.zeros((buffer_size, state_dim))
        self.actions = np.zeros(buffer_size)
        self.rewards = np.zeros(buffer_size)
        self.num_obstacles = np.zeros(buffer_size)
        self.next_states = np.zeros((buffer_size, state_dim))
        self.terminals = np.zeros(buffer_size)
        self.pointer = 0
    
    def push(self, state, action, reward, next_state, terminal, num_obstacles = None):
        index = self.pointer % self.buffer_size
        self.states[index,:state.shape[0]] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index, :next_state.shape[0]] = next_state
        if num_obstacles != None:
            self.num_obstacles[index] = num_obstacles
        
        if terminal:
            self.terminals[index] = 1
        
        self.pointer += 1
        
    def sample(self, batch_size):
        max_index = min(self.pointer, self.buffer_size)
        
        #sampled_indices = np.random.permutation(max_index)[:batch_size]
        sampled_indices = np.random.choice(max_index, size = batch_size)
        
        return torch.tensor(self.states[sampled_indices], dtype = torch.float32),\
            torch.tensor(self.actions[sampled_indices], dtype = torch.int64),\
                torch.tensor(self.rewards[sampled_indices], dtype = torch.float32),\
                    torch.tensor(self.next_states[sampled_indices], dtype = torch.float32),\
                        torch.tensor(self.terminals[sampled_indices], dtype = torch.float32),\
                            self.num_obstacles[sampled_indices]

    def flush(self):
        self.buffer_size
        self.states = np.zeros((self.buffer_size, self.state_dim))
        self.actions = np.zeros(self.buffer_size)
        self.rewards = np.zeros(self.buffer_size)
        self.num_obstacles = np.zeros(self.buffer_size)
        self.next_states = np.zeros((self.buffer_size, self.state_dim))
        self.terminals = np.zeros(self.buffer_size)
        self.pointer = 0
        