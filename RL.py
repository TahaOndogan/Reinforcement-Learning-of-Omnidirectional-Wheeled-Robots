import numpy as np
import random
import copy

import torch
import torch.nn as nn
import torch.optim as optim

random.seed(31)
np.random.seed(31)



class AttentionHead(nn.Module):
    def __init__(self, input_dim, head_size):
        super().__init__()
        self.scale = head_size ** (0.5)
        self.key = nn.Linear(input_dim, head_size, bias = False)
        self.query = nn.Linear(input_dim, head_size, bias = False)
        self.value = nn.Linear(input_dim, head_size, bias = False)
        
        self.softmax = nn.Softmax(dim = -1)
        
    def forward(self, x):
        K = self.key(x)
        Q = self.query(x)
        V = self.value(x)
        
        wei = Q @ K.permute((0, 1, 3, 2))

        wei = self.softmax(wei/self.scale)
        wei = wei @ V
        return wei
    

class ObstacleEncoder(nn.Module):
    def __init__(self, input_dim):
        super(ObstacleEncoder, self).__init__()
        self.N = 3
        #self.attention = AttentionHead(3, 16)
        
        self.fc1 = nn.Linear(input_dim, 32)
        self.ln1 = nn.LayerNorm(32)
        self.fc2 = nn.Linear(32, 32)
        self.ln2 = nn.LayerNorm(32)
        
        self.LSTM = nn.LSTM(32, 32, batch_first=True)
        
        self.fc_lstm = nn.Linear(32, 32)
        self.ln_lstm = nn.LayerNorm(32)
        self.reLU = nn.ReLU()
    
    def forward(self, x):
        x = x.reshape((x.shape[0], self.N, -1, 2))
        
        out = self.reLU(self.ln1(self.fc1(x)))
        out = self.reLU(self.ln2(self.fc2(out))) + out
        out = out.max(dim = 2)[0] # readout

        
        out = self.LSTM(out)[0][:,-1,:] # get o_t_final
        out = self.reLU(self.ln_lstm(self.fc_lstm(out))) + out
        
        return out
        
        

class DeepQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(DeepQNetwork, self).__init__()
        self.ObstacleEncoder = ObstacleEncoder(3)
        
        self.state_dim = state_dim
        
        self.fc_state1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        
        self.fc_state2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        self.fc_state3 = nn.Linear(hidden_dim, action_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)
        
        self.fc_collisions = nn.Linear(hidden_dim, action_dim)
        self.ln_collisions = nn.LayerNorm(hidden_dim)
        self.final_regressor = nn.Linear(action_dim, action_dim)
        self.ReLU = nn.ReLU()
    
    def forward(self, x, check_obstacles = False):
        x_obs = x[:,self.state_dim:]
        x = x[:,:self.state_dim]
        
        out = self.ReLU(self.ln1(self.fc_state1(x)))

       # out = self.ReLU(self.ln2(self.fc_state2(out))) + out
        
        out = self.fc_state3(out)

        if check_obstacles and x_obs.numel():
            x_obs = self.ObstacleEncoder(x_obs)
            #out = torch.cat((out, x_obs), dim = 1)
            out = self.ReLU(self.ln_collisions(self.fc_collisions(x_obs)) + self.ln3(out))
            out = self.final_regressor(out) + out
        return out


class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(DuelingQNetwork, self).__init__()
        self.ObstacleEncoder = ObstacleEncoder(2)
        
        self.state_dim = state_dim
        
        self.fc_state1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        
        self.fc_state2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        self.fc_state3 = nn.Linear(hidden_dim, action_dim)
        
        
        self.fc_state3v = nn.Linear(hidden_dim, 1)
        
        # obstacle layers
        self.ln_collisions = nn.LayerNorm(hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)
        self.final_regressor = nn.Linear(2*hidden_dim, action_dim)
        self.final_regressor_v = nn.Linear(2*hidden_dim, 1)
        self.ReLU = nn.ReLU()
    
    def forward(self, x):
        
        
        x_obs = x[:,self.state_dim:]
        x = x[:,:self.state_dim]

        out = self.ReLU(self.ln1(self.fc_state1(x)))
        no_obs = self.ReLU(self.ln2(self.fc_state2(out))) + out
        
        x_obs = self.ObstacleEncoder(x_obs)
        out = torch.concat((x_obs, no_obs), dim = 1)

        a = self.final_regressor(out)
        v = self.final_regressor_v(out)
        
        out = v + a - a.mean()
        return out



class RLAgent:
    def __init__(self, state_dim, action_dim, hidden_dim = 32, dueling = True):
        self.use_dueling = dueling
        if self.use_dueling:
            self.QNet = DuelingQNetwork(state_dim, action_dim, hidden_dim)
        else:
            self.QNet = DeepQNetwork(state_dim, action_dim, hidden_dim)
        self.QTargetNet = copy.deepcopy(self.QNet)
        self.QTargetNet.eval()
        self.action_dim = action_dim
        

    def getAction(self, state, epsilon, device):
        p = random.uniform(0, 1)
        if p < epsilon:
            return random.randint(0, self.action_dim-1)
        
        state = torch.tensor(state, dtype = torch.float32, device = device).unsqueeze(0)
        with torch.no_grad(): # no need to calculate grad when taking action
            actions = self.QNet(state)
        action = torch.argmax(actions).item()

        return action
    
    def updateTargetNetwork(self):
        self.QTargetNet = copy.deepcopy(self.QNet)
    

    
    def freeze_backbone(self):
        for param in self.QNet.fc_state1.parameters():
            param.requires_grad = False
        for param in self.QNet.ln1.parameters():
            param.requires_grad = False
        for param in self.QNet.fc_state2.parameters():
            param.requires_grad = False
        for param in self.QNet.ln2.parameters():
            param.requires_grad = False
        for param in self.QNet.fc_state3.parameters():
            param.requires_grad = False
        
        if self.use_dueling:
            for param in self.QNet.fc_state3v.parameters():
                param.requires_grad = False            

    def use_device(self, device):
        self.QNet.to(device)
        self.QTargetNet.to(device)
    
    def loadQNet(self, filename, strict = False):
        self.QNet.load_state_dict(torch.load(filename), strict = strict)
        self.QTargetNet.load_state_dict(torch.load(filename), strict = strict)
        self.QTargetNet.eval()
        
    
    
