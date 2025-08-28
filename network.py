import torch
from torch import nn
from utils import make_network
import numpy as np

class QNetwork(nn.Module):
    def __init__(self,
                 gamma,
                 state_dim,
                 action_dim,
                 hidden_sizes=[10, 10]):
        super().__init__()
        self.gamma = gamma
        self.action_dim = action_dim
        
        # neural net architecture
        self.network = make_network(state_dim, action_dim, hidden_sizes)
    
    def forward(self, states):
        '''Returns the Q values for each action at each state.'''
        qs = self.network(states)
        return qs

    def get_max_q(self, states):
        # TODO: Get the maximum Q values of all states s.
        qs = self.forward(states)
        max_qs, _ = torch.max(qs, 1)
        return max_qs
    
    def get_action(self, state, eps):
        # TODO: Get the action at a given state according to an epsilon greedy method.
        rand_prob = np.random.rand()

        if rand_prob < eps:
            a = np.random.randint(self.action_dim)
        else:
            qs = self.forward(state.unsqueeze(0))
            a = torch.argmax(qs, 1).item()

        return a
    
    @torch.no_grad()
    def get_targets(self, rewards, next_states, dones):
        # TODO: Get the next Q function targets, as given by the Bellman optimality equation for Q functions.
        max_next_qs = self.get_max_q(next_states)
        targets = rewards + self.gamma * max_next_qs
        targets[dones.bool()] = rewards[dones.bool()]
        return targets