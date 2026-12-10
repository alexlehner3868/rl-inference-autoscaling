import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class QuadraticQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # use 3 heads for quadratic fucntion
        del self.q_net

        # Turn 8 input features into a shared representation
        self.encoder = nn.Sequential(nn.Linear(self.features_dim,128),nn.ReLU(),
                                     nn.Linear(128,128),nn.ReLU())
        self.value = nn.Linear(128,1)
        self.center = nn.Linear(128,1)
        self.curvature = nn.Linear(128,1)

        self.register_buffer('worker_targets',torch.arange(1,self.action_space.n+1,dtype=torch.float32))

    def forward(self, obs):
        z = self.encoder(self.extract_features(obs,self.features_extractor))
        # Make sure the worker count is 1-10
        center = 1 + (self.action_space.n-1)*torch.sigmoid(self.center(z))
        # Calculate advantage baseed on curvature 
        advantage = -(F.softplus(self.curvature(z))+.01)*(self.worker_targets-center).square()
        # Center the advantages and add shared state val to get one Qval per count
        return self.value(z)+advantage-advantage.mean(dim=1,keepdim=True)


class QuadraticDQNPolicy(DQNPolicy):
    def make_q_net(self):
        args = self._update_features_extractor(self.net_args,features_extractor=None)
        return QuadraticQNetwork(**args).to(self.device)
