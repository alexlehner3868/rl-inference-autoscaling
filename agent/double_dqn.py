import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import DQN


def double_q_values(online, target, observations):
    # Online network pciks the best action for each of the next states
    actions = online(observations).argmax(dim=1, keepdim=True)
    # Tgt network estimates the value of that action
    return target(observations).gather(1, actions)


class DoubleDQN(DQN):
    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []

        for _ in range(gradient_steps):
            # Get a batch of samples from replay buffer
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            # Apply discounts if applicable 
            discounts = batch.discounts if batch.discounts is not None else self.gamma

            with torch.no_grad():
                next_values = double_q_values(self.q_net, self.q_net_target, batch.next_observations)
                targets = batch.rewards + (1 - batch.dones) * discounts * next_values

            # Get the preducted q val of the action taken
            predictions = self.q_net(batch.observations).gather(1, batch.actions.long())
            
            # Use Hubber loss
            loss = F.smooth_l1_loss(predictions, targets)
            self.policy.optimizer.zero_grad()
            loss.backward()

            # Clip gradients 
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            losses.append(loss.item())
            
        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/loss', np.mean(losses))
