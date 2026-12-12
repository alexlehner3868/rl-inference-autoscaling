"""Train dueling DQN with cooldown using the shared measured 0–6 protocol."""
from agent.train_capacity_models import main

if __name__ == "__main__":
    main(default_model="dueling_cooldown")
