# train dueling DQN with cooldown model and save it to the output path, along with metadata
from agent.train_capacity_models import main

if __name__ == "__main__":
    main(default_model="dueling_cooldown")
