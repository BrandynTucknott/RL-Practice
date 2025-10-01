import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym

# constants
EPISODES = 20
MAX_STEPS = 100

# ==============================================================================
# Gym API init
# ==============================================================================
# initialize the environment
# goal: balance a pole on a moving cart
# Fast Training
# well-defined pass and fail criteria
env = gym.make("CartPole-v1", render_mode=None)


# two hyperparameters
#   - learning rate: alpha
#   - discount factor: gamma
ALPHA = 0.2
GAMMA = 0.9

# initialize policy parameters theta (here?)

# =======================================================================================
# Algorithm: REINFORCE
# =======================================================================================
# for each episode:
#   generate an episode:
#       for each step:
#           G = discounted reward sum
#           theta = modified policy parameters

# reset environment to generate observation
for _ in range(EPISODES):
    for _ in range(MAX_STEPS):
        obs, info = env.reset()
        
        # insert policy: currently a random action space sample
        action = env.action_space.sample()
        
        # step through env with action; get next obs, reward, and if episode terminated or truncated
        obs, reward, term, trunc, info = env.step(action)
        
        # reset and start a new episode if done
        if term or trunc:
            break
            # obs, info = env.reset()    
            
# clean up
env.close()