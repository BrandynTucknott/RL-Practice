from collections import defaultdict
import gymnasium as gym
import numpy as np

# Q-Values
# rows - states; hand value, dealer card, ace or not
# cols - actions; hit or stand
# values - expected future reward

# Environment Info
# goal - get closer to 21 than the dealer without going over
# observations - your hand, dealaer card, usable ace
# discrete actions - hit or stand
# immediate feedback - win, lose, or draw after each hand
# infinite deck (cards drawn with replacement)


# Environment Details
# Observation
#   player_sum:     current hand value (4 - 21)
#   dealer_card:    faceup card (1-10)
#   usable_ace:     player has a usable ace (True or False)
#
# Actions
#   Stand = 0
#   Hit = 1
#
# Rewards
#   win: +1
#   loss: -1
#   draw: 0
#
# Episode Ends
#   player stands (ends turn)
#   player busts (goes over 21)

class BlackjackAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float=0.95
    ):
        """
        Initialize a Q-Learning agent.
        
        Args:
        env: training environment
        learning_rate: how quickly to update Q-values (0-1)
        initial_epsilon: starting exploration rate (usually 1.0)
        epsilon_decay: how much to reduce epsilon each episode
        final_epsilon: minimum exploration rate (usually 0.1)
        discount_factor: how much to value future rewards (0-1)
        """
        self.env = env
        
        # Q-table: maps (state, action) to expected reward
        # defaultdict automatically creates entries with zero for new entries
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))
        
        self.lr = learning_rate
        self.discount_factor = discount_factor
        
        # Exploration Parameters
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        
        # Track learning progress
        self.training_error = []
        
    def get_action(self, obs: tuple[int, int, bool]) -> int:
        """
        Choose an action using epsilon greedy strategy
        
        Returns:
            action: 0 (stand), 1 (hit)
        """
        # With probability epsilon, explore
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        # With probability (1 - epsilon), exploit (best known action)
        else:
            return int(np.argmax(self.q_values[obs]))
        
    def update(
        self,
        obs: tuple[int, int, bool],
        action: int,
        reward: float,
        terminated: bool,
        next_obs: tuple[int, int, bool]
    ):
        """Update Q-value based on experience
        
        Heart of Q-Learning: learn from (state, action, reward, next_state)
        """
        # What's the best we could do from the next state?
        # (Zero if episode terminated - no future rewards possible)
        future_q_value = (not terminated) * np.max(self.q_values[next_obs])
        
        # What should the Q-value be? (Bellman equation)
        target = reward + self.discount_factor * future_q_value
        
        # How wrong was our estimate?
        temporal_difference = target - self.q_values[obs][action]
        
        # update our estimate in the direction of the error
        # learning rate controls how big the steps we take
        self.q_values[obs][action] = self.q_values[obs][action] + self.lr * temporal_difference
        
        # track learning progress (for debugging or graphing)
        self.training_error.append(temporal_difference)
        
    def decay_epsilon(self):
        """Reduce exploration rate after each episode"""
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)
        
        
        
# Training Hyperparameters
learning_rate = 0.01    # how fast to learn (higher = faster, but less stable)
n_episodes = 100_000    # number of hands to practice
start_epsilon = 1.0     # start with 100% random actions
epsilon_decay = start_epsilon / (n_episodes / 2) # reduce exploration rate over time
final_epsilon = 0.1     # minimum exploration rate

# Create Environment and Agent
env = gym.make("Blackjack-v1", sab=False)
env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

agent = BlackjackAgent(
    env = env,
    learning_rate = learning_rate,
    initial_epsilon = start_epsilon,
    epsilon_decay = epsilon_decay,
    final_epsilon = final_epsilon
)






# Training Loop:
from tqdm import tqdm # progress bar
for episode in tqdm(range(n_episodes)):
    # Start a new hand
    obs, info = env.reset()
    done = False
    
    # Play one complete hand
    while not done:
        # Agent chooses action
        action = agent.get_action(obs)
        
        # Take action and observe results
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        # Learn from this experience
        agent.update(obs, action, reward, terminated, next_obs)
        
        # Move to next state
        done = terminated or truncated
        obs = next_obs
    
    # Reduce exploration rate at episode end
    agent.decay_epsilon()
    
    
    
    
    
    
# Plot the results
from matplotlib import pyplot as plt

def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return np.convolve(
        np.array(arr).flatten(),
        np.ones(window),
        mode=convolution_mode
    ) / window

# Smooth over a 500-episode window
rolling_length = 500
fig, axs = plt.subplots(ncols=3, figsize=(12, 5))

# Episode rewards (win/loss performance)
axs[0].set_title("Episode rewards")
reward_moving_average = get_moving_avgs(
    env.return_queue,
    rolling_length,
    "valid"
)
axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
axs[0].set_ylabel("Average Reward")
axs[0].set_xlabel("Episode")

# Episode lengths (how many actions per hand)
axs[1].set_title("Episode lengths")
length_moving_average = get_moving_avgs(
    env.length_queue,
    rolling_length,
    "valid"
)
axs[1].plot(range(len(length_moving_average)), length_moving_average)
axs[1].set_ylabel("Average Episode Length")
axs[1].set_xlabel("Episode")

# Training error (how much we're still learning)
axs[2].set_title("Training Error")
training_error_moving_average = get_moving_avgs(
    agent.training_error,
    rolling_length,
    "same"
)
axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
axs[2].set_ylabel("Temporal Difference Error")
axs[2].set_xlabel("Step")

plt.tight_layout()
plt.show()











# Test the trained agent
def test_agent(agent, env, num_episodes=1000):
    """Test agent performance without learning or exploration."""
    total_rewards = []

    # Temporarily disable exploration for testing
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Pure exploitation

    for _ in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    # Restore original epsilon
    agent.epsilon = old_epsilon

    win_rate = np.mean(np.array(total_rewards) > 0)
    average_reward = np.mean(total_rewards)

    print(f"Test Results over {num_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")

# Test your agent
test_agent(agent, env)