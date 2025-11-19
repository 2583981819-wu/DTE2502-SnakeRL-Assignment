'''
Script for training the snake agent using Deep Q-Learning
'''
# Uncomment to force CPU usage
# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
from tqdm import tqdm
import pandas as pd
import time
from utils import play_game2
from game_environment import SnakeNumpy
from agent import DeepQLearningAgent
import json

# Global configuration
version = 'v17.1'

# Load training parameters from config file
with open(f'model_config/{version}.json', 'r', encoding='utf-8') as f:
    m = json.loads(f.read())
    board_size = m['board_size']
    frames = m['frames']  # Maintain at least 2 frames for motion detection
    max_time_limit = m['max_time_limit']
    supervised = bool(m['supervised'])
    n_actions = m['n_actions']
    obstacles = bool(m['obstacles'])
    buffer_size = m['buffer_size']

# Optimized training hyperparameters
episodes = 2000  # Increased to 2000 for better convergence
log_frequency = 500  # Log and save model every 500 episodes
games_eval = 8  # Number of games for evaluation
n_games_training = 8 * 32  # Increased parallel games for faster experience collection
epsilon, epsilon_end = 1, 0.05  # Higher final epsilon for exploration
decay = 0.995  # Slower epsilon decay rate
reward_type = 'current'
sample_actions = False

# Initialize Deep Q-Learning agent
agent = DeepQLearningAgent(
    board_size=board_size,
    frames=frames,
    n_actions=n_actions,
    buffer_size=buffer_size,
    version=version
)
agent_type = 'DeepQLearningAgent'
print(f'Agent initialized: {agent_type}')

# Load pre-trained model if using supervised mode
if supervised:
    epsilon = 0.01  # Lower exploration for pre-trained models
    try:
        agent.load_model(file_path=f'models/{version}')
    except FileNotFoundError:
        print("No pre-trained model found for supervised training.")

# Populate replay buffer with initial experiences (unsupervised mode)
if not supervised:
    games = 512
    env = SnakeNumpy(
        board_size=board_size,
        frames=frames,
        max_time_limit=max_time_limit,
        games=games,
        frame_mode=True,
        obstacles=obstacles,
        version=version
    )
    ct = time.time()
    _ = play_game2(
        env,
        agent,
        n_actions,
        n_games=games,
        record=True,
        epsilon=epsilon,
        verbose=True,
        reset_seed=False,
        frame_mode=True,
        total_frames=games * 64
    )
    print(f'Initial experience collection took {time.time() - ct:.2f} seconds')

# Initialize training and evaluation environments
env = SnakeNumpy(
    board_size=board_size,
    frames=frames,
    max_time_limit=max_time_limit,
    games=n_games_training,
    frame_mode=True,
    obstacles=obstacles,
    version=version
)
env2 = SnakeNumpy(
    board_size=board_size,
    frames=frames,
    max_time_limit=max_time_limit,
    games=games_eval,
    frame_mode=True,
    obstacles=obstacles,
    version=version
)

# Training metrics logging
model_logs = {
    'iteration': [],
    'reward_mean': [],
    'length_mean': [],
    'games': [],
    'loss': []
}

# Main training loop
for index in tqdm(range(episodes)):
    # Collect new experiences by playing games
    _, _, _ = play_game2(
        env,
        agent,
        n_actions,
        epsilon=epsilon,
        n_games=n_games_training,
        record=True,
        sample_actions=sample_actions,
        reward_type=reward_type,
        frame_mode=True,
        total_frames=n_games_training,
        stateful=True
    )
    # Train agent on collected experiences
    loss = agent.train_agent(
        batch_size=64,
        num_games=n_games_training,
        reward_clip=True
    )

    # Update target network frequently for stability
    if (index + 1) % 100 == 0:
        agent.hard_update_target_net()

    # Log performance and save model at intervals
    if (index + 1) % log_frequency == 0:
        current_rewards, current_lengths, current_games = play_game2(
            env2,
            agent,
            n_actions,
            n_games=games_eval,
            epsilon=-1,  # No exploration during evaluation
            record=False,
            sample_actions=False,
            frame_mode=True,
            total_frames=-1,
            total_games=games_eval
        )
        
        # Update logging dictionary
        model_logs['iteration'].append(index + 1)
        model_logs['reward_mean'].append(round(int(current_rewards) / current_games, 2))
        model_logs['length_mean'].append(round(int(current_lengths) / current_games, 2))
        model_logs['games'].append(current_games)
        model_logs['loss'].append(loss)
        # Save logs to CSV
        pd.DataFrame(model_logs)[['iteration', 'reward_mean', 'length_mean', 'games', 'loss']]\
          .to_csv(f'model_logs/{version}.csv', index=False)

        # Save current model weights
        agent.save_model(file_path=f'models/{version}', iteration=(index + 1))
        # Decay exploration rate
        epsilon = max(epsilon * decay, epsilon_end)