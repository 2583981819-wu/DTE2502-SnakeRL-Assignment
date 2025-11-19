# Snake-RL: Deep Q-Learning Agent for Snake Game (PyTorch Implementation)
This repository contains a PyTorch-based Deep Q-Learning (DQN) agent that autonomously plays the Snake game, developed for the DTE-2502 Deep Reinforcement Learning course assignment. The codebase is **downloaded locally from GitHub** (https://github.com/DragonWarrior15/snake-rl) and modified for PyTorch compatibility.

## Project Overview
- **Assignment Goal**: Convert the original TensorFlow-based DQN agent to PyTorch, implement the v17.1 model with extended state features, and achieve autonomous gameplay.
- **Core Features**: 
  - 7-dimensional state representation (2 historical frames + 4 direction features + 1 snake length feature)
  - Parallel training with 10 game environments for efficiency
  - Experience replay buffer to stabilize training
  - Target network update to avoid overestimation
- **Technology Stack**: Python 3.9+, PyTorch 1.13.1, NumPy 1.17.3, Pandas, Matplotlib, Pygame

## File Structure
snake-rl/
├── agent.py # DeepQLearningAgent (PyTorch CNN implementation)
├── game_environment.py # SnakeNumpy environment (with obstacle support)
├── replay_buffer.py # ReplayBufferNumpy for experience storage
├── training.py # Training pipeline (2000 episodes, parallel training)
├── snake_test_script.py # Testing script (autonomous agent gameplay)
├── model_config/
│ └── v17.1.json # Model configuration (board size, network params)
├── model_logs/
│ └── v17.1_rewards.csv # Training logs (reward, length per episode)
├── models/
│ └── v17.1/ # Trained model weights (.pth files, iteration 2000)
└── README.md # Project documentation
## Getting Started
### Local Environment Setup (Exact Development Configuration)
The project I use locally installed dependencies with specific versions:
```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install exact dependencies used in development
pip install --user six tqdm numpy==1.17.3 scipy==1.3.1 pandas matplotlib torch==1.13.1 pygame

Verify Dependencies

python
>>> import numpy, torch, pygame
>>> print("All dependencies installed successfully!")
>>> exit()

Installation (Local File Path)

Download the code from GitHub and extract to local path
Navigate to the project directory

Training the Agent

Run the training script with default parameters (v17.1 configuration):
python training.py
Training Parameters: 2000 episodes, batch size=64, epsilon decay=0.995, target network update every 100 episodes.
Output: Trained models are saved to models/v17.1/ every 500 episodes. Training logs are saved to model_logs/v17.1_rewards.csv.
Testing the Trained Agent
Run the autonomous testing script (loads iteration 2000 model weights):
python snake_test_script.py
Press Ctrl+C to terminate testing.
Known Visualization Issue: The game window may flicker during runtime (due to real-time rendering without double buffering; can be optimized in future ).
The script displays the game board, agent actions, and real-time rewards.
Model Architecture
State Representation (7 Channels)
Channel         Index	Feature Description	                        Purpose
0-1	      Historical game frames (2 frames)	        Capture movement trajectory
2-5	      Direction features (up/down/left/right)	Detect snake's current direction
6	      Snake length feature	                                Incorporate growth state into decision
CNN Network Structure (PyTorch)

Input (7 x board_size x board_size)
↓
Conv2d(7, 16, kernel_size=3, padding='same', activation=ReLU)
↓
Conv2d(16, 32, kernel_size=3, padding='same', activation=ReLU)
↓
Flatten()
↓
Linear(32 * board_size * board_size, 256, activation=ReLU)
↓
Linear(256, 4)  # Output: Q-values for 4 actions (0=right,1=down,2=left,3=up)
Training Details
Loss Function: Huber Loss (robust to outliers)
Optimizer: RMSprop (lr=0.00025)
Exploration Strategy: Epsilon-greedy (1.0 → 0.01 decay)
Replay Buffer Size: 100,000 experiences
Training Results
Metric	Value (After 2000 Episodes)
Average Reward	142.38
Average Snake Length	7.88
Maximum Length Achieved	Observed in testing
Training Time	~5 minutes
Training curves (reward and length over episodes) are available in model_logs/v17.1_rewards.csv.
Gameplay Demonstration
A video demonstration of the agent's autonomous gameplay is available at:[G-Drive Presentation Video Link]
Trained Model Access
The trained model weights (final iteration: 2000 episodes) are stored in Google Drive
Key Modifications & Challenges
Modifications from Original Code
Converted TensorFlow-based agent to PyTorch 1.13.1 for better compatibility with local environment.
Extended state representation from 2 channels to 7 channels (added direction and length features).
Fixed index out-of-bounds error in game_environment.py (dynamic no-food step limit).
Optimized legal move filtering to prevent 180-degree turns.
Challenges & Solutions
Challenge	                                                                Solution
Input dimension mismatch (2→7 channels)	Adapted CNN input layer and replay buffer
Agent self-collision	                                       Increased collision penalty and added direction features
Training instability	                                       Used target network and Huber loss
Visualization window flicker	                       Noted as known issue (to fix with double buffering)
Future Improvements
Implement Prioritized Experience Replay to boost sample efficiency.
Add Double DQN to reduce Q-value overestimation.
Integrate Rainbow DQN for advanced performance.
Extend to larger board sizes (15x15) and more complex obstacles.
Fix visualization flicker with double buffering technique.