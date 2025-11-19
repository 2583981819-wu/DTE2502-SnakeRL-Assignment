"""
Contains all agent implementations
"""
from replay_buffer import ReplayBuffer, ReplayBufferNumpy
import numpy as np
import time
import pickle
from collections import deque
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


def huber_loss(y_true, y_pred, delta=1.0):
    """PyTorch implementation of Huber loss"""
    error = y_true - y_pred
    quad_error = 0.5 * error ** 2
    lin_error = delta * (torch.abs(error) - 0.5 * delta)
    return torch.where(torch.abs(error) < delta, quad_error, lin_error)


def mean_huber_loss(y_true, y_pred, delta=1.0):
    """Mean of Huber loss"""
    return torch.mean(huber_loss(y_true, y_pred, delta))


class Agent():
    """Base class for all agents
    This class extends to the following classes:
    DeepQLearningAgent
    HamiltonianCycleAgent
    BreadthFirstSearchAgent

    Attributes
    ----------
    _board_size : int
        Size of board, keep greater than 6 for useful learning
        should match the environment's board size
    _n_frames : int
        Total frames to keep in history for prediction
        should match the environment's frame count
    _buffer_size : int
        Size of the replay buffer (number of examples to store)
    _n_actions : int
        Total actions available in the environment
    _gamma : float
        Reward discount factor for future rewards (<1 for convergence)
    _use_target_net : bool
        Whether to use a target network for stable Q-value estimation
    _input_shape : tuple
        Shape of individual state inputs (H, W, C)
    _board_grid : numpy array
        Grid for converting between row/col and flattened indices
    _version : str
        Model version string for configuration loading
    """
    def __init__(self, board_size=10, frames=2, buffer_size=10000,
                 gamma=0.99, n_actions=3, use_target_net=True,
                 version=''):
        """Initialize the base agent

        Parameters
        ----------
        board_size : int, optional
            Environment board size
        frames : int, optional
            Number of historical frames to keep in state
        buffer_size : int, optional
            Replay buffer capacity
        gamma : float, optional
            Discount factor for future rewards
        n_actions : int, optional
            Number of possible actions in the environment
        use_target_net : bool, optional
            Whether to use a target network
        version : str, optional
            Model version for configuration loading
        """
        self._board_size = board_size
        self._n_frames = frames
        # New: Calculate total feature dimensions (frames + direction features + length feature)
        self._total_features = self._n_frames + 5  # 2 frames + 4 directions + 1 length
        self._buffer_size = buffer_size
        self._n_actions = n_actions
        self._gamma = gamma
        self._use_target_net = use_target_net
        # Fixed: Input shape includes new features
        self._input_shape = (self._board_size, self._board_size, self._total_features)
        self.reset_buffer()  # Initialize replay buffer
        self._board_grid = np.arange(0, self._board_size**2).reshape(self._board_size, -1)
        self._version = version
        # Set device (CPU/GPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_gamma(self):
        """Returns the agent's gamma value"""
        return self._gamma

    def reset_buffer(self, buffer_size=None):
        """Reset the replay buffer
        
        Parameters
        ----------
        buffer_size : int, optional
            New buffer size (uses original if not specified)
        """
        if buffer_size is not None:
            self._buffer_size = buffer_size
        # Fixed: Pass total feature dimensions
        self._buffer = ReplayBufferNumpy(
            self._buffer_size, 
            self._board_size, 
            self._total_features, 
            self._n_actions
        )

    def get_buffer_size(self):
        """Get current number of elements in buffer"""
        return self._buffer.get_current_size()

    def add_to_buffer(self, board, action, reward, next_board, done, legal_moves):
        """Add a transition to the replay buffer
        
        Parameters
        ----------
        board : numpy array
            Current state (batch or single state)
        action : numpy array/int
            Action taken
        reward : numpy array/int
            Reward received
        next_board : numpy array
            Next state after action
        done : numpy array/int
            Termination indicator (1 if episode ended)
        legal_moves : numpy array
            Binary mask of legal actions for next state
        """
        self._buffer.add_to_buffer(board, action, reward, next_board, done, legal_moves)

    def save_buffer(self, file_path='', iteration=None):
        """Save buffer to disk
        
        Parameters
        ----------
        file_path : str, optional
            Save directory
        iteration : int, optional
            Iteration number for file naming
        """
        iteration = iteration or 0
        assert isinstance(iteration, int), "iteration must be an integer"
        with open(f"{file_path}/buffer_{iteration:04d}", 'wb') as f:
            pickle.dump(self._buffer, f)

    def load_buffer(self, file_path='', iteration=None):
        """Load buffer from disk
        
        Parameters
        ----------
        file_path : str, optional
            Directory containing buffer
        iteration : int, optional
            Iteration number for file naming
            
        Raises
        ------
        FileNotFoundError
            If buffer file doesn't exist
        """
        iteration = iteration or 0
        assert isinstance(iteration, int), "iteration must be an integer"
        with open(f"{file_path}/buffer_{iteration:04d}", 'rb') as f:
            self._buffer = pickle.load(f)

    def _point_to_row_col(self, point):
        """Convert flattened index to (row, col) coordinates
        
        Parameters
        ----------
        point : int
            Flattened index
            
        Returns
        -------
        tuple
            (row, col) coordinates
        """
        return (point // self._board_size, point % self._board_size)

    def _row_col_to_point(self, row, col):
        """Convert (row, col) coordinates to flattened index
        
        Parameters
        ----------
        row : int
            Row coordinate
        col : int
            Column coordinate
            
        Returns
        -------
        int
            Flattened index
        """
        return row * self._board_size + col


class DeepQLearningAgent(Agent):
    """Agent implementing Deep Q-Learning algorithm

    Attributes
    ----------
    _model : torch.nn.Module
        Main Q-network for action-value estimation
    _target_net : torch.nn.Module
        Target network for stable training
    _optimizer : torch.optim.Optimizer
        Optimizer for training the main network
    """
    def __init__(self, board_size=10, frames=4, buffer_size=10000,
                 gamma=0.99, n_actions=3, use_target_net=True,
                 version=''):
        """Initialize DQN agent
        
        Parameters
        ----------
        See Agent class for parameters
        """
        super().__init__(
            board_size=board_size,
            frames=frames,
            buffer_size=buffer_size,
            gamma=gamma,
            n_actions=n_actions,
            use_target_net=use_target_net,
            version=version
        )
        self.reset_models()

    def reset_models(self):
        """Initialize or reset the neural networks"""
        self._model = self._agent_model().to(self.device)
        self._optimizer = optim.RMSprop(self._model.parameters(), lr=0.0005)
        if self._use_target_net:
            self._target_net = self._agent_model().to(self.device)
            self.hard_update_target_net()

    def _agent_model(self):
        """Create the Q-network from configuration
        
        Returns
        -------
        torch.nn.Sequential
            Q-network model
        """
        # Load model configuration
        with open(f'model_config/{self._version}.json', 'r') as f:
            config = json.load(f)
        
        layers = []
        # Fixed: Input channels equal total feature dimensions
        input_channels = self._total_features  # PyTorch uses (C, H, W) format

        for layer_spec in config['model'].values():
            layer_type = layer_spec['type']
            
            if layer_type == 'Conv2D':
                # Handle convolutional layer parameters
                kernel_size = tuple(layer_spec['kernel_size'])
                # Convert "same" padding to valid integer padding
                if layer_spec['padding'] == 'same':
                    padding = (kernel_size[0] // 2, kernel_size[1] // 2)
                else:
                    padding = tuple(layer_spec['padding']) if isinstance(layer_spec['padding'], list) else layer_spec['padding']
                
                layers.append(nn.Conv2d(
                    in_channels=input_channels,
                    out_channels=layer_spec['filters'],
                    kernel_size=kernel_size,
                    stride=layer_spec.get('strides', 1),
                    padding=padding
                ))
                layers.append(nn.ReLU())
                input_channels = layer_spec['filters']
            
            elif layer_type == 'Flatten':
                layers.append(nn.Flatten())
            
            elif layer_type == 'Dense':
                # Calculate input features for dense layer
                if isinstance(layers[-1], nn.Flatten):
                    # Compute flattened dimension using dummy input
                    dummy = torch.randn(1, self._total_features, self._board_size, self._board_size)
                    for layer in layers[:-1]:  # Exclude Flatten for calculation
                        dummy = layer(dummy)
                    input_features = dummy.numel()  # Total elements after flattening
                    # Re-add Flatten layer (removed temporarily for calculation)
                    layers.pop()
                    layers.append(nn.Flatten())
                else:
                    # Previous layer is a Dense layer
                    input_features = layers[-2].out_features
                
                layers.append(nn.Linear(
                    in_features=input_features,
                    out_features=layer_spec['units']
                ))
                layers.append(nn.ReLU())
                input_features = layer_spec['units']  # Update for next layers

        # Final output layer (Q-values for each action)
        layers.append(nn.Linear(input_features, self._n_actions))
        
        return nn.Sequential(*layers)

    def _prepare_input(self, board):
        """Preprocess state for network input
        
        Parameters
        ----------
        board : numpy array
            Raw state (shape: [batch, H, W, C] or [H, W, C])
            
        Returns
        -------
        torch.Tensor
            Preprocessed tensor (shape: [batch, C, H, W])
        """
        # Add batch dimension if missing
        if board.ndim == 3:
            board = board.reshape((1,) + self._input_shape)
        # Convert to (batch, C, H, W) format for PyTorch
        board = np.transpose(board, (0, 3, 1, 2))
        # Normalize and convert to tensor
        board = self._normalize_board(board.copy())
        return torch.tensor(board, dtype=torch.float32).to(self.device)

    def _normalize_board(self, board):
        """Normalize board values to [0, 1] range
        
        Parameters
        ----------
        board : numpy array
            Raw board state
            
        Returns
        -------
        numpy array
            Normalized board
        """
        return board.astype(np.float32) / 4.0

    def move(self, board, legal_moves, value=None):
        """Select action with maximum Q-value (greedy policy)
        
        Parameters
        ----------
        board : numpy array
            Current state
        legal_moves : numpy array
            Binary mask of legal actions
        value : None, optional
            Placeholder for compatibility
            
        Returns
        -------
        numpy array
            Selected actions (one per batch element)
        """
        self._model.eval()
        with torch.no_grad():
            # Preprocess input and get Q-values
            board_tensor = self._prepare_input(board)
            q_values = self._model(board_tensor)
            # Mask illegal moves with -infinity
            legal_moves_tensor = torch.tensor(legal_moves, dtype=torch.float32).to(self.device)
            q_values = torch.where(legal_moves_tensor == 1, q_values, -torch.inf)
            # Select action with maximum Q-value
            actions = torch.argmax(q_values, dim=1).cpu().numpy()
        self._model.train()
        return actions

    def save_model(self, file_path='', iteration=None):
        """Save model weights to disk
        
        Parameters
        ----------
        file_path : str, optional
            Save directory
        iteration : int, optional
            Iteration number for file naming
        """
        iteration = iteration or 0
        assert isinstance(iteration, int), "iteration must be an integer"
        # Save main model
        torch.save(
            self._model.state_dict(),
            f"{file_path}/model_{iteration:04d}.pth"
        )
        # Save target network if used
        if self._use_target_net:
            torch.save(
                self._target_net.state_dict(),
                f"{file_path}/model_{iteration:04d}_target.pth"
            )

    def load_model(self, file_path='', iteration=None):
        """Load model weights from disk
        
        Parameters
        ----------
        file_path : str, optional
            Directory containing models
        iteration : int, optional
            Iteration number for file naming
        """
        iteration = iteration or 0
        assert isinstance(iteration, int), "iteration must be an integer"
        # Load main model
        self._model.load_state_dict(
            torch.load(f"{file_path}/model_{iteration:04d}.pth", map_location=self.device)
        )
        # Load target network if used
        if self._use_target_net:
            self._target_net.load_state_dict(
                torch.load(f"{file_path}/model_{iteration:04d}_target.pth", map_location=self.device)
            )

    def hard_update_target_net(self):
        """Update target network to match main model weights"""
        if self._use_target_net:
            self._target_net.load_state_dict(self._model.state_dict())

    def train_agent(self, batch_size=32, num_games=1, reward_clip=False):
        """Train the Q-network on a batch of experiences
        
        Parameters
        ----------
        batch_size : int, optional
            Number of samples to train on
        num_games : int, optional
            Placeholder for compatibility
        reward_clip : bool, optional
            Whether to clip rewards to [-1, 1]
            
        Returns
        -------
        float
            Training loss
        """
        self._model.train()
        # Sample batch from replay buffer
        s, a, r, next_s, done, legal_moves = self._buffer.sample(batch_size)
        
        # Convert to PyTorch tensors
        s_tensor = self._prepare_input(s)
        a_tensor = torch.tensor(a, dtype=torch.long).to(self.device)
        r_tensor = torch.tensor(r, dtype=torch.float32).to(self.device)
        next_s_tensor = self._prepare_input(next_s)
        done_tensor = torch.tensor(done, dtype=torch.float32).to(self.device)
        legal_moves_tensor = torch.tensor(legal_moves, dtype=torch.float32).to(self.device)

        # Clip rewards if enabled
        if reward_clip:
            r_tensor = torch.sign(r_tensor)

        # Get current Q-values and select those for taken actions
        current_q = self._model(s_tensor)
        action_indices = torch.argmax(a_tensor, dim=1).unsqueeze(1)  # Convert one-hot to indices
        current_q_actions = current_q.gather(1, action_indices)

        # Get next Q-values from target network
        self._target_net.eval()
        with torch.no_grad():
            next_q = self._target_net(next_s_tensor)
            # Mask illegal moves for next state
            next_q = torch.where(legal_moves_tensor == 1, next_q, -torch.inf)
            max_next_q = torch.max(next_q, dim=1, keepdim=True)[0]
        self._target_net.train()

        # Calculate target Q-values
        target_q = r_tensor + (self._gamma * max_next_q * (1 - done_tensor))

        # Compute loss and optimize
        loss = mean_huber_loss(target_q, current_q_actions)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        return loss.item()