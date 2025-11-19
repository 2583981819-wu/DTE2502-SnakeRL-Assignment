"""Snake game environment with support for single/multi-game instances, 
frame history, and optimized rewards. Includes colorful visualization."""

import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import gridspec
import pickle


class Position:
    """Class representing 2D coordinates (row, column) on the game board"""
    def __init__(self, row=0, col=0):
        """Initialize position with optional row and column values"""
        self.row = row
        self.col = col

    def set_position(self, row=None, col=None):
        """Update position coordinates (None values are ignored)"""
        if row is not None:
            self.row = row
        if col is not None:
            self.col = col


class Snake:
    """Single-player Snake game environment with basic functionality"""
    def __init__(self, board_size=10, frames=2, start_length=5, seed=42,
                 max_time_limit=298, obstacles=False, version=''):
        """
        Initialize Snake environment parameters
        
        Parameters:
            board_size (int): Size of square game board (including borders)
            frames (int): Number of historical frames to maintain
            start_length (int): Initial length of the snake
            max_time_limit (int): Maximum steps per game (-1 = unlimited)
            obstacles (bool): Whether to include obstacles
            version (str): Model version for loading obstacle configurations
        """
        self._value = {
            'snake': 1,    # Body segments
            'board': 0,    # Empty space
            'food': 3,     # Food item
            'head': 2,     # Snake head
            'border': 4    # Borders/obstacles
        }
        self._actions = {-1: -1, 0: 0, 1: 1, 2: 2, 3: 3, 4: -1}  # Action mapping
        self._n_actions = 4  # Total possible actions (up, down, left, right)
        self._board_size = board_size
        self._n_frames = frames
        self._rewards = {
            'out': -5,      # Penalty for death
            'food': 20,     # Increased reward for eating food (guide priority)
            'time': 0,      # Base time reward
            'no_food': -0.1 # Penalty for timeout without progress
        }
        self._start_length = start_length
        self._max_time_limit = max_time_limit
        self._obstacles = obstacles
        self._version = version
        self._prev_food_dist = 0  # Previous distance to food (for progressive rewards)
        self._no_food_steps = 0   # Counter for consecutive steps without food


    def _get_static_board_template(self):
        """Create base board template with borders (and obstacles if enabled)"""
        if not self._obstacles:
            # Create basic board with borders
            self._static_board_template = self._value['board'] * np.ones(
                (self._board_size, self._board_size), dtype=np.uint8
            )
            # Set border values
            self._static_board_template[:, 0] = self._value['border']
            self._static_board_template[:, self._board_size-1] = self._value['border']
            self._static_board_template[0, :] = self._value['border']
            self._static_board_template[self._board_size-1, :] = self._value['border']
        else:
            # Load obstacle boards from pre-saved file
            with open(f'models/{self._version}/obstacles_board', 'rb') as f:
                self._static_board_template = pickle.load(f)
            
            # Randomly select one obstacle configuration
            self._static_board_template = self._static_board_template[
                np.random.choice(self._static_board_template.shape[0], 1), :, :
            ]
            self._static_board_template = self._static_board_template.reshape(
                (self._board_size, -1)
            )
            self._static_board_template *= self._value['border']


    def reset(self):
        """Reset environment to initial state and return starting observation"""
        self._get_static_board_template()
        board = self._static_board_template.copy()
        
        # Initialize snake body
        self._snake = deque()
        self._snake_length = self._start_length
        self._count_food = 0
        self._no_food_steps = 0  # Reset no-food counter
        self._max_no_food_steps = 20 + self._snake_length  # Dynamic penalty threshold
        
        # Place initial snake in middle of board
        for i in range(1, self._snake_length + 1):
            board[self._board_size//2, i] = self._value['snake']
            self._snake.append(Position(self._board_size//2, i))
        
        # Set initial head position
        self._snake_head = Position(self._board_size//2, i)
        board[self._snake_head.row, self._snake_head.col] = self._value['head']
        
        # Initialize frame history
        self._board = deque(maxlen=self._n_frames)
        for _ in range(self._n_frames):
            self._board.append(board.copy())
        
        # Spawn initial food and calculate distance
        self._get_food()
        head = self._snake_head
        food = self._food
        self._prev_food_dist = abs(head.row - food.row) + abs(head.col - food.col)
        
        # Reset game state variables
        self._snake_direction = 0  # Initial direction: right
        self._time = 0
        return self._queue_to_board()


    def _get_state_features(self):
        """Generate all state features (ensure dimension alignment)"""
        # Food direction features (4 dimensions)
        dirs = np.zeros((self._board_size, self._board_size, 4), dtype=np.uint8)
        if self._food.row < self._snake_head.row:
            dirs[:, :, 0] = 1  # Food above (marked across entire board)
        if self._food.row > self._snake_head.row:
            dirs[:, :, 1] = 1  # Food below
        if self._food.col < self._snake_head.col:
            dirs[:, :, 2] = 1  # Food to the left
        if self._food.col > self._snake_head.col:
            dirs[:, :, 3] = 1  # Food to the right
        
        # Length feature (1 dimension, normalized)
        length_feat = np.full((self._board_size, self._board_size, 1), 
                             self._snake_length / 100)
        return dirs, length_feat


    def _queue_to_board(self):
        """Convert frame queue to 3D numpy array (board x board x [frames+features])"""
        board_frames = np.dstack([x for x in self._board]).copy()  # (10,10,2)
        food_dir_feat, length_feat = self._get_state_features()   # (10,10,4) and (10,10,1)
        return np.concatenate([board_frames, food_dir_feat, length_feat], axis=2)  # Total dimensions (10,10,7)


    def _get_food(self):
        """Spawn food at random valid position (empty board cell)"""
        # Randomize row order to avoid bias
        ord_x = list(range(1, self._board_size - 1))  # Avoid border rows
        np.random.shuffle(ord_x)
        
        # Find valid food position
        found = False
        for x in ord_x:
            # Get valid columns in current row
            food_y = [i for i in range(1, self._board_size - 1)
                      if self._board[0][x, i] == self._value['board']]
            
            if len(food_y) > 0:
                # Select random valid column
                food_y = np.random.choice(food_y)
                self._food = Position(x, food_y)
                self._put_food()
                found = True
                break


    def print_game(self):
        """Render colorful game visualization with matplotlib"""
        # Create figure with game area and info bar
        fig = plt.figure(figsize=(6, 7))
        gs = gridspec.GridSpec(2, 1, height_ratios=[9, 1])
        ax = fig.add_subplot(gs[0])
        ax_info = fig.add_subplot(gs[1])

        # Configure game board display
        ax.set_xlim(0, self._board_size)
        ax.set_ylim(0, self._board_size)
        ax.set_aspect('equal')
        ax.axis('off')

        # Draw grid lines
        for i in range(self._board_size + 1):
            ax.plot([i, i], [0, self._board_size], 'gray', linewidth=0.5)
            ax.plot([0, self._board_size], [i, i], 'gray', linewidth=0.5)

        # Draw obstacles (if enabled)
        if self._obstacles:
            for (x, y) in np.argwhere(self._static_board_template == self._value['border']):
                rect = patches.Rectangle(
                    (y, x), 1, 1,
                    facecolor='black',
                    edgecolor='gray',
                    linewidth=0.5
                )
                ax.add_patch(rect)

        # Draw snake body (green segments)
        for pos in self._snake[1:]:  # Skip head
            rect = patches.Rectangle(
                (pos.col, pos.row), 1, 1,
                facecolor='#4CAF50',
                edgecolor='darkgreen',
                linewidth=1
            )
            ax.add_patch(rect)

        # Draw snake head (red)
        rect = patches.Rectangle(
            (self._snake_head.col, self._snake_head.row), 1, 1,
            facecolor='#F44336',
            edgecolor='darkred',
            linewidth=1
        )
        ax.add_patch(rect)

        # Draw food (yellow)
        rect = patches.Rectangle(
            (self._food.col, self._food.row), 1, 1,
            facecolor='#FFEB3B',
            edgecolor='orange',
            linewidth=1
        )
        ax.add_patch(rect)

        # Draw info bar
        ax_info.axis('off')
        ax_info.text(
            0.5, 0.5,
            f"Score: {self._count_food} | Length: {self._snake_length} | Steps: {self._time}",
            ha='center', va='center',
            fontsize=12, fontweight='bold'
        )

        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)  # Short pause for visualization
        plt.close()


    def get_board_size(self):
        """Return size of game board"""
        return self._board_size


    def get_n_frames(self):
        """Return number of frames in state history"""
        return self._n_frames


    def get_values(self):
        """Return dictionary mapping game elements to numerical values"""
        return self._value.copy()


    def get_num_actions(self):
        """Return total number of possible actions"""
        return self._n_actions


    def _action_map(self, action):
        """Map input action to internal action representation"""
        return self._actions[action]


    def _get_snake_tail(self):
        """Return position of snake's tail (first element in deque)"""
        return self._snake[0]


    def _put_food(self):
        """Update latest frame with current food position"""
        self._board[0][self._food.row, self._food.col] = self._value['food']


    def _get_new_direction(self, action, current_direction):
        """
        Calculate new direction based on action and current direction
        
        Prevents 180-degree turns (e.g., can't go left if currently moving right)
        """
        mapped_action = self._action_map(action)
        if mapped_action == -1:
            return current_direction
        elif abs(mapped_action - current_direction) == 2:
            return current_direction  # Block 180-degree turns
        else:
            return mapped_action


    def _get_new_head(self, action, current_direction):
        """Calculate new head position based on action and current direction"""
        new_dir = self._get_new_direction(action, current_direction)
        
        # Direction mappings: 0=right, 1=down, 2=left, 3=up
        if new_dir == 0:
            del_x, del_y = 1, 0    # Right
        elif new_dir == 1:
            del_x, del_y = 0, 1    # Down
        elif new_dir == 2:
            del_x, del_y = -1, 0   # Left
        else:  # new_dir == 3
            del_x, del_y = 0, -1   # Up
            
        return Position(
            self._snake_head.row - del_y,
            self._snake_head.col + del_x
        )


    def step(self, action):
        """
        Execute one action step in the environment
        
        Parameters:
            action: Action to take (0-3 corresponding to directions)
            
        Returns:
            next_state: New environment state
            reward: Reward for this step
            done: Whether episode has ended (1=terminated)
            info: Dictionary with additional game information
            next_legal_moves: Mask of valid next actions
        """
        reward, done = 0, 0

        # Convert numpy action to integer if needed
        if isinstance(action, np.ndarray):
            action = int(action[0])

        # Check termination conditions and calculate rewards
        reward, done, can_eat_food, termination_reason = self._check_if_done(action)
        
        if done == 0:
            # Move snake if game continues
            self._move_snake(action, can_eat_food)
            self._snake_direction = self._get_new_direction(action, self._snake_direction)
            
            if can_eat_food:
                # Spawn new food if current food was eaten
                self._get_food()
                # Update food distance after spawning new food
                head = self._snake_head
                food = self._food
                self._prev_food_dist = abs(head.row - food.row) + abs(head.col - food.col)
                # Update dynamic penalty threshold
                self._max_no_food_steps = 20 + self._snake_length

        # Update game time
        self._time += 1
        
        # Prepare info dictionary
        info = {
            'time': self._time,
            'food': self._count_food,
            'termination_reason': termination_reason,
            'length': self._snake_length
        }

        # Get valid next moves
        next_legal_moves = self.get_legal_moves().copy()

        return self._queue_to_board(), reward, done, info, next_legal_moves


    def get_legal_moves(self):
        """Return mask of valid moves (prevents 180-degree turns)"""
        valid_moves = np.ones((1, self._n_actions), dtype=np.uint8)
        # Block opposite direction of current movement
        valid_moves[0, (self._snake_direction - 2) % 4] = 0
        return valid_moves


    def _get_food_reward(self):
        """Return reward for eating food"""
        return self._rewards['food']


    def _get_death_reward(self):
        """Return penalty for death (collision)"""
        return self._rewards['out']


    def _check_if_done(self, action):
        """
        Check if game should terminate and calculate rewards
        
        Evaluates: wall collisions, self-collisions, food consumption,
        time limits, and board completion
        """
        reward = self._rewards['time']
        done = 0
        can_eat_food = 0
        termination_reason = ''
        
        new_head = self._get_new_head(action, self._snake_direction)
        
        # Update no-food step counter
        self._no_food_steps += 1
        if can_eat_food:
            self._no_food_steps = 0  # Reset if food is eaten
        else:
            # Dynamic penalty for consecutive steps without food
            if self._no_food_steps > self._max_no_food_steps:
                reward -= 0.5  # Increase penalty per extra step
        
        # 1. Check if board is completely filled (win condition)
        if (self._board[0] == self._value['board']).sum() == 0 and \
           (self._board[0] == self._value['food']).sum() == 0:
            done = 1
            reward += self._get_food_reward()
            termination_reason = 'game_end'
            
        # 2. Check wall collision
        elif self._board[0][new_head.row, new_head.col] == self._value['border']:
            done = 1
            reward = self._get_death_reward()
            termination_reason = 'collision_wall'
            
        # 3. Check self collision (excluding tail which will move)
        elif self._board[0][new_head.row, new_head.col] == self._value['snake']:
            snake_tail = self._get_snake_tail()
            if not (new_head.row == snake_tail.row and new_head.col == snake_tail.col):
                done = 1
                reward = self._get_death_reward()
                termination_reason = 'collision_self'
                
        # 4. Check if food was eaten
        elif self._board[0][new_head.row, new_head.col] == self._value['food']:
            done = 0
            reward += self._get_food_reward()
            can_eat_food = 1
            self._count_food += 1
            self._no_food_steps = 0  # Reset counter after eating food
            
        # 5. Check time limit
        elif self._time >= self._max_time_limit and self._max_time_limit != -1:
            done = 1
            if self._snake_length == self._start_length:
                termination_reason = 'time_up_no_food'
                reward += self._rewards['no_food']
            else:
                termination_reason = 'time_up'
                
        # 6. Reward for moving toward/away from food (progressive reward)
        else:
            current_dist = abs(new_head.row - self._food.row) + abs(new_head.col - self._food.col)
            if current_dist < self._prev_food_dist:
                reward += 0.8  # Positive reward for approaching food
            elif current_dist > self._prev_food_dist:
                reward -= 0.4  # Penalty for moving away
            self._prev_food_dist = current_dist  # Update distance history

        # 7. Reward for staying away from borders/obstacles
        is_near_border = (new_head.row in [1, self._board_size-2]) or (new_head.col in [1, self._board_size-2])
        if not is_near_border:
            reward += 0.2  # Reward for staying away from danger

        return reward, done, can_eat_food, termination_reason


    def _move_snake(self, action, can_eat_food):
        """
        Update snake position based on action
        
        Parameters:
            action: Action taken
            can_eat_food: Whether food was eaten (triggers growth)
        """
        new_head = self._get_new_head(action, self._snake_direction)
        new_board = self._board[0].copy()
        
        # Update previous head position to body
        new_board[self._snake_head.row, self._snake_head.col] = self._value['snake']
        
        # Add new head to snake
        self._snake.append(new_head)
        self._snake_head = new_head
        
        if can_eat_food:
            # Grow snake if food was eaten (don't remove tail)
            self._snake_length += 1
        else:
            # Remove tail if no food eaten
            delete_pos = self._snake.popleft()
            new_board[delete_pos.row, delete_pos.col] = self._value['board']
            
        # Mark new head position
        new_board[new_head.row, new_head.col] = self._value['head']
        
        # Add new frame to history
        self._board.appendleft(new_board.copy())


class SnakeNumpy:
    """Multi-game Snake environment optimized with numpy for parallel training"""
    def __init__(self, board_size=10, frames=2, games=10, start_length=2, seed=42,
                 max_time_limit=298, frame_mode=False, obstacles=False, version=''):
        """
        Initialize multi-game Snake environment
        
        Parameters:
            board_size (int): Size of square game board
            frames (int): Number of historical frames to maintain
            games (int): Number of parallel games
            max_time_limit (int): Maximum steps per game
            frame_mode (bool): Whether to auto-reset completed games
            obstacles (bool): Whether to include obstacles
            version (str): Model version for obstacle configurations
        """
        self._value = {
            'snake': 1,
            'board': 0,
            'food': 3,
            'head': 2,
            'border': 4
        }
        self._actions = {-1: -1, 0: 0, 1: 1, 2: 2, 3: 3, 4: -1}
        self._n_actions = 4
        self._board_size = board_size
        self._n_frames = frames
        self._n_games = games
        self._rewards = {
            'out': -5,
            'food': 20,     # Increased reward for food (guide priority)
            'time': 0,
            'no_food': -0.1
        }
        self._start_length = start_length
        self._max_time_limit = max_time_limit
        self._board = deque(maxlen=self._n_frames)
        
        # Convolution kernels for direction movements
        self._action_conv = np.zeros((3, 3, self._n_actions), dtype=np.uint8)
        self._action_conv[1, 0, 0] = 1  # Right
        self._action_conv[2, 1, 1] = 1  # Down
        self._action_conv[1, 2, 2] = 1  # Left
        self._action_conv[0, 1, 3] = 1  # Up
        
        # Termination reason codes
        self._termination_reason_dict = {
            'game_end': 1,
            'collision_wall': 2,
            'collision_self': 3,
            'time_up': 4,
            'time_up_no_food': 5
        }
        
        self._frame_mode = frame_mode
        self._obstacles = obstacles
        self._version = version
        self._prev_food_dist = np.zeros(self._n_games)  # Food distance tracking
        self._no_food_steps = np.zeros(self._n_games, dtype=np.int16)  # No-food counter per game
        self._max_no_food_steps = 20 + self._start_length * np.ones(self._n_games, dtype=np.int16)  # Dynamic threshold


    def _get_state_features(self):
        """Generate all state features (parallel for multiple games)"""
        n_games = self._n_games
        board_size = self._board_size
        
        # Food direction features (4 dimensions)
        dirs = np.zeros((n_games, board_size, board_size, 4), dtype=np.uint8)
        head_pos = np.argwhere(self._head == 1)[:, 1:]  # (game_idx, row, col)
        food_pos = np.argwhere(self._food == 1)[:, 1:]
        
        # Mark directions for each game individually
        for i in range(n_games):
            if head_pos[i, 0] > food_pos[i, 0]:
                dirs[i, :, :, 0] = 1  # Above
            if head_pos[i, 0] < food_pos[i, 0]:
                dirs[i, :, :, 1] = 1  # Below
            if head_pos[i, 1] > food_pos[i, 1]:
                dirs[i, :, :, 2] = 1  # Left
            if head_pos[i, 1] < food_pos[i, 1]:
                dirs[i, :, :, 3] = 1  # Right
        
        # Length feature (1 dimension, normalized)
        length_feat = np.full((n_games, board_size, board_size, 1),
                             self._snake_length.reshape(-1, 1, 1, 1)/100)
        return dirs, length_feat


    def _queue_to_board(self):
        """Convert frame queue to 4D numpy array (games x board x board x [frames+features])"""
        board_frames = np.stack([x for x in self._board], axis=3).copy()  # (512,10,10,2)
        food_dir_feat, length_feat = self._get_state_features()           # (512,10,10,4) and (512,10,10,1)
        return np.concatenate([board_frames, food_dir_feat, length_feat], axis=3)  # Total dimensions (512,10,10,7)


    def _random_seq(self):
        """Generate random sequences for food placement across games"""
        seq = np.arange(1, 1 + self._board_size**2, dtype=np.uint16)
        self._seq = np.zeros((self._n_games, self._board_size, self._board_size))
        for i in range(self._n_games):
            np.random.shuffle(seq)
            self._seq[i] = seq.copy().reshape((1, self._board_size, self._board_size))


    def _random_snake(self):
        """Generate possible initial snake configurations for random spawning"""
        strides = self._board_size - 2 - self._start_length + 1
        total_boards = strides * (self._board_size - 2) * 4  # 4 directions
        
        # Initialize storage for snake configurations
        self._body_random = np.zeros(
            (total_boards, self._board_size, self._board_size), 
            dtype=np.uint16
        )
        self._head_random = self._body_random.copy()
        self._direction_random = np.zeros((total_boards,), dtype=np.uint8)
        
        # Generate right-facing snakes
        for i in range(strides):
            idx1 = np.arange(
                0 + i * (self._board_size - 2),
                0 + (i + 1) * (self._board_size - 2),
                dtype=np.uint8
            )
            idx2 = np.arange(1, self._board_size - 1, dtype=np.uint8)
            self._body_random[idx1, idx2, i+1:i+1+self._start_length-1] = \
                (np.arange(self._start_length - 1, dtype=np.uint16) + 1)
            self._head_random[idx1, idx2, i+1+self._start_length-1] = 1
        
        # Generate left-facing snakes (mirror of right-facing)
        idx1 = np.arange(total_boards//4, (total_boards//4)*2)
        idx2 = np.arange(total_boards//4)
        self._body_random[idx1, :, ::-1] = self._body_random[idx2, :, :].copy()
        self._head_random[idx1, :, ::-1] = self._head_random[idx2, :, :].copy()
        self._direction_random[idx1] = 2
        
        # Generate down-facing snakes (transposed)
        idx1 = np.arange(total_boards//4, (total_boards//4)*2)
        for i in idx1:
            self._body_random[i + (total_boards//4), :, :] = \
                self._body_random[i, ::-1, :].copy().T
            self._head_random[i + (total_boards//4), :, :] = \
                self._head_random[i, ::-1, :].copy().T
        self._direction_random[idx1 + (total_boards//4)] = 3
        
        # Generate up-facing snakes (mirror of down-facing)
        idx1 = np.arange((total_boards//4)*3, (total_boards//4)*4)
        idx2 = np.arange((total_boards//4)*2, (total_boards//4)*3)
        self._body_random[idx1, ::-1, :] = self._body_random[idx2, :, :].copy()
        self._head_random[idx1, ::-1, :] = self._head_random[idx2, :, :].copy()
        self._direction_random[idx1] = 1


    def _random_board(self):
        """Generate board templates with borders/obstacles"""
        if not self._obstacles:
            # Create basic bordered boards
            self._border_random = self._value['board'] * np.ones(
                (self._board_size - 2, self._board_size - 2),
                dtype=np.uint8
            )
            self._border_random = np.pad(
                self._border_random, 1, 
                mode='constant', 
                constant_values=self._value['border']
            ).reshape(1, self._board_size, self._board_size)
            self._border_random = np.zeros(
                (self._n_games, self._board_size, self._board_size)
            ) + self._border_random
        else:
            # Load obstacle boards from file
            with open(f'models/{self._version}/obstacles_board', 'rb') as f:
                self._border_random = pickle.load(f)
            self._border_random *= self._value['border']


    def _calculate_board_wo_food(self):
        """Calculate board state without food"""
        return self._border + \
               (self._body > 0) * self._value['snake'] + \
               self._head * self._value['head']


    def _calculate_board(self):
        """Calculate complete board state with food"""
        return self._calculate_board_wo_food() + self._food * self._value['food']


    def _weighted_sum(self, w, x1, x2):
        """Calculate weighted sum of two arrays (for partial updates)"""
        w = w.reshape(-1, 1, 1)
        return (w * x1 + (1 - w) * x2).copy()


    def _set_first_frame(self):
        """Update latest frame with current game state"""
        board = self._calculate_board()
        self._board[0] = self._weighted_sum((1 - self._done), board, self._board[0])


    def _reset_frames(self, f):
        """Reset frame history for completed games"""
        board = self._calculate_board_wo_food()
        for i in range(1, len(self._board)):
            self._board[i][f] = board[f]


    def print_game(self):
        """Render colorful visualization for first game in multi-game setup"""
        if self._n_games > 1:
            print("Note: print_game only supports single-game visualization")
            return
        
        board = self._queue_to_board()[0]
        fig = plt.figure(figsize=(6, 7))
        gs = gridspec.GridSpec(2, 1, height_ratios=[9, 1])
        ax = fig.add_subplot(gs[0])
        ax_info = fig.add_subplot(gs[1])

        # Configure game board
        ax.set_xlim(0, self._board_size)
        ax.set_ylim(0, self._board_size)
        ax.set_aspect('equal')
        ax.axis('off')

        # Draw grid lines
        for i in range(self._board_size + 1):
            ax.plot([i, i], [0, self._board_size], 'gray', linewidth=0.5)
            ax.plot([0, self._board_size], [i, i], 'gray', linewidth=0.5)

        # Draw obstacles
        if self._obstacles:
            for (x, y) in np.argwhere(self._border[0] == self._value['border']):
                rect = patches.Rectangle(
                    (y, x), 1, 1,
                    facecolor='black',
                    edgecolor='gray',
                    linewidth=0.5
                )
                ax.add_patch(rect)

        # Draw snake body
        snake_body = np.argwhere(self._body[0] > 0)
        for (x, y) in snake_body:
            rect = patches.Rectangle(
                (y, x), 1, 1,
                facecolor='#4CAF50',
                edgecolor='darkgreen',
                linewidth=1
            )
            ax.add_patch(rect)

        # Draw snake head
        head_pos = np.argwhere(self._head[0] == 1)[0]
        rect = patches.Rectangle(
            (head_pos[1], head_pos[0]), 1, 1,
            facecolor='#F44336',
            edgecolor='darkred',
            linewidth=1
        )
        ax.add_patch(rect)

        # Draw food
        food_pos = np.argwhere(self._food[0] == 1)[0]
        rect = patches.Rectangle(
            (food_pos[1], food_pos[0]), 1, 1,
            facecolor='#FFEB3B',
            edgecolor='orange',
            linewidth=1
        )
        ax.add_patch(rect)

        # Draw info bar
        ax_info.axis('off')
        ax_info.text(
            0.5, 0.5,
            f"Score: {self._count_food[0]} | Length: {self._snake_length[0]} | Steps: {self._time[0]}",
            ha='center', va='center',
            fontsize=12, fontweight='bold'
        )

        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
        plt.close()


    def get_board_size(self):
        """Return board size"""
        return self._board_size


    def get_n_frames(self):
        """Return number of frames in history"""
        return self._n_frames


    def get_head_value(self):
        """Return numerical value of snake head"""
        return self._value['head']


    def get_values(self):
        """Return dictionary of element values"""
        return self._value.copy()


    def get_legal_moves(self):
        """Return mask of valid moves for all games"""
        valid_moves = np.ones((self._n_games, self._n_actions), dtype=np.uint8)
        valid_moves[np.arange(self._n_games), (self._snake_direction - 2) % 4] = 0
        return valid_moves.copy()


    def reset(self, stateful=False):
        """
        Reset environment to initial state
        
        Parameters:
            stateful (bool): Maintain current state if True
            
        Returns:
            Initial game state
        """
        if stateful and len(self._board) > 0:
            return self._queue_to_board()
            
        self._random_seq()
        self._random_snake()
        self._random_board()
        
        # Select random border configurations
        random_indices = np.random.choice(self._border_random.shape[0], self._n_games)
        self._border = self._border_random[random_indices].copy()
        
        # Initialize food array
        self._food = np.zeros(
            (self._n_games, self._board_size, self._board_size), 
            dtype=np.uint8
        )
        
        # Select random snake configurations
        if not self._obstacles:
            random_indices = np.random.choice(self._body_random.shape[0], self._n_games)
        else:
            random_indices = np.zeros((self._n_games,), dtype=np.int16)
            for i in range(self._n_games):
                # Ensure snake doesn't spawn on obstacles
                valid_masks = ((self._body_random + self._head_random) * self._border[i]).sum(axis=(1,2)) == 0
                valid_masks = valid_masks / valid_masks.sum()
                random_indices[i] = int(np.random.choice(
                    np.arange(self._body_random.shape[0]), 1, p=valid_masks
                ))
        
        # Initialize snake components
        self._body = self._body_random[random_indices].copy()
        self._head = self._head_random[random_indices].copy()
        self._snake_direction = self._direction_random[random_indices].copy()
        
        # Initialize game state variables
        self._snake_length = self._start_length * np.ones((self._n_games), dtype=np.uint16)
        self._count_food = np.zeros((self._n_games), dtype=np.uint16)
        self._no_food_steps = np.zeros(self._n_games, dtype=np.int16)  # Reset no-food counters
        self._max_no_food_steps = 20 + self._start_length * np.ones(self._n_games, dtype=np.int16)  # Reset dynamic threshold
        
        # Initialize frame history
        board = self._calculate_board()
        for _ in range(self._n_frames):
            self._board.append(board.copy())
        
        # Spawn initial food
        self._get_food()
        
        # Calculate initial food distances
        head_pos = np.argwhere(self._head == 1)[:, :2]
        food_pos = np.argwhere(self._food == 1)[:, :2]
        self._prev_food_dist = np.abs(head_pos[:,0] - food_pos[:,0]) + \
                              np.abs(head_pos[:,1] - food_pos[:,1])
        
        # Reset game counters
        self._time = np.zeros((self._n_games), dtype=np.uint16)
        self._done = np.zeros((self._n_games,), dtype=np.uint8)
        self._cumul_rewards = np.zeros((self._n_games), dtype=np.float32)
        
        self._set_first_frame()
        return self._queue_to_board()


    def _soft_reset(self):
        """Reset only completed games (for frame-mode training)"""
        f = (self._done == 1)
        fsum = self._done.sum()
        if fsum == 0:
            return
            
        # Reset food for completed games
        self._food[f] = np.zeros(
            (fsum, self._board_size, self._board_size), 
            dtype=np.uint8
        )
        
        # Select new border configurations
        random_indices = np.random.choice(self._border_random.shape[0], fsum)
        self._border[f] = self._border_random[random_indices].copy()
        
        # Select new snake configurations
        if not self._obstacles:
            random_indices = np.random.choice(self._body_random.shape[0], fsum)
        else:
            random_indices = np.zeros((fsum,), dtype=np.int16)
            i = 0
            for i1 in range(self._done.shape[0]):
                if self._done[i1] == 1:
                    valid_masks = ((self._body_random + self._head_random) * self._border[i1]).sum(axis=(1,2)) == 0
                    valid_masks = valid_masks / valid_masks.sum()
                    random_indices[i] = int(np.random.choice(
                        np.arange(self._body_random.shape[0]), 1, p=valid_masks
                    ))
                    i += 1
        
        # Update snake components for reset games
        self._body[f] = self._body_random[random_indices].copy()
        self._head[f] = self._head_random[random_indices].copy()
        self._snake_direction[f] = self._direction_random[random_indices].copy()
        
        # Reset game variables
        self._snake_length[f] = self._start_length
        self._time[f] = 0
        self._done[f] = 0
        self._cumul_rewards[f] = np.zeros_like(self._cumul_rewards[f], dtype=np.float32)
        self._no_food_steps[f] = 0  # Reset no-food counter for reset games
        self._max_no_food_steps[f] = 20 + self._start_length  # Reset dynamic threshold
        
        # Spawn new food and calculate distances
        self._get_food()
        head_pos = np.argwhere(self._head[f] == 1)[:, :2]
        food_pos = np.argwhere(self._food[f] == 1)[:, :2]
        self._prev_food_dist[f] = np.abs(head_pos[:,0] - food_pos[:,0]) + \
                                 np.abs(head_pos[:,1] - food_pos[:,1])
        
        # Update frames
        self._set_first_frame()
        self._reset_frames(f)
        
        # Periodically regenerate random sequences
        if np.random.random() < 0.01:
            self._random_seq()


    def get_num_actions(self):
        """Return total number of actions"""
        return self._n_actions


    def _action_map(self, action):
        """Map input action to internal representation"""
        return self._actions[action]


    def _get_food(self):
        """Spawn food in valid positions across all games"""
        # Find valid positions (empty board cells)
        food_pos = ((self._border + self._body + self._head) == self._value['board']) * self._seq
        m = food_pos.max((1, 2)).reshape(self._n_games, 1, 1)
        food_pos = ((food_pos == m) & (food_pos > self._value['board']))
        
        # Update food positions
        self._food = self._weighted_sum(
            1 - self._food.max((1, 2)), 
            food_pos, 
            self._food
        ).astype(np.uint8)


    def _get_new_direction(self, action, current_direction):
        """Calculate new directions for all games (supports scalar/array inputs)"""
        # Convert scalar inputs to arrays for compatibility
        if not isinstance(action, np.ndarray):
            action = np.array([action])
        if not isinstance(current_direction, np.ndarray):
            current_direction = np.array([current_direction])
        
        new_dir = current_direction.copy()
        valid = (np.abs(action - current_direction) != 2) & (action != -1)
        new_dir[valid] = action[valid]
        
        # Return scalar if input was scalar (for single-game mode)
        if len(new_dir) == 1:
            return new_dir[0]
        return new_dir.copy()


    def _get_new_head(self, action, current_direction):
        """Calculate new head positions for all games using convolution (supports scalar/array inputs)"""
        # Convert scalar inputs to arrays for compatibility
        if not isinstance(action, np.ndarray):
            action = np.array([action])
        if not isinstance(current_direction, np.ndarray):
            current_direction = np.array([current_direction])
        
        action = self._get_new_direction(action, current_direction)
        
        # Create one-hot encoding of actions
        one_hot_action = np.zeros((self._n_games, 1, 1, self._n_actions), dtype=np.uint8)
        one_hot_action[np.arange(self._n_games), :, :, action] = 1
        
        # Create sliding window view for convolution
        hstr = self._head.strides
        new_head = np.lib.stride_tricks.as_strided(
            self._head,
            shape=(
                self._n_games,
                self._board_size - 3 + 1,
                self._board_size - 3 + 1,
                3, 3
            ),
            strides=(hstr[0], hstr[1], hstr[2], hstr[1], hstr[2]),
            writeable=False
        )
        
        # Apply direction convolutions and select action
        new_head = (np.tensordot(new_head, self._action_conv) * one_hot_action).sum(3)
        
        # Reshape to original head dimensions
        new_head1 = np.zeros(self._head.shape, dtype=np.uint8)
        new_head1[:, 1:self._board_size-1, 1:self._board_size-1] = new_head
        return new_head1.copy()


    def step(self, action):
        """
        Execute action across all games
        
        Parameters:
            action: Array of actions (one per game)
            
        Returns:
            next_state: New states for all games
            reward: Rewards for all games
            done: Termination status for all games
            info: Additional game information
            next_legal_moves: Valid next moves for all games
        """
        # Check termination conditions and calculate rewards
        reward, can_eat_food, termination_reason, new_head = self._check_if_done(action)
        
        # Update snake positions
        self._move_snake(action, can_eat_food, new_head)
        self._snake_direction = self._get_new_direction(action, self._snake_direction)
        
        # Update dynamic penalty threshold for games that ate food
        mask = (can_eat_food == 1)
        self._max_no_food_steps[mask] = 20 + self._snake_length[mask]
        
        # Update game counters
        self._time += (1 - self._done)
        self._cumul_rewards += reward
        
        # Prepare info dictionary
        info = {
            'time': self._time.copy(),
            'food': self._count_food.copy(),
            'termination_reason': termination_reason.copy(),
            'length': self._snake_length.copy(),
            'cumul_rewards': self._cumul_rewards.copy()
        }
        
        # Save done status before possible reset
        done_copy = self._done.copy()
        
        # Auto-reset completed games if in frame mode
        if self._frame_mode:
            self._soft_reset()
            
        # Get valid next moves
        next_legal_moves = self.get_legal_moves()
        
        return (
            self._queue_to_board(),
            reward.copy(),
            done_copy.copy(),
            info,
            next_legal_moves.copy()
        )


    def _get_food_reward(self, f):
        """Return food reward for specified games"""
        return self._rewards['food']


    def _get_death_reward(self, f):
        """Return death penalty for specified games"""
        return self._rewards['out']


    def _check_if_done(self, action):
        """Check termination conditions for all games"""
        reward = self._rewards['time'] * np.ones((self._n_games,), dtype=np.float32)
        can_eat_food = np.zeros((self._n_games,), dtype=np.uint8)
        termination_reason = np.zeros((self._n_games), dtype=np.uint8)
        done_copy = self._done.copy()
        new_head = self._get_new_head(action, self._snake_direction)
        
        # Update no-food step counters & apply dynamic penalty
        self._no_food_steps += 1
        self._no_food_steps[can_eat_food] = 0
        penalty_mask = (self._no_food_steps > self._max_no_food_steps)
        reward[penalty_mask] -= 0.5
        
        # 1. Board completely filled (win condition)
        f1 = (self._snake_length == (self._board_size - 2) **2)
        self._done[f1] = 1
        reward[f1] += self._get_food_reward(f1)
        termination_reason[f1] = 1
        
        # 2. Wall collision
        f2 = ((new_head.sum((1, 2)) == 0) | 
              ((new_head * self._border).sum((1, 2)) > 0))
        f = f2 & ~f1
        self._done[f] = 1
        reward[f] = self._get_death_reward(f)
        termination_reason[f] = 2
        
        # 3. Self collision (excluding tail)
        body_head_sum = (self._body * new_head).sum((1, 2))
        f3 = (body_head_sum > 0) & ~(body_head_sum == 1)
        f = f3 & ~f2 & ~f1
        self._done[f] = 1
        reward[f] = self._get_death_reward(f)
        termination_reason[f] = 3
        
        # 4. Food eaten
        f4 = ((self._food * new_head).sum((1, 2)) == 1)
        f = f4 & ~f3 & ~f2 & ~f1
        reward[f] += self._get_food_reward(f)
        can_eat_food[f] = 1
        self._count_food[f] += 1
        self._no_food_steps[f] = 0  # Reset counter after eating food
        
        # 5. Time limit exceeded
        if self._max_time_limit != -1:
            f5 = (self._time >= self._max_time_limit)
            f = f5 & ~f4 & ~f3 & ~f2 & ~f1
            self._done[f] = 1
            termination_reason[f] = 4
            
            # Penalty for no progress
            if self._rewards['no_food'] != 0:
                f6 = (self._snake_length == self._start_length)
                f = f6 & ~f5 & ~f4 & ~f3 & ~f2 & ~f1
                termination_reason[f] = 5
                reward[f] += self._rewards['no_food']
        
        # 6. Progressive reward for moving toward/away from food
        f_alive = ~(f1 | f2 | f3 | f5)
        if f_alive.any():
            # Calculate current distances
            head_pos = np.argwhere(new_head[f_alive] == 1)[:, 1:]
            food_pos = np.argwhere(self._food[f_alive] == 1)[:, 1:]
            current_dist = np.abs(head_pos[:,0] - food_pos[:,0]) + \
                          np.abs(head_pos[:,1] - food_pos[:,1])
            
            # Apply progressive rewards
            reward[f_alive] += np.where(
                current_dist < self._prev_food_dist[f_alive],
                0.8,  # Reward for approaching
                np.where(current_dist > self._prev_food_dist[f_alive], -0.4, 0)  # Penalty for moving away
            )
            
            # Update distance history
            self._prev_food_dist[f_alive] = current_dist
        
        # 7. Reward for staying away from borders/obstacles
        if f_alive.any():
            head_pos = np.argwhere(new_head[f_alive] == 1)[:, 1:]
            near_border = (head_pos[:,0] <= 1) | (head_pos[:,0] >= self._board_size-2) | \
                          (head_pos[:,1] <= 1) | (head_pos[:,1] >= self._board_size-2)
            reward[f_alive] += np.where(~near_border, 0.2, 0)  # Reward for staying safe

        # No reward for completed games
        reward[done_copy == 1] = 0
        
        return reward.copy(), can_eat_food.copy(), termination_reason.copy(), new_head.copy()


    def _move_snake(self, action, can_eat_food, new_head):
        """Update snake positions for all games"""
        # Prepare new body positions
        new_body = self._body.copy()
        body_max = self._body.max((1, 2))
        new_body[self._body > 0] -= 1
        
        # Update body based on whether food was eaten
        self._body = (self._done).reshape(-1, 1, 1) * self._body + \
                    ((1 - self._done) * can_eat_food).reshape(-1, 1, 1) * \
                    (self._body + (body_max + 1).reshape(-1, 1, 1) * self._head) + \
                    ((1 - self._done) * (1 - can_eat_food)).reshape(-1, 1, 1) * \
                    (new_body + body_max.reshape(-1, 1, 1) * self._head)
        
        # Update head positions
        self._head = self._weighted_sum(self._done, self._head, new_head)
        
        # Update food and snake length if food was eaten
        if can_eat_food.sum() > 0:
            self._snake_length[can_eat_food == 1] += 1
            self._count_food[can_eat_food == 1] += 1
            self._food = self._weighted_sum((1 - can_eat_food), self._food, 0)
            self._get_food()
            
            # Update food distances after new food spawn
            f = (can_eat_food == 1)
            head_pos = np.argwhere(self._head[f] == 1)[:, :2]
            food_pos = np.argwhere(self._food[f] == 1)[:, :2]
            self._prev_food_dist[f] = np.abs(head_pos[:,0] - food_pos[:,0]) + \
                                     np.abs(head_pos[:,1] - food_pos[:,1])
        
        # Update frame history
        self._board.appendleft(self._board[0].copy())
        self._set_first_frame()