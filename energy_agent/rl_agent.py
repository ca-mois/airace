import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import logging
import os
from datetime import datetime

from .transition import Transition, TransitionBuffer
from .models import Actor
from .models import Critic
from .state_normalizer import StateNormalizer
import csv

def _serialize_array(value):
    """Chuyển mảng numpy hoặc list thành chuỗi gọn (1,2,3) để log CSV"""
    if isinstance(value, (list, np.ndarray)):
        return ",".join([f"{float(v):.4f}" for v in np.ravel(value)])
    return value


def log_metrics(step, episode, actual_reward, metrics, state=None, action=None, log_file="logs/metrics_log.csv"):
    """
    Log RL training and network KPI metrics per step.
    
    Args:
        step (int): Current simulation/training step.
        episode (int): Current episode number.
        actual_reward (float): Reward at this step.
        metrics (dict): KPI metrics to log (e.g. drop_rate, latency, etc.).
        state (array): Current state vector.
        action (array): Action taken.
        log_file (str): Path to CSV log file.
    """
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    METRIC_NAMES = [
        "current_energy",
        "currentconnected_ues",
        "currentdrop_rate",
        "currentlatency",

        "energy_change",
        "drop_penalty",
        "latency_penalty",
        
        "reward"
    ]
    
    file_exists = os.path.isfile(log_file)
    if not file_exists:
        with open(log_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            header = [
                
                "episode",
                "step",
                "actual_reward",
                "state",
                "action"
            ] + METRIC_NAMES
            writer.writerow(header)

    # Convert arrays to strings
    state_str = _serialize_array(state)
    action_str = _serialize_array(action)
    

    with open(log_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        row = [
           
            episode,
            step,
            float(actual_reward),
            state_str,
            action_str
        ] + [metrics.get(k, None) for k in METRIC_NAMES]
        writer.writerow(row)

class RLAgent:
    def __init__(self, n_cells, n_ues, max_time, log_file='rl_agent.log', use_gpu=False):
        """
        Initialize PPO agent for 5G energy saving
        
        Args:
            n_cells (int): Number of cells to control
            n_ues (int): Number of UEs in network
            max_time (int): Maximum simulation time steps
            log_file (str): Path to log file
            use_gpu (bool): Whether to use GPU acceleration
        """
        print("Initializing RL Agent")
        self.n_cells = n_cells
        self.n_ues = n_ues
        self.max_time = max_time
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        
        # State dimensions: 17 simulation features + 14 network features + (n_cells * 12) cell features
        self.state_dim = 17 + 14 + (n_cells * 12)
        self.action_dim = n_cells  # Power ratio for each cell
        
        # Normalization parameters - learned from data
        self.state_normalizer = StateNormalizer(self.state_dim, n_cells=n_cells)
        
        self.actor = Actor(self.state_dim, self.action_dim, hidden_dim=256).to(self.device)
        self.critic = Critic(self.state_dim, hidden_dim=256).to(self.device)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)
        
        # PPO hyperparameters
        self.gamma = 0.99  # Discount factor
        self.lambda_gae = 0.95  # GAE parameter
        self.clip_epsilon = 0.2  # PPO clipping parameter
        self.ppo_epochs = 10  # Number of PPO update epochs
        self.batch_size = 64
        self.buffer_size = 2048
        
        # Experience buffer
        self.buffer = TransitionBuffer(self.buffer_size)
        
        self.training_mode = True
        self.total_episodes = 0
        self.total_steps = 0
        self.episode_rewards = deque(maxlen=100)
        self.episode_steps = 0
        self.current_episode_reward = 0.0
        
        self.setup_logging(log_file)
        
        self.logger.info(f"PPO Agent initialized: {n_cells} cells, {n_ues} UEs")
        self.logger.info(f"State dim: {self.state_dim}, Action dim: {self.action_dim}")
        self.logger.info(f"Device: {self.device}")


        self.csv_dir = "logs"
        

    def normalize_state(self, state):
        return self.state_normalizer.normalize(state)
    
    def setup_logging(self, log_file):
        """Setup logging configuration"""
        self.logger = logging.getLogger('PPOAgent')
        self.logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def start_scenario(self):
        self.total_episodes += 1
        self.episode_steps = 0
        self.current_episode_reward = 0.0
        self.logger.info(f"Starting episode {self.total_episodes}")
       
    def end_scenario(self):

        self.episode_rewards.append(self.current_episode_reward)
        avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0.0
        
        self.logger.info(f"Episode {self.total_episodes} ended: "
                        f"Steps={self.episode_steps}, "
                        f"Reward={self.current_episode_reward:.2f}, "
                        f"Avg100={avg_reward:.2f}")
        
        # Train if buffer has enough experiences
        if self.training_mode and len(self.buffer) >= self.batch_size:
            self.train()
        self.save_model()

        print(f'❌ SAVEMODEL ❌')
    # NOT REMOVED FOR INTERACTING WITH SIMULATION (CAN BE MODIFIED)
    def get_action(self, state):
        """
        Get action from policy network
        
        Args:
            state: State vector from MATLAB interface
            
        Returns:
            action: Power ratios for each cell [0, 1]
        """
        state = self.normalize_state(np.array(state).flatten())  # make sure it's 1D
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_mean, action_logstd = self.actor(state_tensor)
            
            if self.training_mode:
                # Sample from policy during training
                action_std = torch.exp(action_logstd)
                dist = torch.distributions.Normal(action_mean, action_std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(-1)
            else:
                # Use mean during evaluation
                action = action_mean
                log_prob = torch.zeros(1).to(self.device)
        
        # Clamp actions to [0, 1]
        action = torch.clamp(action, 0.0, 1.0)
       
        #print("[DEBUG] Action after clamp:", action)

        # Store for experience replay
        self.last_state = state_tensor.cpu().numpy().flatten()
        self.last_action = action.cpu().numpy().flatten()
        self.last_log_prob = log_prob.cpu().numpy().flatten()
        return action.cpu().numpy().flatten()
    
    
    ## OPTIONAL: Modify reward calculation as needed
    # def calculate_reward(self, prev_state, action, current_state):
    #     """Calculate reward based on energy savings and KPI constraints"""
    #     if prev_state is None:
    #         return 0.0
    # 
    #     # Convert to numpy arrays for consistent indexing
    #     prev_state = np.array(prev_state).flatten()
    #     current_state = np.array(current_state).flatten()
    # 
    #     # Extract state components
    #     current_simulation_start = 0
    #     current_network_start = 17  # After simulation features
    # 
    #     # Current state metrics
    #     current_energy = current_state[current_network_start + 0]
    #     current_connected_ues = current_state[current_simulation_start + 5]
    #     current_drop_rate = current_state[current_simulation_start + 11]
    #     current_latency = current_state[current_simulation_start + 12]
    # 
    #     # Previous state metrics for comparison
    #     prev_energy = prev_state[current_network_start + 0]
    #     prev_connected_ues = prev_state[current_simulation_start + 5]
    #     prev_drop_rate = prev_state[current_simulation_start + 11]
    #     prev_latency = prev_state[current_simulation_start + 12]
    # 
    #     # Energy efficiency reward (positive for reduction)
    # 
    #     energy_change = prev_energy - current_energy
    #     energy_reward = energy_change * 0.1  # Reward energy savings
    # 
    #     # KPI maintenance penalties
    #     drop_penalty = max(0, current_drop_rate - 1.0) * -15  # Penalty above 5%
    #     latency_penalty = max(0, (current_latency - 80) / 10) * -5  # Penalty above 50ms
    # 
    #     # Connection stability bonus/penalty
    #     connection_change = current_connected_ues - prev_connected_ues
    #     connection_reward = connection_change * 0.5  # Small reward for maintaining connections
    # 
    #     # Performance improvement bonuses
    #     drop_improvement = (prev_drop_rate - current_drop_rate) * 2  # Reward drop rate reduction
    #     latency_improvement = (prev_latency - current_latency) * 0.1  # Reward latency reduction
    # 
    #     # Total reward
    #     reward = (energy_reward + drop_penalty + latency_penalty + 
    #             connection_reward + drop_improvement + latency_improvement)
    # 
    #     print(f"Reward components: {energy_reward:.2f}, Drop: {drop_penalty:.2f}, "
    #         f"Latency: {latency_penalty:.2f}, Connection: {connection_reward:.2f}")
    #     #print(f"Hearrrrrrrrrrrrrrrrrrrrr is Reward:{float(np.clip(reward, -100, 50))} ")
    #     # Log các thông số bạn quan tâm
    #     metrics = {
    # 
    #         "current_energy": current_energy,
    #         "currentconnected_ues": current_connected_ues,
    #         "currentdrop_rate": current_drop_rate,
    #         "currentlatency": current_latency,
    # 
    #         "energy_reward": energy_reward,
    #         "drop_penalty": drop_penalty,
    #         "latency_penalty": latency_penalty,
    #         "drop_improvement": drop_improvement,
    #         "latency_improvement": latency_improvement,
    #         "connection_reward": connection_reward,
    #         "reward": reward
    # 
    #     }
    # 
    #     # Gọi log
    #     log_metrics(
    #         step=getattr(self, "total_steps", 0),
    #         episode=getattr(self, "total_episodes", 0),
    #         actual_reward=float(np.clip(reward, -100, 50)),
    # 
    #         metrics=metrics,
    #         state=current_state,
    #         action=getattr(self, "last_action", None),
    #         log_file="logs/metrics_log.csv"
    #     )
    # 
    #     return float(np.clip(reward, -100, 50))
    #
        
    def calculate_reward(self, prev_state, action, current_state):
        """Calculate reward based on energy savings and KPI constraints"""
        if prev_state is None:
            return 0.0

        # Convert to numpy arrays for consistent indexing
        prev_state = np.array(prev_state).flatten()
        current_state = np.array(current_state).flatten()

        # Extract state components
        current_simulation_start = 0
        current_network_start = 17  # After simulation features

        # Current state metrics
        current_energy = current_state[current_network_start + 0]
        current_connected_ues = current_state[current_simulation_start + 22]
        current_drop_rate = current_state[current_simulation_start + 19]
        current_latency = current_state[current_simulation_start + 20]
        
                
        DROP_CALL_THRESHOLD = 1.0   
        LATENCY_THRESHOLD = 50.0
        
        PENALTY_WEIGHT_DROP_HARD = 10000.0  
        PENALTY_WEIGHT_LATENCY_HARD = 2000.0
        
        PENALTY_WEIGHT_DROP_SOFT = 50.0 
        PENALTY_WEIGHT_LATENCY_SOFT = 2.0
        
        DROP_CALL_WARNING = 0.9 
        LATENCY_WARNING = 45.0
        
        current_energy_af = - (current_energy / (10 * max(current_connected_ues, 40)))
        
        # Tính vi phạm "Cảnh báo" (chỉ trong khoảng [0.9, 1.0])
        drop_violation_soft = max(0, min(current_drop_rate, DROP_CALL_THRESHOLD) - DROP_CALL_WARNING)
        # Tính vi phạm "Cứng" (chỉ khi > 1.0)
        drop_violation_hard = max(0, current_drop_rate - DROP_CALL_THRESHOLD)    
        drop_penalty = (-PENALTY_WEIGHT_DROP_SOFT * drop_violation_soft) + (-PENALTY_WEIGHT_DROP_HARD * drop_violation_hard)

        # Tính vi phạm "Cảnh báo" (chỉ trong khoảng [45, 50])
        latency_violation_soft = max(0, min(current_latency, LATENCY_THRESHOLD) - LATENCY_WARNING)
        # Tính vi phạm "Cứng" (chỉ khi > 50)
        latency_violation_hard = max(0, current_latency - LATENCY_THRESHOLD)
    
        latency_penalty = (-PENALTY_WEIGHT_LATENCY_SOFT * latency_violation_soft) + \
                      (-PENALTY_WEIGHT_LATENCY_HARD * latency_violation_hard)

        # Xóa bỏ hằng số -100
        reward = current_energy_af + drop_penalty + latency_penalty
            

        print(f"Current_energy: {current_energy_af:.2f}, Current_drop_rate: {current_drop_rate:.2f}, "
            f"Current_latency: {current_latency:.2f}, Current_connected_ues: {current_connected_ues:.2f}")
        print(f"Reward components: {reward:.2f},Drop: {drop_penalty:.2f}, "
            f"Latency: {latency_penalty:.2f}")

        # Log các thông số bạn quan tâm
        metrics = {

            "current_energy": current_energy_af,
            "currentconnected_ues": current_connected_ues,
            "currentdrop_rate": current_drop_rate,
            "currentlatency": current_latency,  
            "drop_penalty": drop_penalty,
            "latency_penalty": latency_penalty,
            
            "reward": reward

        }

        # Gọi log
        log_metrics(
            step=getattr(self, "total_steps", 0),
            episode=getattr(self, "total_episodes", 0),
            actual_reward=float(np.clip(reward, -100, 50)),

            metrics=metrics,
            state=current_state,
            action=getattr(self, "last_action", None),
            log_file="logs/metrics_log_new.csv"
        )

        return float(np.clip(reward, -100, 50))

       
    
    # NOT REMOVED FOR INTERACTING WITH SIMULATION (CAN BE MODIFIED)
    def update(self, state, action, next_state, done):
        """
        Update agent with experience
        
        Args:
            state: Previous state
            action: Action taken
            next_state: Next state
            done: Whether episode is done
        """
        if not self.training_mode:
            return
        
        # Calculate actual reward using state as prev_state and next_state as current
        actual_reward = self.calculate_reward(state, action, next_state)
        #print(f"Checkpointttttttttttttttttttt {actual_reward}")
        self.episode_steps += 1
        self.total_steps += 1
        self.current_episode_reward += actual_reward
        
        # Convert inputs to numpy if needed
        if hasattr(state, 'numpy'):
            state = state.numpy()
        if hasattr(action, 'numpy'):
            action = action.numpy()
        if hasattr(next_state, 'numpy'):
            next_state = next_state.numpy()
        
        # Ensure proper shapes
        state = self.normalize_state(np.array(state).flatten())
        action = np.array(action).flatten()
        next_state = self.normalize_state(np.array(next_state).flatten())
        
        # Get value estimates
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            value = self.critic(state_tensor).cpu().numpy().flatten()[0]
            next_value = self.critic(next_state_tensor).cpu().numpy().flatten()[0]
        
        # Create transition
        transition = Transition(
            state=state,
            action=action,
            reward=actual_reward,
            next_state=next_state,
            done=done,
            log_prob=getattr(self, 'last_log_prob', np.array([0.0]))[0],
            value=value
        )
        
        self.buffer.add(transition)
        
    def compute_gae(self, rewards, values, next_values, dones):
        """Compute Generalized Advantage Estimation"""
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value = next_values[t]
            else:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            advantages[t] = last_advantage = delta + self.gamma * self.lambda_gae * next_non_terminal * last_advantage
        
        returns = advantages + values
        return advantages, returns
    
    def train(self):
        """Train the PPO agent"""
        if len(self.buffer ) < self.batch_size:
            return
        
        # Get all transitions
        transitions = self.buffer.get_all()
        
        states = np.array([t.state for t in transitions])
        actions = np.array([t.action for t in transitions])
        rewards = np.array([t.reward for t in transitions])
        next_states = np.array([t.next_state for t in transitions])
        dones = np.array([t.done for t in transitions])
        old_log_probs = np.array([t.log_prob for t in transitions])
        values = np.array([t.value for t in transitions])
        
        # Compute next values
        next_states_tensor = torch.FloatTensor(next_states).to(self.device)
        with torch.no_grad():
            next_values = self.critic(next_states_tensor).cpu().numpy().flatten()
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(rewards, values, next_values, dones)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # PPO training loop
        for epoch in range(self.ppo_epochs):
            # Shuffle data
            indices = torch.randperm(len(states))
            
            for start_idx in range(0, len(states), self.batch_size):
                end_idx = min(start_idx + self.batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]
                
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                # Compute current policy
                action_mean, action_logstd = self.actor(batch_states)
                action_std = torch.exp(action_logstd)
                dist = torch.distributions.Normal(action_mean, action_std)
                new_log_probs = dist.log_prob(batch_actions).sum(-1)
                
                # Compute ratio
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # Compute surrogate losses
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Critic loss
                current_values = self.critic(batch_states).squeeze()
                critic_loss = nn.MSELoss()(current_values, batch_returns)
                
                # Update actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # Update critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
        
        # Clear buffer after training
        self.buffer.clear()
        
        self.logger.info(f"Training completed: Actor loss={actor_loss:.4f}, "
                        f"Critic loss={critic_loss:.4f}")
    
    def save_model(self, filepath=None):
        """Save model parameters"""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"ppo_model_{timestamp}.pth"
        
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps
        }
        
        torch.save(checkpoint, filepath)
        print(f'❌❌❌❌ Episode in save function: {self.total_episodes} ❌❌❌❌❌');
        self.logger.info(f"Model saved to {filepath}")
    
    # def load_model(self, filepath):
    #     """Load model parameters"""
    #     checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
    #     self.actor.load_state_dict(checkpoint['actor_state_dict'])
    #     self.critic.load_state_dict(checkpoint['critic_state_dict'])
    #     self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
    #     self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
    #     self.total_episodes = checkpoint.get('total_episodes', 0)
    #     self.total_steps = checkpoint.get('total_steps', 0)
        
    #     self.logger.info(f"Model loaded from {filepath}")
    #     print(f'❌❌❌❌❌❌❌❌❌❌❌❌')
    #     return self.total_episodes 
    def load_model(self, filepath):
        """Load model parameters with automatic partial load fallback"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        try:
            # Thử load full model trước
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
            print("Full model loaded successfully.")

        except RuntimeError as e:
            print("Shape mismatch detected — switching to partial fine-tune mode.")
            actor_dict = self.actor.state_dict()
            critic_dict = self.critic.state_dict()
            pretrained_actor = checkpoint['actor_state_dict']
            pretrained_critic = checkpoint['critic_state_dict']
            
            loaded_actor_layers = 0
            for k, v in pretrained_actor.items():
                if k in actor_dict and actor_dict[k].shape == v.shape:
                    actor_dict[k] = v
                    loaded_actor_layers += 1
            self.actor.load_state_dict(actor_dict, strict=False)
            print(f"Actor: loaded {loaded_actor_layers}/{len(actor_dict)} layers.")

            loaded_critic_layers = 0
            for k, v in pretrained_critic.items():
                if k in critic_dict and critic_dict[k].shape == v.shape:
                    critic_dict[k] = v
                    loaded_critic_layers += 1
            self.critic.load_state_dict(critic_dict, strict=False)
            print(f"Critic: loaded {loaded_critic_layers}/{len(critic_dict)} layers.")
            
            # Không load optimizer — reset với LR thấp hơn để fine-tune
            self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-5)
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-5)
            print("Partial model loaded for fine-tuning.")

        self.total_episodes = checkpoint.get('total_episodes', 0)
        self.total_steps = checkpoint.get('total_steps', 0)
        self.logger.info(f"Model loaded from {filepath}")
        return self.total_episodes

    def set_training_mode(self, training):
        """Set training mode"""
        self.training_mode = training
        self.actor.train(training)
        self.critic.train(training)
        self.logger.info(f"Training mode set to {training}")
    
    def get_stats(self):
        """Get training statistics"""
        print(">>> get_stats() called <<<") 
        avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0.0
        
        return {
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'avg_reward': avg_reward,
            'buffer_size': len(self.buffer),
            'training_mode': self.training_mode,
            'episode_steps': self.episode_steps,
            'current_episode_reward': self.current_episode_reward
        }
        