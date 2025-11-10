import optuna
from rl_agent import RLAgent
import numpy as np

def objective(trial):
    
    ator_lr = trial.suggest_loguniform("actor_lr", 1e-5, 1e-3)
    criric_lr = trial.suggest_loguniform("critic_lr", 1e-5, 1e - 3)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256, 512])
    gamma  = trial.susggest_uniform("gamma", 0.9, 0.99999)
    clip_epsilon = trial.suggest_uniform("clip_epsilon", 0.1, 0.3)
    lambda_gae = trial.suggest_uniform("lamda_gae", 0.9, 0.99999)

    agent = RLAgent(
        n_cells= 3,
        n_ues= 10,
        max_time=100,
        log_file=f"tune_trial_{trial.number}.log",
        use_gpu=False
    )
    
     # Gán hyperparameters
    agent.actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=actor_lr)
    agent.critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=critic_lr)
    agent.actor.hidden_dim = hidden_dim
    agent.gamma = gamma
    agent.clip_epsilon = clip_epsilon
    agent.lambda_gae = lambda_gae
    
    