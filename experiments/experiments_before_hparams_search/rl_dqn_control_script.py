"""
DQN for Traffic Signal Control using SUMO-RL and Stable-Baselines3
==================================================================

This script applies the Deep Q-Network (DQN) algorithm to train an intelligent traffic signal controller
in a simulated urban environment using the SUMO (Simulation of Urban MObility) simulator and the `sumo-rl` package.

What is DQN?
---------------
Deep Q-Network (DQN) is a value-based reinforcement learning algorithm that uses a neural network
to approximate the optimal action-value function Q(s, a). It is an extension of traditional Q-learning,
designed to work with high-dimensional or continuous state spaces.

Key components:
- **Q-Network**: estimates the Q-values for each action given a state.
- **Target Network**: a periodically updated copy of the Q-network for stable training.
- **Replay Buffer**: stores past experiences (s, a, r, s′, done) to sample from during training,
  improving data efficiency and breaking correlations in sequential data.
- **ε-Greedy Policy**: balances exploration and exploitation during action selection.

The agent improves by minimizing the Bellman error between the predicted Q-values and the target Q-values:
    target = r + γ * max_a′ Q_target(s′, a′)

Key characteristics:
- Off-policy: learns from past experiences rather than current policy rollouts.
- Works well with discrete action spaces (e.g., selecting traffic signal phases).
- Supports function approximation via deep neural networks.

🚦 Environment: SUMO-RL
-----------------------
The SUMO environment simulates traffic flow through an intersection, where the agent controls
the traffic light phases. The environment provides observations such as vehicle queues and
returns custom rewards that penalize increases in queue lengths.

Customizations in this script:
- **Custom reward function**: rewards the agent for reducing queue length.
- **Custom training callback**: logs episode rewards, losses, and exploration rates to
  Weights & Biases and a local CSV file.

Logging and Tracking
-----------------------
- Training metrics are logged to Weights & Biases (W&B) for experiment tracking.
- A local CSV file stores step-level reward, loss, and exploration rate for later analysis.
- TensorBoard logging is enabled for deeper inspection of model performance.

Usage
---------
Run this script to train the DQN agent for 200,000 timesteps on a single-intersection SUMO traffic scenario.
Hyperparameters such as learning rate, buffer size, and exploration schedule can be configured via the `wandb.init()` block.
"""


import numpy as np
import wandb
import csv
import os
from datetime import datetime
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
# from sumo_rl import SumoEnvironment

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sumo_rl.environment.env import SumoEnvironment

class CustomWandbCallback(BaseCallback):
    """
    Custom callback for logging metrics to Weights & Biases (wandb) and a CSV file during training with Stable-Baselines3.

    This callback logs episode rewards, losses, and exploration rates at specified intervals.

    Parameters
    ----------
    verbose : int, optional
        Verbosity level for the callback. Default is 0.
    log_freq : int, optional
        Frequency (in steps) at which training metrics are logged. Default is 40.

    Attributes
    ----------
    log_freq : int
        Step frequency at which metrics are logged.
    episode_rewards : list of float
        Stores total rewards per episode.
    episode_lengths : list of int
        Stores the lengths of each completed episode.
    current_episode_reward : float
        Running reward total for the current episode.
    current_episode_length : int
        Step count for the current episode.
    episode_count : int
        Number of episodes completed so far.
    losses : list of float
        List of recent loss values.
    exploration_rates : list of float
        List of recent exploration rate values.
    csv_file : str
        Path to the CSV log file.
    step_counter : int
        Global step counter used for logging.
    """
    def __init__(self, verbose=0, log_freq=40):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.episode_count = 0
        self.losses = []
        self.exploration_rates = []

        self.csv_file = "dqn_reward_log_200k_fifth_run.csv"
        self.step_counter = 0
        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "global_step", "episode", "reward", "loss", "exploration_rate"])

    def _on_training_start(self) -> None:
        """
        Called at the beginning of training. Logs initial configuration to wandb.
        """
        wandb.config.update({
            "total_timesteps": 1_000_000,
            "initial_exploration_rate": self.model.exploration_rate,
        }, allow_val_change=True)

    def _on_step(self) -> bool:
        """
        Called at every step during training.

        Returns
        -------
        bool
            Whether or not training should continue (always True).
        """
        reward = self.locals["rewards"][0]
        self.current_episode_reward += reward
        self.current_episode_length += 1
        self.step_counter += 1

        loss = self.locals.get("loss", None)
        if loss is not None:
            self.losses.append(loss)

        exploration_rate = self.model.exploration_rate
        self.exploration_rates.append(exploration_rate)

        timestamp = datetime.now().isoformat()
        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                self.step_counter,
                self.episode_count,
                reward,
                loss if loss is not None else "",
                exploration_rate
            ])

        if self.locals.get("dones", [False])[0]:
            self._log_episode()

        if self.n_calls % self.log_freq == 0:
            self._log_training_metrics()

        return True
    
    # Show obstacles in wandb
    def _on_rollout_end(self) -> None:
        env = self.model.get_env().envs[0].env  # Unwrap the Monitor
        if hasattr(env, "static_obs_count"):
            wandb.log({
                "obstacle/static_car_detections": env.static_obs_count,
                "obstacle/pedestrian_detections": env.pedestrian_count,
                "obstacle/drunken_detections": env.drunken_count
            }, step=self.num_timesteps)

    def _log_episode(self):
        """
        Logs episode-level statistics to wandb and resets episode trackers.
        """
        self.episode_rewards.append(self.current_episode_reward)
        self.episode_lengths.append(self.current_episode_length)
        wandb.log({
            "episode_reward": self.current_episode_reward,
            "episode_length": self.current_episode_length,
            "episode_count": self.episode_count,
            "global_step": self.num_timesteps,
        }, commit=False)
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.episode_count += 1

    def _log_training_metrics(self):
        """
        Logs recent training statistics to wandb.
        """
        if self.episode_rewards:
            wandb.log({
                "rollout/ep_rew_mean": np.mean(self.episode_rewards[-100:]),
                "rollout/ep_rew_max": np.max(self.episode_rewards[-100:]),
                "rollout/ep_len_mean": np.mean(self.episode_lengths[-100:]),
                "train/loss": np.mean(self.losses[-self.log_freq:]) if self.losses else 0,
                "exploration/rate": self.model.exploration_rate,
                "global_step": self.num_timesteps,
            })

def custom_reward_fn(traffic_signal):
    """
    Custom reward function that penalizes increases in queued vehicles.

    Parameters
    ----------
    traffic_signal : sumo_rl.environment.traffic_signal.TrafficSignal
        The traffic signal agent providing access to queue information.

    Returns
    -------
    float
        Negative of the change in queue length (penalizes increases, rewards decreases).
    """
    if not hasattr(traffic_signal, "prev_queue"):
        traffic_signal.prev_queue = 0

    current_queue = traffic_signal.get_total_queued()
    delta_queue = current_queue - traffic_signal.prev_queue
    traffic_signal.prev_queue = current_queue

    return -delta_queue

if __name__ == "__main__":
    wandb.init(
        project="sumo-rl-dqn-200k-fifth-run",
        config={
            "learning_rate": 0.0005,
            "exploration_initial_eps": 0.1,
            "exploration_final_eps": 0.01,
            "exploration_fraction": 0.2,
            "target_update_interval": 1000,
            "buffer_size": 100_000,
            "batch_size": 128,
        },
        name="dqn_200k_fifth_run",
        sync_tensorboard=True,
    )

    env = None
    try:
        env = SumoEnvironment(
            net_file="sumo_rl/nets/single-intersection/single-intersection.net.xml",
            route_file="sumo_rl/nets/single-intersection/single-intersection.rou.xml",
            out_csv_name="outputs/dqn_200k_fifth_run",
            max_depart_delay=500,
            time_to_teleport=150,
            waiting_time_memory=500,
            single_agent=True,
            use_gui=False,
            num_seconds=3600,
            delta_time=5,
            yellow_time=3,
            reward_fn=custom_reward_fn,
        )

        model = DQN(
            env=env,
            policy="MlpPolicy",
            train_freq=1,
            gradient_steps=1,
            learning_rate=wandb.config.learning_rate,
            exploration_initial_eps=wandb.config.exploration_initial_eps,
            exploration_final_eps=wandb.config.exploration_final_eps,
            exploration_fraction=wandb.config.exploration_fraction,
            target_update_interval=wandb.config.target_update_interval,
            buffer_size=wandb.config.buffer_size,
            batch_size=wandb.config.batch_size,
            verbose=1,
            tensorboard_log="logs/dqn_200k_fifth_run",
        )

        model.learn(
            total_timesteps=200_000,
            callback=CustomWandbCallback(log_freq=25),
            progress_bar=True,
            reset_num_timesteps=False,
        )

    except Exception as e:
        print(f"Training failed: {str(e)}")
        wandb.finish(exit_code=1)
        raise
    finally:
        if env is not None:
            env.close()
        wandb.finish()
