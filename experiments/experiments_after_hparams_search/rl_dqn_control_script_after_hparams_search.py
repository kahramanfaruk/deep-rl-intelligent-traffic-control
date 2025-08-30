"""
Deep Q-Network (DQN) implementation for traffic signal control using SUMO-RL.

This script implements a DQN-based traffic signal controller with:
- Custom reward function
- WandB logging integration
- Early stopping callback
- Experiment configuration via YAML
"""

import numpy as np
import wandb
import csv
import os
import yaml
from datetime import datetime
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from sumo_rl import SumoEnvironment

# ======== Custom Classes ========

class CustomDQN(DQN):
    """Custom DQN implementation that exposes TD loss for monitoring.
    
    Extends stable_baselines3 DQN to track temporal difference (TD) errors
    during training.
    
    Parameters
    ----------
    gradient_steps : int
        Number of gradient steps to perform
    batch_size : int, optional
        Size of minibatch for each gradient step (default=64)
        
    Attributes
    ----------
    last_training_loss : ndarray or None
        The TD errors from the most recent training step
    """
    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """Perform a training step and store TD errors."""
        super().train(gradient_steps, batch_size)
        self.last_training_loss = getattr(self, "td_errors", None)

class CustomWandbCallback(BaseCallback):
    """Custom callback for logging DQN training metrics and traffic statistics.
    
    Parameters
    ----------
    csv_file : str
        Path to CSV file for storing logged data
    verbose : int, optional
        Verbosity level (default=0)
    log_freq : int, optional
        Frequency (in steps) for logging training metrics (default=40)
        
    Attributes
    ----------
    episode_rewards : list
        List of total rewards for completed episodes
    episode_lengths : list  
        List of lengths of completed episodes
    current_episode_reward : float
        Accumulated reward for current episode
    current_episode_length : int
        Steps in current episode
    episode_count : int
        Total completed episodes
    losses : list
        Training loss values
    exploration_rates : list
        Exploration rate values over time
    step_counter : int
        Total steps across all episodes
    episode_queues : list
        Average queue lengths per episode
    episode_waiting_times : list
        Average waiting times per episode
    """
    def __init__(self, csv_file, verbose=0, log_freq=40):
        super().__init__(verbose)
        self.csv_file = csv_file
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.episode_count = 0
        self.losses = []
        self.exploration_rates = []
        self.step_counter = 0
        self.episode_queues = []
        self.episode_waiting_times = []
        self.current_episode_queue = 0
        self.current_episode_waiting = 0

        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "global_step", "episode", "reward", "loss", 
                "exploration_rate", "queue_length", "waiting_time"
            ])

    def _on_training_start(self) -> None:
        """Initialize WandB configuration at training start."""
        wandb.config.update({
            "total_timesteps": 200_000,
            "initial_exploration_rate": self.model.exploration_rate,
        }, allow_val_change=True)

    def _on_step(self) -> bool:
        """Log metrics at each environment step.
        
        Returns
        -------
        bool
            True to continue training, False would stop training
        """
        reward = self.locals["rewards"][0]
        self.current_episode_reward += reward
        self.current_episode_length += 1
        self.step_counter += 1

        # Extract loss from CustomDQN
        loss = getattr(self.model, "last_training_loss", None)
        if loss is not None and isinstance(loss, np.ndarray):
            loss = np.mean(loss)
            self.losses.append(loss)

        exploration_rate = self.model.exploration_rate
        self.exploration_rates.append(exploration_rate)

        env = self.training_env.envs[0]
        while hasattr(env, 'env'):
            env = env.env

        if hasattr(env, 'traffic_signals'):
            ts_id = env.ts_ids[0]
            ts = env.traffic_signals[ts_id]
            queue_length = ts.get_total_queued()
            waiting_time = sum(ts.get_accumulated_waiting_time_per_lane())
            self.current_episode_queue += queue_length
            self.current_episode_waiting += waiting_time
            ts.last_logged_queue = queue_length
            ts.last_logged_waiting_time = waiting_time
        else:
            queue_length = -1
            waiting_time = -1

        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                self.step_counter,
                self.episode_count,
                reward,
                loss if loss is not None else "",
                exploration_rate,
                queue_length,
                waiting_time,
            ])

        wandb.log({
            "train/reward": reward,
            "train/loss": loss if loss is not None else 0,
            "exploration/rate": exploration_rate,
            "env/queue_length": queue_length,
            "env/waiting_time": waiting_time,
            "global_step": self.step_counter,
        }, commit=False)

        if self.locals.get("dones", [False])[0]:
            self._log_episode()

        if self.n_calls % self.log_freq == 0:
            self._log_training_metrics()

        return True

    def _log_episode(self):
        """Log metrics when an episode completes."""
        avg_queue = self.current_episode_queue / max(1, self.current_episode_length)
        avg_waiting = self.current_episode_waiting / max(1, self.current_episode_length)
        self.episode_rewards.append(self.current_episode_reward)
        self.episode_lengths.append(self.current_episode_length)
        self.episode_queues.append(avg_queue)
        self.episode_waiting_times.append(avg_waiting)

        wandb.log({
            "episode/reward": self.current_episode_reward,
            "episode/length": self.current_episode_length,
            "episode/avg_queue": avg_queue,
            "episode/avg_waiting": avg_waiting,
            "episode/count": self.episode_count,
            "global_step": self.num_timesteps,
        }, commit=False)

        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.current_episode_queue = 0
        self.current_episode_waiting = 0
        self.episode_count += 1

    def _log_training_metrics(self):
        """Log aggregated training metrics at specified frequency."""
        if self.episode_rewards:
            wandb.log({
                "rollout/ep_rew_mean": np.mean(self.episode_rewards[-100:]),
                "rollout/ep_rew_max": np.max(self.episode_rewards[-100:]),
                "rollout/ep_len_mean": np.mean(self.episode_lengths[-100:]),
                "rollout/ep_queue_mean": np.mean(self.episode_queues[-100:]),
                "rollout/ep_waiting_mean": np.mean(self.episode_waiting_times[-100:]),
                "train/loss": np.mean(self.losses[-self.log_freq:]) if self.losses else 0,
                "exploration/rate": self.model.exploration_rate,
                "global_step": self.num_timesteps,
            })

class EarlyStoppingCallback(BaseCallback):
    """Early stopping callback based on reward improvement.
    
    Parameters
    ----------
    patience : int, optional
        Number of episodes to wait after improvement (default=15)
    threshold : float, optional  
        Minimum reward improvement required (default=0.1)
    verbose : int, optional
        Verbosity level (default=0)
    """
    def __init__(self, patience=15, threshold=0.1, verbose=0):
        super().__init__(verbose)
        self.patience = patience
        self.threshold = threshold
        self.best_mean_reward = -np.inf
        self.counter = 0

    def _on_step(self) -> bool:
        """Check if training should stop based on reward improvement.
        
        Returns
        -------
        bool
            False if training should stop, True otherwise
        """
        if self.locals.get("dones", [False])[0]:
            rewards = self.model.ep_info_buffer
            if rewards:
                mean_reward = np.mean([ep_info["r"] for ep_info in rewards])
                if mean_reward > self.best_mean_reward + self.threshold:
                    self.best_mean_reward = mean_reward
                    self.counter = 0
                else:
                    self.counter += 1
                    if self.counter >= self.patience:
                        print(f"[EarlyStopping] Stopping at step {self.num_timesteps}")
                        return False
        return True

def custom_reward_fn(traffic_signal):
    """Custom reward function for traffic signal control.
    
    Parameters
    ----------
    traffic_signal : TrafficSignal
        The traffic signal controller object
        
    Returns
    -------
    float
        Computed reward value
        
    Notes
    -----
    Reward components:
    - 40% weight on queue length reduction
    - 30% weight on waiting time reduction
    - 10% penalty for phase switches  
    - 10% weight on normalized pressure
    - 10% weight on normalized speed
    - 20% penalty for stopped emergency vehicles
    """
    if not hasattr(traffic_signal, "prev_metrics"):
        traffic_signal.prev_metrics = {
            'queue': traffic_signal.get_total_queued(),
            'waiting_time': sum(traffic_signal.get_accumulated_waiting_time_per_lane()),
            'pressure': traffic_signal.get_pressure(),
            'speed': traffic_signal.get_average_speed(),
            'phase': traffic_signal.green_phase
        }

    current_metrics = {
        'queue': traffic_signal.get_total_queued(),
        'waiting_time': sum(traffic_signal.get_accumulated_waiting_time_per_lane()),
        'pressure': traffic_signal.get_pressure(),
        'speed': traffic_signal.get_average_speed(),
        'phase': traffic_signal.green_phase
    }

    traffic_signal.last_logged_queue = current_metrics['queue']
    traffic_signal.last_logged_waiting_time = current_metrics['waiting_time']

    prev = traffic_signal.prev_metrics
    delta_queue = (current_metrics['queue'] - prev['queue']) / max(1, prev['queue'])
    delta_waiting = (current_metrics['waiting_time'] - prev['waiting_time']) / max(1, prev['waiting_time'])
    phase_switch_penalty = 1 if current_metrics['phase'] != prev['phase'] else 0
    norm_pressure = current_metrics['pressure'] / max(1, len(traffic_signal.lanes))
    norm_speed = current_metrics['speed'] / 13.89

    emergency_penalty = 0
    for lane in traffic_signal.lanes:
        vehicles = traffic_signal.sumo.lane.getLastStepVehicleIDs(lane)
        for veh in vehicles:
            if 'emergency' in veh.lower() or 'priority' in traffic_signal.sumo.vehicle.getVehicleClass(veh).lower():
                if traffic_signal.sumo.vehicle.getSpeed(veh) < 0.1:
                    emergency_penalty += 1

    reward = (
        -0.4 * delta_queue +
        -0.3 * delta_waiting +
        -0.1 * phase_switch_penalty +
        0.1 * norm_pressure +
        0.1 * norm_speed -
        0.2 * emergency_penalty
    )

    traffic_signal.prev_metrics = current_metrics
    return reward

if __name__ == "__main__":
    """Main execution script for DQN traffic signal control experiments."""
    with open("/home/faruk/group-project-rl-tlc-SS25/experiments/experiments_after_hparams_search/dqn_config.yaml", "r") as f:
        config_data = yaml.safe_load(f)

    default_config = config_data.get("default", {})
    runs = config_data.get("runs", [])

    for run in runs:
        run_id = run.get("run_id", "unnamed_run")
        run_notes = run.get("notes", "")
        initial_lr = default_config["learning_rate"]

        wandb.init(
            project="sumo-rl-dqn-multi-run-hparams",
            config=default_config,
            name=run_id,
            notes=run_notes,
            sync_tensorboard=True,
            reinit=True,
        )

        csv_filename = f"dqn_reward_log_{run_id}.csv"
        log_dir = f"logs/{run_id}"
        out_csv_name = f"outputs/{run_id}"

        env = None
        try:
            env = SumoEnvironment(
                net_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.net.xml",
                route_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.rou.xml",
        
                out_csv_name=out_csv_name,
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

            callback = CustomWandbCallback(csv_file=csv_filename, log_freq=25)
            early_stop = EarlyStoppingCallback(patience=15, threshold=0.1)

            model = CustomDQN(
                env=env,
                policy="MlpPolicy",
                train_freq=1,
                gradient_steps=1,
                learning_rate=lambda progress: progress * initial_lr,
                exploration_initial_eps=default_config["exploration_initial_eps"],
                exploration_final_eps=default_config["exploration_final_eps"],
                exploration_fraction=default_config["exploration_fraction"],
                target_update_interval=default_config["target_update_interval"],
                buffer_size=default_config["buffer_size"],
                batch_size=default_config["batch_size"],
                verbose=1,
                tensorboard_log=log_dir,
            )

            model.learn(
                total_timesteps=200_000,
                callback=CallbackList([callback, early_stop]),
                progress_bar=True,
                reset_num_timesteps=False,
            )

            # Optional: Save model
            model.save(f"models/{run_id}")

        except Exception as e:
            print(f"Training failed for {run_id}: {str(e)}")
            wandb.finish(exit_code=1)
            raise
        finally:
            if env is not None:
                env.close()
            wandb.finish()