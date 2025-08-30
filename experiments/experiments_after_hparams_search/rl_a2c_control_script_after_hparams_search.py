"""
A2C implementation for traffic signal control using SUMO-RL.

This script implements an Advantage Actor-Critic (A2C) agent for traffic signal control with:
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
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import get_schedule_fn
from sumo_rl import SumoEnvironment
import traci
import traci.exceptions

class CustomWandbCallback(BaseCallback):
    """Custom callback for logging A2C training metrics and traffic statistics to WandB and CSV.
    
    Parameters
    ----------
    csv_file : str
        Path to CSV file for storing logged data
    verbose : int, optional
        Verbosity level (default=0)
    log_freq : int, optional
        Frequency (in steps) for logging training metrics (default=100)
        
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
    step_counter : int
        Total steps across all episodes
    episode_queues : list
        Average queue lengths per episode
    episode_waiting_times : list
        Average waiting times per episode
    """
    def __init__(self, csv_file, verbose=0, log_freq=100):
        super().__init__(verbose)
        self.csv_file = csv_file
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.episode_count = 0
        self.losses = []
        self.step_counter = 0
        self.episode_queues = []
        self.episode_waiting_times = []
        self.current_episode_queue = 0
        self.current_episode_waiting = 0

        os.makedirs(os.path.dirname(csv_file), exist_ok=True)
        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "global_step", "episode", "reward", 
                "total_loss", "policy_loss", "value_loss", "entropy_loss",
                "queue_length", "waiting_time"
            ])

    def _on_training_start(self) -> None:
        """Initialize WandB configuration at training start."""
        wandb.config.update({
            "total_timesteps": self.model.num_timesteps,
            "n_steps": self.model.n_steps,
            "gae_lambda": self.model.gae_lambda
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

        # Get all A2C losses
        losses = {
            "total_loss": self.model.logger.name_to_value.get("train/loss"),
            "policy_loss": self.model.logger.name_to_value.get("train/policy_loss"),
            "value_loss": self.model.logger.name_to_value.get("train/value_loss"),
            "entropy_loss": self.model.logger.name_to_value.get("train/entropy_loss")
        }
        if losses["total_loss"] is not None:
            self.losses.append(losses["total_loss"])

        # Get environment metrics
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
        else:
            queue_length = -1
            waiting_time = -1

        # Write to CSV
        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                self.step_counter,
                self.episode_count,
                reward,
                losses["total_loss"] if losses["total_loss"] is not None else "",
                losses["policy_loss"] if losses["policy_loss"] is not None else "",
                losses["value_loss"] if losses["value_loss"] is not None else "",
                losses["entropy_loss"] if losses["entropy_loss"] is not None else "",
                queue_length,
                waiting_time,
            ])

        # Log to WandB (batched)
        wandb.log({
            "train/reward": reward,
            "train/total_loss": losses["total_loss"] if losses["total_loss"] is not None else 0,
            "train/policy_loss": losses["policy_loss"] if losses["policy_loss"] is not None else 0,
            "train/value_loss": losses["value_loss"] if losses["value_loss"] is not None else 0,
            "train/entropy_loss": losses["entropy_loss"] if losses["entropy_loss"] is not None else 0,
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
                "train/loss_mean": np.mean(self.losses[-self.log_freq:]) if self.losses else 0,
                "train/explained_variance": self.model.logger.name_to_value.get("train/explained_variance", 0),
                "train/approx_kl": self.model.logger.name_to_value.get("train/approx_kl", 0),
                "global_step": self.num_timesteps,
            })

class EarlyStoppingCallback(BaseCallback):
    """Early stopping callback based on reward improvement.
    
    Parameters
    ----------
    patience : int, optional
        Number of evaluations to wait after improvement (default=30)
    threshold : float, optional
        Minimum reward improvement required (default=0.05)
    min_episodes : int, optional
        Minimum episodes before checking for improvement (default=50)
    """
    def __init__(self, patience=30, threshold=0.05, min_episodes=50):
        super().__init__()
        self.patience = patience
        self.threshold = threshold
        self.min_episodes = min_episodes
        self.best_reward = -np.inf
        self.counter = 0
        self.rewards = []

    def _on_step(self) -> bool:
        """Check if training should stop based on reward improvement.
        
        Returns
        -------
        bool
            False if training should stop, True otherwise
        """
        if "dones" in self.locals and self.locals["dones"][0]:
            self.rewards.append(self.locals["rewards"][0])
            
            if len(self.rewards) >= self.min_episodes:
                current_avg = np.mean(self.rewards[-self.min_episodes:])
                if current_avg > self.best_reward + self.threshold:
                    self.best_reward = current_avg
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
    """Main execution script for A2C traffic signal control experiments."""
    with open("/home/faruk/Desktop/group-project-rl-tlc-SS25/experiments/experiments_after_hparams_search/a2c_config.yaml", "r") as f:
        config_data = yaml.safe_load(f)

    default_config = config_data.get("default", {})
    runs = config_data.get("runs", [])

    for run in runs:
        run_id = run.get("run_id", f"a2c_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        run_notes = run.get("notes", "")
        
        # Create output directories
        log_dir = f"logs/{run_id}"
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs("outputs", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        
        csv_filename = f"outputs/a2c_reward_log_{run_id}.csv"

        # Initialize WandB with modern settings
        wandb.init(
            project="sumo-rl-a2c-multi-run-hparams",
            config=default_config,
            name=run_id,
            notes=run_notes,
            sync_tensorboard=True,
            settings=wandb.Settings(start_method="thread")
        )

        env = None
        try:
            env = SumoEnvironment(
                net_file="/home/faruk/anaconda3/envs/GenAI/lib/python3.11/site-packages/sumo_rl/nets/single-intersection/single-intersection.net.xml",
                route_file="/home/faruk/anaconda3/envs/GenAI/lib/python3.11/site-packages/sumo_rl/nets/single-intersection/single-intersection.rou.xml",
               
                out_csv_name=f"outputs/{run_id}",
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

            # Learning rate schedule
            lr_schedule = get_schedule_fn(default_config["learning_rate"])

            callbacks = [
                CustomWandbCallback(csv_file=csv_filename, log_freq=100),
                EarlyStoppingCallback(patience=30, threshold=0.05, min_episodes=50)
            ]

            model = A2C(
                env=env,
                policy="MlpPolicy",
                learning_rate=lr_schedule,
                n_steps=default_config["n_steps"],
                gamma=default_config["gamma"],
                gae_lambda=default_config["gae_lambda"],
                ent_coef=default_config["ent_coef"],
                vf_coef=default_config["vf_coef"],
                max_grad_norm=default_config["max_grad_norm"],
                use_rms_prop=default_config.get("use_rms_prop", True),
                normalize_advantage=default_config.get("normalize_advantage", True),
                verbose=1,
                tensorboard_log=log_dir,
                seed=default_config.get("seed", None),
            )

            model.learn(
                total_timesteps=default_config["total_timesteps"],
                callback=CallbackList(callbacks),
                progress_bar=True,
                reset_num_timesteps=False,
                tb_log_name=run_id,
            )

            model.save(f"models/{run_id}")

        except Exception as e:
            print(f"Training failed for {run_id}: {str(e)}")
            wandb.alert(
                title=f"Run {run_id} Failed",
                text=str(e)
            )
            wandb.finish(exit_code=1)
            raise
        finally:
            try:
                if env is not None:
                    # First try to close the environment properly
                    env.close()
                    
                    # Additional cleanup for traffic signals if they exist
                    if hasattr(env, 'traffic_signals'):
                        for ts in env.traffic_signals.values():
                            try:
                                if hasattr(ts, 'sumo') and ts.sumo is not None:
                                    # Check if connection still exists before closing
                                    try:
                                        ts.sumo.getVersion()
                                        ts.sumo.close()
                                    except (traci.exceptions.FatalTraCIError, traci.exceptions.TraCIException):
                                        pass  # Connection already closed
                            except Exception as e:
                                print(f"Error closing traffic signal connection: {str(e)}")
                                continue
            except Exception as e:
                print(f"Error during cleanup: {str(e)}")
            finally:
                wandb.finish()