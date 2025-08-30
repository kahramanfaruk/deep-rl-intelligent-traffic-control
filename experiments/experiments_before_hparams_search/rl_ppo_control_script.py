import numpy as np
import wandb
import csv
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
# from sumo_rl import SumoEnvironment

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sumo_rl.environment.env import SumoEnvironment


"""
This script runs reinforcement learning experiments using the Proximal Policy Optimization (PPO) algorithm.

Proximal Policy Optimization (PPO) is a state-of-the-art reinforcement learning algorithm that strikes a balance 
between ease of implementation and sample efficiency. PPO uses a clipped objective function that restricts 
policy updates to avoid large, destabilizing changes. It is designed to perform well in both discrete and continuous 
action spaces and is particularly known for its simplicity and efficiency in training deep reinforcement learning agents.

In this script, PPO is applied to the SUMO (Simulation of Urban MObility) RL environment to optimize traffic signal 
control. The script runs multiple experiments with different configurations and logs the results using Wandb and CSV.
"""

class ExperimentRunner:
    """
    Class to manage the execution of multiple experiments using the PPO algorithm on the SUMO RL environment.

    Attributes
    ----------
    config : dict
        Dictionary containing the experiment configuration loaded from the YAML file.
    base_dir : Path
        The base directory where all experiment logs and results are stored.
    
    Methods
    -------
    _load_config(path: str) -> dict
        Loads the configuration from the provided YAML file path.
    _setup_env() -> SumoEnvironment
        Sets up the SUMO RL environment with custom parameters.
    custom_reward_fn(traffic_signal) -> float
        Custom reward function based on the traffic signal's queue size.
    run_experiments() -> None
        Iterates through the configurations and runs each experiment.
    _run_single_experiment(run_config: dict) -> None
        Runs a single experiment with the given configuration.
    """

    def __init__(self, config_path: str = "experiments/ppo_config.yaml"):
        """
        Initializes the ExperimentRunner instance.

        Parameters
        ----------
        config_path : str
            The path to the YAML configuration file.
        """
        self.config = self._load_config(config_path)
        self.base_dir = Path("experiments")
        self.base_dir.mkdir(exist_ok=True)
        
    def _load_config(self, path: str) -> Dict[str, Any]:
        """
        Loads the configuration from the specified YAML file.

        Parameters
        ----------
        path : str
            Path to the YAML configuration file.

        Returns
        -------
        dict
            The loaded configuration.
        """
        with open(path) as f:
            return yaml.safe_load(f)
    
    # def _setup_env(self) -> SumoEnvironment:
    def _setup_env(self, run_config: Dict[str, Any]) -> SumoEnvironment:

        """
        Sets up the SUMO RL environment with specified parameters.

        Returns
        -------
        SumoEnvironment
            The configured environment for training the PPO model.
        """
        return SumoEnvironment(
            # VM path
            net_file="sumo_rl/nets/single-intersection/single-intersection.net.xml",
            route_file="sumo_rl/nets/single-intersection/single-intersection.rou.xml",
            max_depart_delay=500,
            time_to_teleport=150,
            waiting_time_memory=500,
            single_agent=True,
            use_gui=False,
            num_seconds=3600,
            delta_time=5,
            yellow_time=3,
            reward_fn=self.custom_reward_fn,

            # Pass obstacle flags from config
            add_static_car=run_config.get("add_static_car", True),
            add_pedestrian=run_config.get("add_pedestrian", True),
            add_drunken_pedestrian=run_config.get("add_drunken_pedestrian", True),
        )
    
    def custom_reward_fn(self, traffic_signal) -> float:
        """
        Custom reward function based on the difference in traffic queue length.

        Parameters
        ----------
        traffic_signal : object
            The traffic signal object that tracks vehicle queues.

        Returns
        -------
        float
            The computed reward for the given traffic signal state.
        """
        if not hasattr(traffic_signal, "prev_queue"):
            traffic_signal.prev_queue = 0.0
        current_queue = float(traffic_signal.get_total_queued())
        delta_queue = current_queue - traffic_signal.prev_queue
        traffic_signal.prev_queue = current_queue
        return -delta_queue
    
    def run_experiments(self):
        """
        Runs all the experiments as specified in the configuration.

        Loops through each experiment's configuration and runs them sequentially.
        """
        for run_config in self.config["runs"]:
            self._run_single_experiment(run_config)
    
    def _run_single_experiment(self, run_config: Dict[str, Any]):
        """
        Runs a single experiment with a specific configuration.

        Parameters
        ----------
        run_config : dict
            The configuration dictionary for the current experiment.
        """
        run_id = run_config.get("run_id", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        wandb.init(
            project="sumo-rl-ppo-multi-run",
            config={**self.config["default"], **run_config},
            name=run_id,
            sync_tensorboard=True,
            dir=str(run_dir),
            notes=run_config.get("notes", ""),
            reinit=True
        )
        
        env = None
        try:
            # env = self._setup_env()
            env = self._setup_env(run_config={**self.config["default"], **run_config})
            env.out_csv_name = str(run_dir / "training_metrics")

            model = PPO(
                policy="MlpPolicy",
                env=env,
                verbose=1,
                tensorboard_log=str(run_dir / "logs"),
                learning_rate=self.config["default"]["learning_rate"],
                n_steps=self.config["default"]["n_steps"],
                batch_size=self.config["default"]["batch_size"],
                n_epochs=self.config["default"]["n_epochs"],
                gamma=self.config["default"]["gamma"],
                gae_lambda=self.config["default"]["gae_lambda"],
                clip_range=self.config["default"]["clip_range"],
            )
            
            model.learn(
                total_timesteps=self.config["default"]["total_timesteps"],
                callback=CustomWandbCallback(
                    log_freq=25,
                    log_dir=run_dir,
                    run_id=run_id
                ),
                progress_bar=True,
                reset_num_timesteps=True,
                tb_log_name=run_id,
            )
            
        except Exception as e:
            wandb.alert(
                title=f"Run {run_id} Failed",
                text=f"Error: {str(e)}"
            )
            raise
        finally:
            if env is not None:
                env.close()
            wandb.finish()

class CustomWandbCallback(BaseCallback):
    """
    Custom callback for logging training progress to Wandb and CSV file.

    Attributes
    ----------
    log_freq : int
        Frequency of logging to Wandb and CSV.
    window_size : int
        Window size for calculating moving averages.
    log_dir : Path
        Directory to store the logs.
    run_id : str
        The experiment run ID.
    
    Methods
    -------
    _on_training_start() -> None
        Initializes Wandb configuration at the start of training.
    _on_step() -> bool
        Logs data after each step of training.
    _log_episode() -> None
        Logs episode-level data.
    _log_training_metrics() -> None
        Logs training metrics (rewards and losses) to Wandb.
    """

    def __init__(self, verbose: int = 0, log_freq: int = 40, 
                 window_size: int = 100, log_dir: Optional[Path] = None,
                 run_id: Optional[str] = None):
        """
        Initializes the callback with logging parameters.

        Parameters
        ----------
        verbose : int, optional
            Verbosity level for the callback (default is 0).
        log_freq : int, optional
            Frequency of logging to Wandb and CSV (default is 40).
        window_size : int, optional
            The window size for computing moving averages (default is 100).
        log_dir : Optional[Path], optional
            The directory where logs will be saved (default is "logs").
        run_id : Optional[str], optional
            The run ID used to generate the log file name (default is None).
        """
        super().__init__(verbose)
        self.log_freq = log_freq
        self.window_size = window_size
        self.log_dir = log_dir or Path("logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.episode_count = 0
        self.losses = []
        self.step_counter = 0

        filename = f"training_log_{run_id}.csv" if run_id else "training_log.csv"
        self.csv_file = self.log_dir / filename
        
        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "global_step", "episode", "reward", "loss", "episode_reward"])

    def _on_training_start(self) -> None:
        """
        Called when training starts. Initializes the Wandb config.
        """
        wandb.config.update({
            "total_timesteps": self.model.num_timesteps,
            "policy": "MlpPolicy",
        }, allow_val_change=True)

    def _on_step(self) -> bool:
        """
        Called at each step of training. Logs the step data to Wandb and CSV.

        Returns
        -------
        bool
            Whether the training should continue (always True).
        """
        reward = float(self.locals["rewards"][0])
        self.current_episode_reward += reward
        self.current_episode_length += 1
        self.step_counter += 1

        loss = self.locals.get("loss", None)
        if loss is not None:
            self.losses.append(float(loss))

        timestamp = datetime.now().isoformat()
        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                self.step_counter,
                self.episode_count,
                reward,
                loss if loss is not None else "",
                self.current_episode_reward,
            ])

        if self.locals.get("dones", [False])[0]:
            self._log_episode()

        if self.n_calls % self.log_freq == 0:
            self._log_training_metrics()

        return True


    # Show obstacles in wandb
    def _on_rollout_end(self) -> None:
        # Unwrap all the way down to the base SumoEnvironment
        env = self.model.get_env().envs[0].env

        wandb.log({
            "obstacle/static_car_detections": env.static_obs_count,
            "obstacle/pedestrian_detections": env.pedestrian_count,
            "obstacle/drunken_detections": env.drunken_count
        }, step=self.num_timesteps)


    def _log_episode(self) -> None:
        """
        Logs episode-level data to Wandb.

        Clears the current episode rewards and lengths after logging.
        """
        self.episode_rewards.append(self.current_episode_reward)
        self.episode_lengths.append(self.current_episode_length)
        
        wandb.log({
            "episode/reward": self.current_episode_reward,
            "episode/length": self.current_episode_length,
            "episode/count": self.episode_count,
            "global_step": self.num_timesteps,
        }, commit=False)
        
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.episode_count += 1

    def _log_training_metrics(self) -> None:
        """
        Logs the training metrics (rewards and losses) to Wandb.

        Uses the specified window size and frequency to compute the metrics.
        """
        if not self.episode_rewards or not self.losses:
            return
            
        wandb.log({
            "rollout/ep_rew_mean": np.mean(self.episode_rewards[-self.window_size:]),
            "rollout/ep_rew_max": np.max(self.episode_rewards[-self.window_size:]),
            "rollout/ep_len_mean": np.mean(self.episode_lengths[-self.window_size:]),
            "train/loss_mean": np.mean(self.losses[-self.log_freq:]),
            "train/loss_max": np.max(self.losses[-self.log_freq:]),
            "global_step": self.num_timesteps,
        })

if __name__ == "__main__":
    # Local
    # runner = ExperimentRunner(config_path="experiments/ppo_config.yaml")
    # VM
    runner = ExperimentRunner(config_path="experiments/ppo_config.yaml")
    runner.run_experiments()
