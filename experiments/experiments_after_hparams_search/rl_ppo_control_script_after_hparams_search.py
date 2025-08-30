import numpy as np
import wandb
import csv
import yaml
import random
import torch
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, StopTrainingOnNoModelImprovement, CallbackList
from stable_baselines3.common.utils import set_random_seed
from sumo_rl import SumoEnvironment

def custom_reward_fn(traffic_signal):
    """
    Custom reward function for SUMO traffic signal control.

    Parameters
    ----------
    traffic_signal : object
        The traffic signal environment object with metrics for computing reward.

    Returns
    -------
    float
        The computed reward value based on traffic metrics and emergency penalties.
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

class CustomWandbCallback(BaseCallback):
    """
    Custom callback for logging training metrics to WandB and CSV.

    Parameters
    ----------
    verbose : int
        Verbosity level.
    log_freq : int
        Frequency of logging steps.
    log_dir : Optional[Path]
        Directory to store logs.
    run_id : Optional[str]
        Unique run identifier for naming files.
    """
    def __init__(self, verbose: int = 0, log_freq: int = 100,
                 log_dir: Optional[Path] = None, run_id: Optional[str] = None):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.log_dir = log_dir or Path("logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.episode_count = 0
        self.step_counter = 0

        filename = f"ppo_training_log_{run_id}.csv" if run_id else "ppo_training_log.csv"
        self.csv_file = self.log_dir / filename

        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "global_step", "episode", "reward", "loss", 
                "episode_reward", "queue_length", "waiting_time",
                "explained_variance", "policy_entropy", "clip_fraction"
            ])

    def _on_step(self) -> bool:
        """
        Called at every step in training.

        Returns
        -------
        bool
            Whether to continue training.
        """
        reward = float(self.locals["rewards"][0])
        self.current_episode_reward += reward
        self.current_episode_length += 1
        self.step_counter += 1

        loss = self.locals.get("loss", None)
        explained_var = self.locals.get("explained_variance", None)
        policy_entropy = self.locals.get("policy_entropy", None)
        clip_frac = self.locals.get("clip_fraction", None)

        queue_length, waiting_time = None, None
        try:
            if hasattr(self.model, 'env') and hasattr(self.model.env, 'traffic_signals'):
                ts = next(iter(self.model.env.traffic_signals.values()), None)
                if ts:
                    queue_length = ts.get_total_queued()
                    waiting_time = sum(ts.get_accumulated_waiting_time_per_lane())
        except Exception:
            pass

        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                self.step_counter,
                self.episode_count,
                reward,
                loss,
                self.current_episode_reward,
                queue_length,
                waiting_time,
                explained_var,
                policy_entropy,
                clip_frac
            ])

        log_dict = {
            "train/reward": reward,
            "train/loss": loss,
            "train/episode_reward": self.current_episode_reward,
            "env/queue_length": queue_length,
            "env/waiting_time": waiting_time,
            "train/explained_variance": explained_var,
            "train/policy_entropy": policy_entropy,
            "train/clip_fraction": clip_frac,
            "global_step": self.step_counter,
        }
        wandb.log(log_dict)

        if self.locals.get("dones", [False])[0]:
            self._log_episode()

        return True

    def _log_episode(self):
        """
        Logs episode-level metrics to WandB.
        """
        self.episode_rewards.append(self.current_episode_reward)
        self.episode_lengths.append(self.current_episode_length)
        
        wandb.log({
            "episode/reward": self.current_episode_reward,
            "episode/length": self.current_episode_length,
            "episode/count": self.episode_count,
        }, commit=False)

        self.current_episode_reward = 0.0
        self.current_episode_length = 0
        self.episode_count += 1

class ExperimentRunner:
    """
    Class to load configurations and execute PPO training experiments.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    """
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.base_dir = Path("experiments")
        self.base_dir.mkdir(exist_ok=True)

    def _load_config(self, path: str) -> Dict[str, Any]:
        """
        Loads YAML configuration.

        Parameters
        ----------
        path : str
            Path to config file.

        Returns
        -------
        dict
            Loaded configuration.
        """
        with open(path) as f:
            return yaml.safe_load(f)

    def _set_seeds(self, seed: Optional[int] = None) -> int:
        """
        Sets all random seeds for reproducibility.

        Parameters
        ----------
        seed : Optional[int]
            The seed value to use.

        Returns
        -------
        int
            The final seed used.
        """
        if seed is None:
            seed = self.config["default"].get("seed", 42)
        
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        set_random_seed(seed)
        
        return seed

    def _setup_env(self) -> SumoEnvironment:
        """
        Sets up the SUMO environment with predefined parameters.

        Returns
        -------
        SumoEnvironment
            Configured SUMO environment.
        """
        return SumoEnvironment(
            net_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.net.xml",
            route_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.rou.xml",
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

    def run_experiments(self):
        """
        Runs all experiments as defined in the configuration.
        """
        for run_config in self.config["runs"]:
            self._run_single_experiment(run_config)

    def _run_single_experiment(self, run_config: Dict[str, Any]):
        """
        Executes a single experiment run.

        Parameters
        ----------
        run_config : dict
            Run-specific configuration parameters.
        """
        run_id = run_config.get("run_id", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        seed = run_config.get("seed", self.config["default"].get("seed", 42))
        seed = self._set_seeds(seed)

        wandb.init(
            project="sumo-rl-ppo-multi-run-hparams",
            config={
                **self.config["default"],
                **run_config,
                "seed": seed
            },
            name=run_id,
            sync_tensorboard=True,
            dir=str(run_dir),
            notes=run_config.get("notes", ""),
            settings=wandb.Settings(start_method="thread")
        )

        env = None
        try:
            env = self._setup_env()
            env.out_csv_name = str(run_dir / "training_metrics")
            eval_env = self._setup_env()
            
            stop_callback = StopTrainingOnNoModelImprovement(
                max_no_improvement_evals=15,
                min_evals=30,
                verbose=1
            )

            eval_callback = EvalCallback(
                eval_env,
                callback_after_eval=stop_callback,
                eval_freq=5000,
                best_model_save_path=str(run_dir / "best_model"),
                verbose=1
            )

            wandb_callback = CustomWandbCallback(
                log_freq=100,
                log_dir=run_dir,
                run_id=run_id
            )

            callback_list = CallbackList([wandb_callback, eval_callback])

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
                ent_coef=self.config["default"].get("ent_coef", 0.01),
                vf_coef=self.config["default"].get("vf_coef", 0.5),
                max_grad_norm=self.config["default"].get("max_grad_norm", 0.5),
                device="cpu"
            )

            model.learn(
                total_timesteps=self.config["default"]["total_timesteps"],
                callback=callback_list,
                progress_bar=True,
                reset_num_timesteps=True,
                tb_log_name=run_id,
            )

            model.save(run_dir / "final_model")

        except Exception as e:
            wandb.alert(
                title=f"Run {run_id} Failed",
                text=f"Error: {str(e)}"
            )
            raise
        finally:
            if env is not None:
                env.close()
            if 'eval_env' in locals():
                eval_env.close()
            
            wandb.finish()
            (run_dir / "COMPLETED").touch()

if __name__ == "__main__":
    config_path = "/home/faruk/group-project-rl-tlc-SS25/experiments/experiments_after_hparams_search/ppo_config.yaml"
    runner = ExperimentRunner(config_path)
    runner.run_experiments()
    print("All experiments completed.")