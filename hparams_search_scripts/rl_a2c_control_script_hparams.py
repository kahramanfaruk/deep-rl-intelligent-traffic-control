import numpy as np
import wandb
import csv
import os
import optuna
import random
import torch
import json
from datetime import datetime
from typing import Dict, Any
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from sumo_rl import SumoEnvironment
from optuna.integration.wandb import WeightsAndBiasesCallback

best_model = None
best_reward = -np.inf

def set_global_seed(seed: int = 42):
    """
    Set global random seed for reproducibility.

    Parameters
    ----------
    seed : int, optional
        The seed value to use for NumPy, Python, and PyTorch, by default 42.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def custom_reward_fn(traffic_signal):
    """
    Compute a custom reward for traffic signal control based on traffic metrics.

    Parameters
    ----------
    traffic_signal : object
        A traffic signal object with traffic state methods and attributes.

    Returns
    -------
    float
        The calculated reward value.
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

    delta_queue = (current_metrics['queue'] - traffic_signal.prev_metrics['queue']) / max(1, traffic_signal.prev_metrics['queue'])
    delta_waiting = (current_metrics['waiting_time'] - traffic_signal.prev_metrics['waiting_time']) / max(1, traffic_signal.prev_metrics['waiting_time'])
    phase_switch_penalty = 1 if current_metrics['phase'] != traffic_signal.prev_metrics['phase'] else 0
    norm_pressure = current_metrics['pressure'] / max(1, len(traffic_signal.lanes))
    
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
        0.1 * current_metrics['speed'] -
        0.2 * emergency_penalty
    )

    traffic_signal.prev_metrics = current_metrics
    return reward

class EnhancedTrafficCallback(BaseCallback):
    """
    Custom callback for logging and analyzing traffic control metrics during training.

    Parameters
    ----------
    verbose : int, optional
        Verbosity level, by default 0.
    log_freq : int, optional
        Frequency of logging steps, by default 40.
    traffic_env : SumoEnvironment, optional
        The SUMO environment instance.
    """
    def __init__(self, verbose: int = 0, log_freq: int = 40, traffic_env: SumoEnvironment = None):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.env = traffic_env
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_queues = []
        self.episode_waiting_times = []
        self.current_episode = {'reward': 0, 'length': 0, 'queue': 0, 'waiting_time': 0, 'steps': 0}
        self.step_counter = 0
        self.csv_file = "a2c_traffic_metrics_hparams.csv"
        self._init_csv_logger()

    def _init_csv_logger(self):
        """Initialize CSV logger with headers."""
        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "global_step", "episode", "reward", "queue_length", "waiting_time"])

    def _on_step(self) -> bool:
        """
        Logic to execute after each environment step.

        Returns
        -------
        bool
            True to continue training.
        """
        reward = self.locals["rewards"][0]
        self.current_episode['reward'] += reward
        self.current_episode['length'] += 1
        self.step_counter += 1

        if self.env:
            traffic_signal = self.env.ts_ids[0]
            ts = self.env.traffic_signals.get(traffic_signal, None)
            if ts:
                self.current_episode['queue'] += ts.get_total_queued()
                self.current_episode['waiting_time'] += sum(ts.get_accumulated_waiting_time_per_lane())
                self.current_episode['steps'] += 1

        if self.locals.get("dones", [False])[0]:
            self._finalize_episode()

        if self.n_calls % self.log_freq == 0:
            self._log_metrics()

        return True

    def _log_to_csv(self):
        """Log metrics to a CSV file."""
        timestamp = datetime.now().isoformat()
        queue = self.current_episode['queue'] / max(1, self.current_episode['steps'])
        waiting = self.current_episode['waiting_time'] / max(1, self.current_episode['steps'])

        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, self.step_counter, len(self.episode_rewards), self.current_episode['reward'], queue, waiting])

    def _finalize_episode(self):
        """Finalize current episode and log to wandb."""
        self._log_to_csv()
        steps = max(1, self.current_episode['steps'])
        avg_queue = self.current_episode['queue'] / steps
        avg_waiting = self.current_episode['waiting_time'] / steps
        self.episode_rewards.append(self.current_episode['reward'])
        self.episode_lengths.append(self.current_episode['length'])
        self.episode_queues.append(avg_queue)
        self.episode_waiting_times.append(avg_waiting)
        wandb.log({
            "episode/reward": self.current_episode['reward'],
            "episode/length": self.current_episode['length'],
            "traffic/queue_length": avg_queue,
            "traffic/waiting_time": avg_waiting,
            "episode/count": len(self.episode_rewards),
            "global_step": self.num_timesteps,
        }, commit=False)
        self.current_episode = {'reward': 0, 'length': 0, 'queue': 0, 'waiting_time': 0, 'steps': 0}

    def _log_metrics(self):
        """Log aggregated metrics to wandb."""
        if not self.episode_rewards:
            return
        wandb.log({
            "rollout/ep_rew_mean": np.mean(self.episode_rewards[-100:]),
            "rollout/ep_rew_max": np.max(self.episode_rewards[-100:]),
            "rollout/ep_len_mean": np.mean(self.episode_lengths[-100:]),
            "traffic/queue_mean": np.mean(self.episode_queues[-100:]),
            "traffic/waiting_mean": np.mean(self.episode_waiting_times[-100:]),
            "global_step": self.num_timesteps,
        })

def create_traffic_env() -> SumoEnvironment:
    """
    Create a SUMO traffic simulation environment.

    Returns
    -------
    SumoEnvironment
        A SUMO environment configured for traffic signal control.
    """
    return SumoEnvironment(
        net_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.net.xml",
        route_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.rou.xml",
        out_csv_name="outputs/a2c_traffic_stats_hparams_opt",
        max_depart_delay=500,
        time_to_teleport=150,
        waiting_time_memory=500,
        single_agent=True,
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        yellow_time=3,
        reward_fn=custom_reward_fn
    )

def train_a2c(params: Dict[str, Any], total_timesteps: int = 200000, seed: int = 42):
    """
    Train an A2C agent on the SUMO traffic environment.

    Parameters
    ----------
    params : dict
        Dictionary of A2C hyperparameters.
    total_timesteps : int, optional
        Number of training timesteps, by default 200000.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    model : A2C
        Trained A2C model.
    env : SumoEnvironment
        Environment used during training.
    """
    set_global_seed(seed)
    env = create_traffic_env()

    model = A2C(
        env=env,
        policy="MlpPolicy",
        learning_rate=params["learning_rate"],
        gamma=params["gamma"],
        gae_lambda=params["gae_lambda"],
        ent_coef=params["ent_coef"],
        vf_coef=params["vf_coef"],
        max_grad_norm=params["max_grad_norm"],
        n_steps=params["n_steps"],
        tensorboard_log="logs/a2c_training_hparams",
        seed=seed,
        verbose=1
    )

    callback = EnhancedTrafficCallback(log_freq=25, traffic_env=env)
    model.learn(total_timesteps=total_timesteps, callback=callback)
    return model, env

def a2c_objective(trial: optuna.Trial) -> float:
    """
    Objective function for Optuna hyperparameter optimization of A2C.

    Parameters
    ----------
    trial : optuna.Trial
        Trial object for suggesting hyperparameters.

    Returns
    -------
    float
        Mean reward from evaluation.
    """
    global best_model, best_reward
    seed = 42
    set_global_seed(seed)

    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [5, 10, 16, 32, 64]),
        "gamma": trial.suggest_float("gamma", 0.9, 0.999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 0.999),
        "ent_coef": trial.suggest_float("ent_coef", 0.0, 0.1),
        "vf_coef": trial.suggest_float("vf_coef", 0.1, 1.0),
        "max_grad_norm": trial.suggest_float("max_grad_norm", 0.3, 5.0),
        "use_rms_prop": trial.suggest_categorical("use_rms_prop", [True, False]),
        "normalize_advantage": trial.suggest_categorical("normalize_advantage", [True, False])
    }

    wandb.init(project="sumo-rl-a2c-optuna", config=params, name=f"a2c_trial_{trial.number}", reinit=True)
    model, env = train_a2c(params, total_timesteps=100000, seed=seed)
    mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=5, return_episode_rewards=False)

    if mean_reward > best_reward:
        best_reward = mean_reward
        best_model = model
        model.save("best_model_a2c")
        print(f"New best A2C model saved with reward: {best_reward:.2f}")

    env.close()
    wandb.log({"eval/mean_reward": mean_reward})
    wandb.finish()
    return mean_reward

def run_a2c_optuna(n_trials: int = 30):
    """
    Run Optuna hyperparameter optimization for A2C.

    Parameters
    ----------
    n_trials : int, optional
        Number of optimization trials, by default 30.

    Returns
    -------
    dict
        Dictionary of the best found hyperparameters.
    """
    global best_model
    wandbc = WeightsAndBiasesCallback(wandb_kwargs={"project": "sumo-rl-a2c-optuna"}, as_multirun=True)
    study = optuna.create_study(direction="maximize")
    study.optimize(a2c_objective, n_trials=n_trials, callbacks=[wandbc])

    print("Best A2C trial:")
    print(f"Value: {study.best_trial.value}")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    with open("a2c_best_params.json", 'w') as f:
        json.dump(study.best_trial.params, f, indent=4)

    if best_model is not None:
        best_model.save("a2c_best_model_final")
        print("Final best A2C model saved as 'a2c_best_model_final'")

    return study.best_trial.params

def main():
    """
    Run main training and optimization routine.
    """
    set_global_seed(42)
    best_params = run_a2c_optuna(n_trials=30)
    print("A2C Best Hyperparameters:", best_params)

if __name__ == "__main__":
    main()
