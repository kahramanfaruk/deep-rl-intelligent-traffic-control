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
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from sumo_rl import SumoEnvironment
from optuna.integration.wandb import WeightsAndBiasesCallback

# Global variable to track the best model
best_model = None
best_reward = -np.inf

def set_global_seed(seed: int = 42):
    """
    Set global random seed for NumPy, random, and PyTorch.

    Parameters
    ----------
    seed : int, optional
        The seed value to use for reproducibility, by default 42.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def custom_reward_fn(traffic_signal):
    """
    Compute a custom reward for a traffic signal agent based on traffic metrics.

    Parameters
    ----------
    traffic_signal : object
        The traffic signal object from the environment.

    Returns
    -------
    float
        The computed reward.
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
    Custom callback for monitoring traffic signal environment during DQN training.

    Parameters
    ----------
    verbose : int, optional
        Verbosity level, by default 0.
    log_freq : int, optional
        Frequency of logging, by default 40.
    traffic_env : SumoEnvironment, optional
        The SUMO traffic environment.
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
        self.losses = []
        self.exploration_rates = []
        self.step_counter = 0
        self.csv_file = "dqn_traffic_metrics_hparams.csv"
        self._init_csv_logger()

    def _init_csv_logger(self):
        with open(self.csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "global_step", "episode", "reward", "loss", "exploration_rate", "queue_length", "waiting_time"])

    def _on_training_start(self) -> None:
        wandb.config.update({"total_timesteps": self.model.num_timesteps, "initial_exploration_rate": self.model.exploration_rate}, allow_val_change=True)

    def _on_step(self) -> bool:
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

        loss = self.locals.get("loss", None)
        if loss is not None:
            self.losses.append(loss)

        self.exploration_rates.append(self.model.exploration_rate)
        self._log_to_csv(loss, self.model.exploration_rate)

        if self.locals.get("dones", [False])[0]:
            self._finalize_episode()

        if self.n_calls % self.log_freq == 0:
            self._log_metrics()

        return True

    def _log_to_csv(self, loss: float, exploration_rate: float):
        timestamp = datetime.now().isoformat()
        queue = self.current_episode['queue'] / max(1, self.current_episode['steps'])
        waiting = self.current_episode['waiting_time'] / max(1, self.current_episode['steps'])

        with open(self.csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, self.step_counter, len(self.episode_rewards), self.current_episode['reward'], loss if loss is not None else "", exploration_rate, queue, waiting])

    def _finalize_episode(self):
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
        if not self.episode_rewards:
            return
        wandb.log({
            "rollout/ep_rew_mean": np.mean(self.episode_rewards[-100:]),
            "rollout/ep_rew_max": np.max(self.episode_rewards[-100:]),
            "rollout/ep_len_mean": np.mean(self.episode_lengths[-100:]),
            "traffic/queue_mean": np.mean(self.episode_queues[-100:]),
            "traffic/waiting_mean": np.mean(self.episode_waiting_times[-100:]),
            "train/loss": np.mean(self.losses[-self.log_freq:]) if self.losses else 0,
            "exploration/rate": self.model.exploration_rate,
            "global_step": self.num_timesteps,
        })

def create_traffic_env() -> SumoEnvironment:
    """
    Create a SUMO traffic environment instance for training.

    Returns
    -------
    SumoEnvironment
        The initialized SUMO environment.
    """
    return SumoEnvironment(
        net_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.net.xml",
        route_file="/home/faruk/group-project-rl-tlc-SS25/experiments/GenAI/lib/python3.12/site-packages/sumo_rl/nets/single-intersection/single-intersection.rou.xml",
        out_csv_name="outputs/dqn_traffic_stats_hparams_opt",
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

def train_dqn(params: Dict[str, Any], total_timesteps: int = 50000, seed: int = 42):
    """
    Train a DQN model using the specified parameters.

    Parameters
    ----------
    params : dict
        Hyperparameters for the DQN model.
    total_timesteps : int, optional
        Total number of training steps, by default 50000.
    seed : int, optional
        Random seed, by default 42.

    Returns
    -------
    model : DQN
        Trained DQN model.
    env : SumoEnvironment
        The training environment.
    """
    set_global_seed(seed)
    env = create_traffic_env()

    model = DQN(
        env=env,
        policy="MlpPolicy",
        train_freq=1,
        gradient_steps=1,
        learning_rate=params["learning_rate"],
        exploration_initial_eps=params["exploration_initial_eps"],
        exploration_final_eps=params["exploration_final_eps"],
        exploration_fraction=params["exploration_fraction"],
        target_update_interval=params["target_update_interval"],
        buffer_size=params["buffer_size"],
        batch_size=params["batch_size"],
        verbose=1,
        tensorboard_log="logs/dqn_training",
        seed=seed
    )

    callback = EnhancedTrafficCallback(log_freq=25, traffic_env=env)
    model.learn(total_timesteps=total_timesteps, callback=callback)
    return model, env

def objective(trial: optuna.Trial) -> float:
    """
    Objective function for Optuna hyperparameter optimization.

    Parameters
    ----------
    trial : optuna.Trial
        A single trial object to suggest hyperparameters.

    Returns
    -------
    float
        The evaluation score (mean reward).
    """
    global best_model, best_reward
    seed = 42
    set_global_seed(seed)
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 3e-4, 3e-3, log=True),
        "exploration_initial_eps": trial.suggest_float("exploration_initial_eps", 0.5, 1.0),
        "exploration_final_eps": trial.suggest_float("exploration_final_eps", 0.01, 0.1, log=True),
        "exploration_fraction": trial.suggest_float("exploration_fraction", 0.2, 0.6),
        "buffer_size": trial.suggest_categorical("buffer_size", [50_000, 100_000, 200_000]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "target_update_interval": trial.suggest_categorical("target_update_interval", [250, 500, 1000, 2000]),
    }

    wandb.init(project="sumo-rl-dqn-optuna", config=params, name=f"trial_{trial.number}", reinit=True)
    model, env = train_dqn(params, total_timesteps=50000, seed=seed)
    mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=3, return_episode_rewards=False)

    trial.report(mean_reward, step=0)
    if trial.should_prune():
        wandb.finish()
        raise optuna.TrialPruned()

    if mean_reward > best_reward:
        best_reward = mean_reward
        best_model = model
        model.save("best_model")
        print(f"New best model saved with reward: {best_reward:.2f}")

    env.close()
    wandb.log({"eval/mean_reward": mean_reward})
    wandb.finish()
    return mean_reward

def run_optuna_optimization(n_trials: int = 15):
    """
    Run the Optuna hyperparameter search and return the best parameters.

    Parameters
    ----------
    n_trials : int, optional
        Number of trials to run, by default 15.

    Returns
    -------
    dict
        The best hyperparameters found.
    """
    global best_model
    wandbc = WeightsAndBiasesCallback(wandb_kwargs={"project": "sumo-rl-dqn-optuna"}, as_multirun=True)

    storage = optuna.storages.RDBStorage("sqlite:///optuna_study.db")
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=5)

    study = optuna.create_study(direction="maximize", storage=storage, study_name="dqn_study", load_if_exists=True, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, callbacks=[wandbc])

    print("Best trial:")
    print(f"Value: {study.best_trial.value}")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    best_params = study.best_trial.params
    with open("dqn_best_params.json", 'w') as f:
        json.dump(best_params, f, indent=4)

    if best_model is not None:
        best_model.save("dqn_best_model_final")
        print("Final best model saved as 'dqn_best_model_final'")

    return best_params

def main():
    """
    Entry point for running the script. Either trains or optimizes the DQN agent.
    """
    mode = "optimize"  # or "train"
    set_global_seed(42)

    if mode == "optimize":
        best_params = run_optuna_optimization(n_trials=15)
        print("DQN Best Hyperparameters:", best_params)
    else:
        wandb.init(
            project="sumo-rl-dqn_hparams",
            config={
                "learning_rate": 0.0005,
                "exploration_initial_eps": 0.1,
                "exploration_final_eps": 0.01,
                "exploration_fraction": 0.2,
                "target_update_interval": 1000,
                "buffer_size": 100_000,
                "batch_size": 128,
            },
            name="dqn_training_run_hparams",
            sync_tensorboard=True,
        )
        train_dqn(wandb.config, total_timesteps=50000, seed=42)
        wandb.finish()

if __name__ == "__main__":
    main()
