
# group-project-rl-tlc-SS25  
**AI for Intelligent Traffic Control – SS25**

---

## 1. 🚦 DRL for ITCS by Applying Hyperparameter Search and Empirical Algorithm Evaluation

This project trains, optimizes (hyperparameter tuning via Optuna) a DQN, PPO and A2C agents for traffic light control using the `sumo-rl` environment with `Stable-Baselines3`, `Optuna`, and `wandb`. In addition to that, we also employed `rliable` package for a robust and reliable performance evaluation of DRL algorithms.

---

## 2. Features

- Hyperparameter tuning with Optuna
- Empirical performance evaluation via Rlaible 
- Custom traffic-aware reward function  
- Logging and tracking with Weights & Biases  
- CSV export and model saving  

---

## 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## 4. Optuna Usage

### 4.1 Run Hyperparameter Search
For PPO:
```bash
python rl_ppo_control_script_hparams.py
```

### 4.2 Outputs

- `ppo_best_model_final.zip`: Best trained model  
- `ppo_best_params.json`: Best hyperparameters  
- `ppo_traffic_metrics_hparams.csv`: Training metrics  
- `optuna_study.db`: Optuna study history  

---

## 5. DRL Training via Rliable Package

### 5.1 `training_result_processor.py`

**Purpose:** Merges multiple DRL training run CSV files into a single sorted JSON file.

**Key Features:**  
- Natural sorting of runs (supports "run1", "second_run", etc.)  
- Preserves environment name, run number, step count, and rewards  
- Outputs JSON sorted by `(run_number, step)`

**Usage:**
```bash
python training_result_processor.py
```
*Note:* Update the `folder_path` variable in the script to point to your CSV directory.

*Output:* Generates `{algorithm}_combined_200k_runs.json` in the input folder.

---

### 5.2 `rl_eval.py`

**Purpose:** Analyzes and visualizes RL algorithm performance metrics.

**Key Analyses:**  
- Aggregate Metrics: Median, IQM, Mean, Optimality Gap  
- Performance Profiles (score distributions)  
- Statistical Tests: Probability of Improvement, Difficulty Progression  

**Usage:**
```bash
python training_result_processor.py
```
*Note:* Requires pre-processed JSON files from `training_result_processor.py`.

*Output:* Generates these plots automatically such as (Please check the rliable_plots folder for more details):  
- `performance_profiles_*.pdf`  
- `score_distribution_*.pdf`  
- `difficulty_progress_plot.pdf`

---


## Resources

- **[Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264)**  
  A critical analysis of evaluation practices in deep reinforcement learning.

- **[SUMO-RL: A Reinforcement Learning Environment for Traffic Signal Control](https://lucasalegre.github.io/sumo-rl/)**  
  Documentation and examples for SUMO-RL.

- **[SUMO (Simulation of Urban Mobility)](https://sumo.dlr.de/)**  
  Official site of the open-source traffic simulation package.

- **[Optuna Hyperparameter Search via Bayesian Optimization](https://optuna.org/)**  
An automatic hyperparameter optimization framework designed for machine learning.

## License

This project is licensed under the MIT License - see the LICENSE file for details.


