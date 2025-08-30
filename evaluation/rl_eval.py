"""
Script for analyzing and visualizing reinforcement learning algorithm performance metrics.

This script provides functionality to:
- Load and normalize algorithm performance data
- Calculate various aggregate metrics (IQM, OG, Mean, Median)
- Plot performance profiles and histograms
- Compare algorithms using statistical methods
- Analyze difficulty progression

The main analysis focuses on comparing A2C and DQN algorithms on traffic light control tasks.
"""

# --- Standard Library ---
import os
import os.path as osp
import json
from collections import defaultdict

# --- Third-Party Libraries ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from matplotlib import patches as mpatches
from scipy import stats
from scipy.stats import find_repeats

# --- Reliable RL Library ---
from rliable import library as rly
from rliable import metrics
from rliable import plot_utils


# Color palette for visualizations
colors = sns.color_palette('colorblind')
xlabels = ['A2C', 'DQN', 'PPO']
color_idxs = [0, 8, 2]
SUMO_200K_COLOR_DICT = dict(zip(xlabels, [colors[idx] for idx in color_idxs]))

# Metric aggregation functions
IQM = lambda x: metrics.aggregate_iqm(x)  # Interquartile Mean
OG = lambda x: metrics.aggregate_optimality_gap(x, 1.0)  # Optimality Gap
MEAN = lambda x: metrics.aggregate_mean(x)
MEDIAN = lambda x: metrics.aggregate_median(x)

# Score data for Human and random agent
RANDOM_SCORES = {'single_intersection': 2.3}
HUMAN_SCORES = {'single_intersection': 17.8}

algorithms = ['A2C', 'DQN', 'PPO']

# Tau values for performance profiles
SINGLE_INTERSECTION_200K_TAU = np.linspace(-2.5, 0.5, 201)  # Extend range
new_min, new_max = 0, 3


def score_normalization(res_dict, min_scores, max_scores):
    """
    Normalize scores based on minimum and maximum reference values.

    Parameters
    ----------
    res_dict : dict
        Dictionary containing raw scores for each environment
    min_scores : dict
        Minimum reference scores for each environment
    max_scores : dict
        Maximum reference scores for each environment

    Returns
    -------
    dict
        Dictionary with normalized scores for each environment
    """
    norm_scores = {}
    for game, scores in res_dict.items():
        scores = np.array(scores)
        if game in min_scores and game in max_scores:
            norm_scores[game] = (scores - min_scores[game]) / (max_scores[game] - min_scores[game])
        else:
            print(f"Warning: No min/max scores found for {game}")
            norm_scores[game] = scores
    return norm_scores


def convert_to_matrix(score_dict):
    """
    Convert score dictionary to numpy matrix.

    Parameters
    ----------
    score_dict : dict
        Dictionary with scores for each environment

    Returns
    -------
    numpy.ndarray
        Stacked score matrix where columns represent different environments
    """
    keys = sorted(list(score_dict.keys()))
    return np.stack([score_dict[k] for k in keys], axis=1)


def decorate_axis(ax, wrect=10, hrect=10, labelsize='large'):
    """
    Customize matplotlib axis appearance.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis object to decorate
    wrect : int, optional
        Width offset for bottom spine, by default 10
    hrect : int, optional
        Height offset for left spine, by default 10
    labelsize : str, optional
        Size of tick labels, by default 'large'
    """
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.tick_params(length=0.1, width=0.1, labelsize=labelsize)
    ax.spines['left'].set_position(('outward', hrect))
    ax.spines['bottom'].set_position(('outward', wrect))


def plot_score_hist(score_matrix, alg_name, bins=20, figsize=(28, 14), 
                   fontsize='xx-large', N=6, extra_row=1, names=None):
    """
    Plot histogram of normalized scores for each task.

    Parameters
    ----------
    score_matrix : numpy.ndarray
        Matrix of normalized scores (runs x tasks)
    alg_name : str
        Name of algorithm being plotted
    bins : int, optional
        Number of histogram bins, by default 20
    figsize : tuple, optional
        Figure size, by default (28, 14)
    fontsize : str, optional
        Font size for labels, by default 'xx-large'
    N : int, optional
        Number of columns in subplot grid, by default 6
    extra_row : int, optional
        Additional rows in subplot grid, by default 1
    names : list, optional
        Names for each task subplot, by default None

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object
    """
    num_tasks = score_matrix.shape[1]
    if names is None:
        names = [alg_name] * num_tasks
    
    N1 = (num_tasks // N) + extra_row
    fig, ax = plt.subplots(nrows=N1, ncols=N, figsize=figsize)
    
    for i in range(N):
        for j in range(N1):
            idx = j * N + i
            if idx < num_tasks:
                if N1 == 1:
                    ax[i].set_title(names[idx], fontsize=fontsize)
                    sns.histplot(score_matrix[:, idx], bins=bins, ax=ax[i], kde=True)
                    ax[i].set_xlabel('Normalized Reward', fontsize=fontsize)
                    ax[i].set_ylabel('Count', fontsize=fontsize)
                    ax[i].set_ylim(0, 100000)
                else:
                    ax[j, i].set_title(names[idx], fontsize=fontsize)
                    sns.histplot(score_matrix[:, idx], bins=bins, ax=ax[j, i], kde=True)
                    ax[j, i].set_xlabel('Normalized Reward', fontsize=fontsize)
                    ax[j, i].set_ylabel('Count', fontsize=fontsize)
                    ax[j, i].set_ylim(0, 100000)
            else:
                if N1 == 1:
                    ax[i].axis('off')
                else:
                    ax[j, i].axis('off')
            
            decorate_axis(ax[j, i] if N1 > 1 else ax[i], wrect=5, hrect=5, labelsize='xx-large')
            ax[j, i].xaxis.set_major_locator(plt.MaxNLocator(4)) if N1 > 1 else ax[i].xaxis.set_major_locator(plt.MaxNLocator(4))
            if idx % N == 0:
                (ax[j, i] if N1 > 1 else ax[i]).set_ylabel('Count', size=fontsize)
            else:
                (ax[j, i] if N1 > 1 else ax[i]).yaxis.label.set_visible(False)
            (ax[j, i] if N1 > 1 else ax[i]).grid(axis='y', alpha=0.1)
    return fig


def load_json_scores(algorithm_name, base_path='/home/faruk/Desktop/group-project-rl-tlc-SS25/itc_rl_training_results/training_data'):
    """
    Load and process JSON score files for a given algorithm.

    Parameters
    ----------
    algorithm_name : str
        Name of algorithm to load data for
    base_path : str, optional
        Base directory path for data files, by default '/home/faruk/Desktop/group-project-rl-tlc-SS25/data'

    Returns
    -------
    tuple
        (scores_dict, score_matrix) where:
        - scores_dict: Dictionary of normalized scores
        - score_matrix: Numpy array of scores
    """

    print(f'Loading scores for {algorithm_name}:')
    path = osp.join(base_path, f'{algorithm_name}.json')
    
    with open(path, 'r') as f:
        scores = json.load(f)
    
    scores_dict = {}
    for entry in scores:
        game = entry.get('environment_name')
        run_number = entry.get('run_number')
        reward = entry.get('reward')
        if game and run_number is not None and reward is not None:
            if (game, run_number) not in scores_dict:
                scores_dict[(game, run_number)] = []
            scores_dict[(game, run_number)].append(reward)
    
    scores_dict = score_normalization(scores_dict, RANDOM_SCORES, HUMAN_SCORES)
    score_matrix = convert_to_matrix(scores_dict)
    
    median, mean = MEDIAN(score_matrix), MEAN(score_matrix)
    print('{}: Median: {}, Mean: {}'.format(algorithm_name, median, mean))
    
    return scores_dict, score_matrix


def save_fig(fig, name):
    """
    Save figure to PDF file.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure object to save
    name : str
        Base filename (without extension)

    Returns
    -------
    str
        Path to saved file
    """
    file_name = '{}.pdf'.format(name)
    fig.savefig(file_name, format='pdf', bbox_inches='tight')
    return file_name


def plot_aggregate_metrics_mean_median_iqm_og(ag_scores, ag_interval_estimates):
    """
    Plot interval estimates for aggregate metrics.

    Parameters
    ----------
    ag_scores : dict
        Dictionary of aggregate scores for each algorithm
    ag_interval_estimates : dict
        Dictionary of confidence intervals for each algorithm
    """
    fig, axes = plot_utils.plot_interval_estimates(
        ag_scores, 
        ag_interval_estimates,
        metric_names=['Median', 'IQM', 'Mean', 'Optimality Gap'],
        algorithms=algorithms,
        colors=SUMO_200K_COLOR_DICT,
        xlabel_y_coordinate=-0.16,
    )
    save_fig(fig, 'single_intersection_200k_score_distribution_in_each_run_metrics')


def plot_score_hist_per_algorithm(scaled_score_per_algoorithm, algorithm_name):
    """
    Plot score histograms for a single algorithm.

    Parameters
    ----------
    scaled_score_per_algoorithm : numpy.ndarray
        Normalized scores for the algorithm
    algorithm_name : str
        Name of algorithm being plotted
    """
    fig = plot_score_hist(scaled_score_per_algoorithm, algorithm_name, bins=20, N=6, figsize=(26, 11))
    fig.subplots_adjust(hspace=0.85, wspace=0.17)
    save_fig(fig, f'single_intersection_200k_metrics_{algorithm_name}')


def plot_performance_profiles_score_distribution(s_ditributions, TAU_Normalized, s_distr_cis):
    """
    Plot performance profiles for score distributions.

    Parameters
    ----------
    s_ditributions : dict
        Dictionary of score distributions for each algorithm
    TAU_Normalized : numpy.ndarray
        Normalized tau values for x-axis
    s_distr_cis : dict
        Dictionary of confidence intervals for each algorithm
    """
    fig, ax = plt.subplots(ncols=1, figsize=(7.25, 4.7))
    plot_utils.plot_performance_profiles(
        s_ditributions, 
        TAU_Normalized,
        performance_profile_cis=s_distr_cis,
        colors=SUMO_200K_COLOR_DICT,
        xlabel=r'Scores $(\tau)$',
        labelsize='xx-large',
        ax=ax)

    ax.axhline(0.5, ls='--', color='k', alpha=0.4)

    fake_patches = [mpatches.Patch(color=SUMO_200K_COLOR_DICT[alg], alpha=0.75) for alg in algorithms]
    legend = fig.legend(fake_patches, algorithms, loc='upper center', 
                       fancybox=True, ncol=len(algorithms), 
                       fontsize='x-large',
                       bbox_to_anchor=(0.6, 1.1))
    save_fig(fig, 'performance_profiles_score_distributions')


def plot_performance_profiles_score_distributions_contrast_with_average_score_distribution(
    s_distributions, TAU_Normalized, s_distributions_cis, avg_s_distributions, avg_s_distributions_cis):
    """
    Plot performance profiles comparing score distributions and average scores.

    Parameters
    ----------
    s_distributions : dict
        Dictionary of score distributions
    TAU_Normalized : numpy.ndarray
        Normalized tau values
    s_distributions_cis : dict
        Confidence intervals for score distributions
    avg_s_distributions : dict
        Dictionary of average score distributions
    avg_s_distributions_cis : dict
        Confidence intervals for average scores
    """
    fig, axes = plt.subplots(ncols=2, figsize=(14.5, 4.7))
    plot_utils.plot_performance_profiles(s_distributions, 
                                       TAU_Normalized,
                                       performance_profile_cis=s_distributions_cis,
                                       colors=SUMO_200K_COLOR_DICT,
                                       xlabel=r'Scores $(\tau)$',
                                       labelsize='xx-large',
                                       ax=axes[0])

    plot_utils.plot_performance_profiles(avg_s_distributions, 
                                       TAU_Normalized,
                                       performance_profile_cis=avg_s_distributions_cis,
                                       colors=SUMO_200K_COLOR_DICT,
                                       xlabel=r'Scores $(\tau)$',
                                       ylabel=r'Fraction of tasks with score > $\tau$',
                                       labelsize='xx-large',
                                       ax=axes[1])

    axes[0].axhline(0.5, ls='--', color='k', alpha=0.4)
    axes[1].axhline(0.5, ls='--', color='k', alpha=0.4)

    fake_patches = [mpatches.Patch(color=SUMO_200K_COLOR_DICT[alg], alpha=0.75) for alg in algorithms]
    legend = fig.legend(fake_patches, algorithms, loc='upper center', 
                       fancybox=True, ncol=len(algorithms), 
                       fontsize='x-large',
                       bbox_to_anchor=(0.45, 1.1))
    fig.subplots_adjust(top=0.92, wspace=0.24)
    save_fig(fig, 'performance_profiles_score_distributions_contrast_with_average_score_distribution')


def plot_probability_of_improvement(algorthm2compare, s_data_dict):
    """
    Plot probability that one algorithm outperforms another.

    Parameters
    ----------
    algorthm2compare : str
        Algorithm to compare against others
    s_data_dict : dict
        Dictionary containing score data for all algorithms
    """
    algorithm_X = algorthm2compare
    alg = algorithm_X
    all_pairs = {}
    for alg2 in (algorithms):
        if alg2 == alg:
            continue
        pair_name = f'{alg}_{alg2}'
        all_pairs[pair_name] = (s_data_dict[alg], s_data_dict[alg2]) 

    probabilities, probability_cis = rly.get_interval_estimates(
        all_pairs, 
        metrics.probability_of_improvement, 
        reps=1000
    )

    fig, ax = plt.subplots(figsize=(4, 3))
    h = 0.6
    algorithm_labels = []
    for i, (alg_pair, prob) in enumerate(probabilities.items()):
        _, alg1 = alg_pair.split('_')
        algorithm_labels.append(alg1)
        (l, u) = probability_cis[alg_pair]
        ax.barh(y=i, width=u-l, height=h, left=l, alpha=0.75)
        ax.vlines(x=prob, ymin=i-7.5 * h/16, ymax=i+(6*h/16), color='k', alpha=0.85)
        
    ax.set_yticks(range(len(algorithm_labels)))
    ax.set_yticklabels(algorithm_labels)

    ax.set_title(fr'P({alg} > $Y$)', size='xx-large')
    plot_utils._annotate_and_decorate_axis(ax, labelsize='xx-large', ticklabelsize='xx-large')
    ax.set_ylabel(r'Algorithm $Y$', size='xx-large')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    plt.savefig("probability_of_improvement_plot.pdf", bbox_inches='tight', dpi=300)


def difficulty_progress(scores, proportion=0.25):
    """
    Calculate difficulty progress metric.

    Parameters
    ----------
    scores : numpy.ndarray
        Array of scores
    proportion : float, optional
        Proportion of lowest scores to consider, by default 0.25

    Returns
    -------
    float
        Mean of the lowest proportion of scores
    """
    sorted_scores = sorted(scores.flatten())
    max_index = int(proportion * len(sorted_scores))
    return np.mean(sorted_scores[:max_index])


def plot_difficulty_progress(imp_prob, s_data_dict, diff_progress_25, diff_progress_50):
    """
    Plot difficulty progress metrics.

    Parameters
    ----------
    imp_prob : function
        Function to calculate improvement probability
    s_data_dict : dict
        Dictionary containing score data for all algorithms
    diff_progress_25 : function
        Function to calculate 25% difficulty progress
    diff_progress_50 : function
        Function to calculate 50% difficulty progress
    """
    aggregate_func_difficulty_progress = lambda x: np.array([
        diff_progress_25(x), 
        diff_progress_50(x), 
        imp_prob(x)
    ])

    aggregate_scores_difficulty_progress, aggregate_interval_estimates_difficulty_progress = rly.get_interval_estimates(
        s_data_dict, 
        aggregate_func_difficulty_progress, 
        reps=50000
    )

    print("AGGREGATE METRIC SCORES:")
    print(aggregate_scores_difficulty_progress)

    print("\nCONFIDENCE INTERVAL ESTIMATES:")
    print(aggregate_interval_estimates_difficulty_progress)

    metric_names = ['Difficulty Progress (25%)', 'Difficulty Progress (50%)', 'Superhuman Probability']

    fig, axes = plot_utils.plot_interval_estimates(
        aggregate_scores_difficulty_progress,
        aggregate_interval_estimates_difficulty_progress,
        algorithms=algorithms,
        metric_names=metric_names,
        xlabel='Human Normalized Score'
    )
    plt.savefig("difficulty_progress_plot.pdf", bbox_inches='tight', dpi=300)


def main():
    """Main function to execute the analysis pipeline."""
    # Load and process score data
    score_dict_a2c, score_a2c = load_json_scores('a2c_combined_200k_runs')
    score_dict_dqn, score_dqn = load_json_scores('dqn_combined_200k_runs')
    score_dict_ppo, score_ppo = load_json_scores('ppo_combined_200k_runs')

    score_data_dict = {'A2C': score_a2c, 'DQN': score_dqn, 'PPO': score_ppo}

    # Min-Max scaling - A2C, DQN and PPO
    min_val_hist_a2c = np.min(score_a2c)
    max_val_hist_a2c = np.max(score_a2c)
    scaled_score_a2c_hist = (score_a2c - min_val_hist_a2c) / (max_val_hist_a2c - min_val_hist_a2c)

    min_val_hist_dqn = np.min(score_dqn)
    max_val_hist_dqn = np.max(score_dqn)
    scaled_score_dqn_hist = (score_dqn - min_val_hist_dqn) / (max_val_hist_dqn - min_val_hist_dqn)

    min_val_hist_ppo = np.min(score_ppo)
    max_val_hist_ppo = np.max(score_ppo)
    scaled_score_ppo_hist = (score_ppo - min_val_hist_ppo) / (max_val_hist_ppo - min_val_hist_ppo)

    # Prepare data for analysis
    single_intersection_200k_score_dict = {key: val[:10] for key, val in score_data_dict.items()}

    # Calculate aggregate metrics
    aggregate_func = lambda x: np.array([MEDIAN(x), IQM(x), MEAN(x), OG(x)])
    aggregate_scores, aggregate_interval_estimates = rly.get_interval_estimates(
        single_intersection_200k_score_dict,
        aggregate_func,
        reps=50000
    )

    # Prepare performance profile data
    score_dict = {key: score_data_dict[key][:3] for key in algorithms}

    # Normalize tau values
    tau_min = np.min(SINGLE_INTERSECTION_200K_TAU)
    tau_max = np.max(SINGLE_INTERSECTION_200K_TAU)
    SINGLE_INTERSECTION_200K_TAU_normalized = ((SINGLE_INTERSECTION_200K_TAU - tau_min) / 
                                             (tau_max - tau_min)) * (new_max - new_min) + new_min

    # Normalize scores
    normalized_score_dict_pf = {}
    for alg, scores in score_dict.items():
        score_min = np.min(scores)
        score_max = np.max(scores)
        normalized_score_dict_pf[alg] = ((scores - score_min) / 
                                        (score_max - score_min)) * (new_max - new_min) + new_min

    # Calculate performance profiles
    score_distributions, score_distributions_cis = rly.create_performance_profile(
        normalized_score_dict_pf, 
        SINGLE_INTERSECTION_200K_TAU_normalized, 
        reps=2000
    )
    avg_score_distributions, avg_score_distributions_cis = rly.create_performance_profile(
        normalized_score_dict_pf, 
        SINGLE_INTERSECTION_200K_TAU_normalized, 
        use_score_distribution=False, 
        reps=2000
    )

    # Print data verification
    print("\nData being sent to performance profile:")
    for alg in algorithms:
        print(f"{alg}: {normalized_score_dict_pf[alg].shape} samples, "
              f"min={np.min(normalized_score_dict_pf[alg])}, "
              f"max={np.max(normalized_score_dict_pf[alg])}")

    # Define difficulty progress metrics
    DP_25 = lambda scores: difficulty_progress(scores, 0.25)
    DP_50 = lambda scores: difficulty_progress(scores, 0.5)
    improvement_prob = lambda scores: np.mean(scores > 1)

    # Print metric values
    print('DIFFICULTY PROGRESS METRICS:')
    for alg in score_data_dict:
        print(f"{alg} DP_25:", DP_25(score_data_dict[alg]))
        print(f"{alg} DP_50:", DP_50(score_data_dict[alg]))
        print(f"{alg} Superhuman Probability:", improvement_prob(score_data_dict[alg]))
        print('---')

    # Generate all plots
    plot_performance_profiles_score_distribution(
        score_distributions, 
        SINGLE_INTERSECTION_200K_TAU_normalized, 
        score_distributions_cis
    )

    plot_aggregate_metrics_mean_median_iqm_og(aggregate_scores, aggregate_interval_estimates)

    plot_score_hist_per_algorithm(scaled_score_a2c_hist, 'A2C')
    plot_score_hist_per_algorithm(scaled_score_dqn_hist, 'DQN')
    plot_score_hist_per_algorithm(scaled_score_ppo_hist, 'PPO')

    plot_performance_profiles_score_distributions_contrast_with_average_score_distribution(
        score_distributions,
        SINGLE_INTERSECTION_200K_TAU_normalized,
        score_distributions_cis,
        avg_score_distributions,
        avg_score_distributions_cis
    )

    plot_probability_of_improvement('A2C', score_data_dict)
    plot_difficulty_progress(improvement_prob, score_data_dict, DP_25, DP_50)


if __name__ == "__main__":
    main()
