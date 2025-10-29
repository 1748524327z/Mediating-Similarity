# perturbation_experiments.py

"""
This script implements and runs the local and global perturbation experiments
described in the paper "Mediating Similarity: An Information-Theoretic Principle of
Reference Behavior".

It is designed to test the hypothesis that a journal's actual reference portfolio
is a synergistically optimized combination for minimizing "cognitive energy"
compared to randomly assembled alternatives.

Required files in the same directory:
- out_adjMatrix.npy: A (N, N) numpy array where Matrix[i, j] is the citation count
                     from journal i to journal j. N is the total number of journals.
- similarity_matrix.npy: A (N, N) numpy array where Matrix[i, j] is the
                         Kullback-Leibler (KL) divergence from journal i to j.
                         Note: The original notebook comment stated this was -entropy(i,j),
                         but the sorting `[::-1]` implies higher values are better (closer).
                         This code assumes higher values in sim_matrix mean more similar.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from tqdm import tqdm
from scipy.stats import entropy

# --- Experiment Parameters ---
# Number of random portfolios to generate for comparison
N_PERTURBATIONS = 1000
# Multiplier for creating the candidate pool.
# Pool size = (num_real_references * CANDIDATE_MULTIPLIER) + num_real_references
# A value of 2 means the pool consists of the real references plus the 2n closest
# un-cited journals, making the total pool size 3n.
CANDIDATE_MULTIPLIER = 2


def calculate_cognitive_energy(journal_id, reference_list, matrix):
    """
    Calculates the cognitive energy for a given journal and its reference list.

    Cognitive Energy (E) is defined as the sum of two KL divergences, representing
    the informational path from the journal's identity to the global landscape via
    its references:
    E = KL(d1 || d2) + KL(d2 || d3)

    Where:
    - d1 (current_row): The journal's own citation distribution (its identity).
    - d2 (ref_dist): The aggregated citation distribution of its references.
    - d3 (total_dist): The overall scientific content distribution (all journals).

    A small smoothing factor (1e-10) is added to prevent division by zero in the
    entropy calculation.

    Args:
        journal_id (int): The index of the focal journal.
        reference_list (list or np.array): A list of indices for the journals
                                            in the reference portfolio.
        matrix (np.array): The full (N, N) adjacency matrix of citations.

    Returns:
        float: The calculated cognitive energy.
    """
    # d3: Overall Scientific Content Distribution (sum of all journal citation vectors)
    total_dist = np.sum(matrix, axis=0)
    # d1: The focal journal's citation distribution
    journal_dist = matrix[journal_id]
    # d2: The aggregated distribution of the provided reference list
    ref_dist = matrix[reference_list, :].sum(axis=0)

    # Add smoothing for numerical stability
    smoothing_alpha = 1e-10
    journal_dist += smoothing_alpha
    ref_dist += smoothing_alpha
    total_dist += smoothing_alpha

    # E = KL(d1 || d2) + KL(d2 || d3)
    energy = entropy(journal_dist, ref_dist) + entropy(ref_dist, total_dist)
    return energy


def plot_results(real_energy, perturbed_energies, journal_name, experiment_type):
    """
    Generates and saves a publication-quality plot of the energy distribution.

    Args:
        real_energy (float): The cognitive energy of the actual reference portfolio.
        perturbed_energies (np.array): An array of energies from the perturbed portfolios.
        journal_name (str): The name of the journal being analyzed (for the title).
        experiment_type (str): 'local' or 'global', for the output filename.
    """
    mean_perturbed_energy = np.mean(perturbed_energies)

    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        plt.style.use('seaborn-whitegrid')

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 16,
        "mathtext.fontset": "cm",
    })

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.histplot(perturbed_energies, kde=True, stat='density',
                 color='lightsteelblue', alpha=0.7, edgecolor='black',
                 linewidth=0.5, ax=ax)

    ax.axvline(real_energy, color='crimson', linestyle='--', linewidth=2.5,
               label=f'Actual Energy = {real_energy:.2f}')
    ax.axvline(mean_perturbed_energy, color='blue', linestyle='--', linewidth=2.5,
               label=f'Mean Perturbed Energy = {mean_perturbed_energy:.2f}')

    title_prefix = "Global" if experiment_type == 'global' else "Local"
    ax.set_title(f'{title_prefix} Perturbation Cognitive Energy Distribution for {journal_name}',
                 fontsize=16, pad=20)
    ax.set_xlabel('Cognitive Energy', fontsize=14)
    ax.set_ylabel('Density', fontsize=14)

    ax.legend(fontsize=12, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', linestyle='--', linewidth=0.5, color='gray')
    ax.grid(False, axis='x')

    plt.tight_layout()
    filename = f'Cognitive_Energy_Distribution_{experiment_type}_{journal_name.replace(" ", "_")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Plot saved as {filename}")


def run_perturbation_experiment(journal_id, journal_name, adj_matrix, sim_matrix):
    """
    Main function to run both local and global perturbation experiments for a journal.
    """
    print(f"\n--- Starting Perturbation Experiments for Journal: {journal_name} (ID: {journal_id}) ---")

    # 1. Identify the journal's actual reference list
    real_references = np.nonzero(adj_matrix[journal_id])[0]
    num_real_references = len(real_references)

    if num_real_references == 0:
        print(f"Journal {journal_id} has no citations. Skipping experiments.")
        return

    print(f"Found {num_real_references} unique cited journals.")

    # 2. Calculate the cognitive energy of the actual reference portfolio
    real_energy = calculate_cognitive_energy(journal_id, real_references, adj_matrix)
    print(f"Cognitive Energy of Actual Portfolio (E_real): {real_energy:.4f}")

    # 3. Construct the candidate pool for perturbations
    # The pool consists of the most similar journals + the actual references.
    journal_similarities = sim_matrix[journal_id, :]
    # Sort by similarity (descending, as higher value = more similar)
    most_similar_indices = np.argsort(journal_similarities)[::-1]

    candidate_pool_size = num_real_references * CANDIDATE_MULTIPLIER
    real_references_set = set(real_references)

    # Add the 2n closest un-cited journals to the pool
    closest_uncited = []
    for idx in most_similar_indices:
        if len(closest_uncited) >= candidate_pool_size:
            break
        if idx != journal_id and idx not in real_references_set:
            closest_uncited.append(idx)
    
    # The final pool contains the real references and the closest un-cited ones
    candidate_pool = list(real_references) + closest_uncited

    if not candidate_pool:
        print("Error: Could not build a valid candidate pool. Check data or parameters.")
        return

    print(f"Candidate pool constructed with {len(candidate_pool)} journals.")

    # --- 4. Run LOCAL Perturbation Experiment ---
    print(f"\nRunning {N_PERTURBATIONS} LOCAL perturbations (swapping 10%)...")
    local_perturbed_energies = []
    # Number of references to swap = 10% of the real list, with a minimum of 1
    k_swap = max(1, num_real_references // 10)

    for _ in tqdm(range(N_PERTURBATIONS), desc="Local Perturbation"):
        perturbed_refs = list(real_references)
        
        # Ensure k does not exceed available list sizes
        actual_k = min(k_swap, len(perturbed_refs), len(candidate_pool))
        
        # Randomly select k references to swap out from the real list
        refs_to_swap_out = random.sample(perturbed_refs, actual_k)
        
        # To ensure we don't swap in a reference that is already there,
        # we sample from candidates that are not in the current list.
        eligible_swap_in = [ref for ref in candidate_pool if ref not in perturbed_refs]
        refs_to_swap_in = random.sample(eligible_swap_in, actual_k)

        # Perform the swap
        for ref in refs_to_swap_out:
            perturbed_refs.remove(ref)
        perturbed_refs.extend(refs_to_swap_in)
        
        energy = calculate_cognitive_energy(journal_id, perturbed_refs, adj_matrix)
        local_perturbed_energies.append(energy)
    
    local_perturbed_energies = np.array(local_perturbed_energies)
    local_percentile = np.sum(real_energy < local_perturbed_energies) / len(local_perturbed_energies) * 100
    
    print("\n--- LOCAL Experiment Results ---")
    print(f"Mean perturbed energy: {np.mean(local_perturbed_energies):.4f}")
    print(f"Actual energy ({real_energy:.4f}) is lower than {local_percentile:.2f}% of local perturbations.")
    print(f"Number of references swapped per perturbation: {k_swap}")
    plot_results(real_energy, local_perturbed_energies, journal_name, 'local')

    # --- 5. Run GLOBAL Perturbation Experiment ---
    print(f"\nRunning {N_PERTURBATIONS} GLOBAL perturbations (full resampling)...")
    global_perturbed_energies = []

    for _ in tqdm(range(N_PERTURBATIONS), desc="Global Perturbation"):
        # Create a new portfolio by sampling n journals from the candidate pool
        perturbed_refs = random.sample(candidate_pool, num_real_references)
        energy = calculate_cognitive_energy(journal_id, perturbed_refs, adj_matrix)
        global_perturbed_energies.append(energy)
        
    global_perturbed_energies = np.array(global_perturbed_energies)
    global_percentile = np.sum(real_energy < global_perturbed_energies) / len(global_perturbed_energies) * 100

    print("\n--- GLOBAL Experiment Results ---")
    print(f"Mean perturbed energy: {np.mean(global_perturbed_energies):.4f}")
    print(f"Actual energy ({real_energy:.4f}) is lower than {global_percentile:.2f}% of global perturbations.")
    plot_results(real_energy, global_perturbed_energies, journal_name, 'global')


if __name__ == '__main__':
    # --- Data Loading ---
    try:
        # Adjacency Matrix: Matrix[i, j] = citation count from journal i to j
        adj_matrix = np.load("out_adjMatrix.npy")
        # Similarity Matrix: Matrix[i, j] = similarity score between i and j
        sim_matrix = np.load("similarity_matrix.npy")
        print("Data loaded successfully!")
        print(f"Adjacency matrix shape: {adj_matrix.shape}")
        print(f"Similarity matrix shape: {sim_matrix.shape}")
    except FileNotFoundError:
        print("Error: Ensure 'out_adjMatrix.npy' and 'similarity_matrix.npy' are in the same directory.")
        exit()

    # --- Experiment Execution ---
    # Define the journal ID and name to run the experiments on.
    # In your notebook, you used ID 2 and the name 'Cell'.
    # You can change these values to test other journals.
    TARGET_JOURNAL_ID = 2
    TARGET_JOURNAL_NAME = 'Cell' 
    
    run_perturbation_experiment(
        journal_id=TARGET_JOURNAL_ID,
        journal_name=TARGET_JOURNAL_NAME,
        adj_matrix=adj_matrix,
        sim_matrix=sim_matrix
    )