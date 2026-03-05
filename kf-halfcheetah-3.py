import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

############################################################
# PARAMETERS
############################################################

POP_SIZE = 50
GENERATIONS = 200
K = 5   # Must match the seed keyframes below

TOURNAMENT_SIZE = 5
MUTATION_RATE = 0.15

TORQUE_MIN = -1.0
TORQUE_MAX = 1.0

DURATION_MIN = 5
DURATION_MAX = 60
     
ELITE_SIZE = 5
N_EVALS = 3
N_WORKERS = cpu_count()

############################################################
# SEED KEYFRAMES (from assignment starter code kf-halfcheetah.py)
# These serve as the "known decent solution" to bootstrap from.
############################################################

SEED_KEYFRAMES = [
    np.array([-0.10,  0.05, -0.08,  0.12, -0.06,  0.03, 25]),
    np.array([ 0.20, -0.15,  0.30, -0.10,  0.25, -0.05, 40]),
    np.array([ 0.80, -0.40,  0.60, -0.30,  0.50, -0.20, 15]),
    np.array([ 0.50, -0.20,  0.40, -0.15,  0.30, -0.10, 20]),
    np.array([ 0.10,  0.00, -0.10,  0.05, -0.05,  0.02, 30]),
]


############################################################
# INITIALIZATION
# Strategy: half the population = mutated copies of seed,
#           half = fully random. This gives a good starting
#           point while preserving diversity.
############################################################

def random_individual():
    return [
        np.append(np.random.uniform(TORQUE_MIN, TORQUE_MAX, 6),
                  np.random.randint(DURATION_MIN, DURATION_MAX))
        for _ in range(K)
    ]


def seed_individual(noise_std=0.2):
    """
    Create a mutated copy of the seed keyframes.
    noise_std controls how far each copy drifts from the seed.
    """
    individual = []
    for kf in SEED_KEYFRAMES:
        new_kf = kf.copy().astype(float)
        # Perturb torques
        new_kf[:6] = np.clip(new_kf[:6] + np.random.normal(0, noise_std, 6),
                             TORQUE_MIN, TORQUE_MAX)
        # Perturb duration
        new_kf[6] = np.clip(new_kf[6] + random.randint(-8, 8),
                            DURATION_MIN, DURATION_MAX)
        individual.append(new_kf)
    return individual


def initialize_population():
    n_seeded = POP_SIZE // 2
    n_random = POP_SIZE - n_seeded

    # Seeded individuals: varying noise levels so they spread out
    seeded = []
    for i in range(n_seeded):
        noise = 0.1 + 0.4 * (i / n_seeded)   # noise 0.1 → 0.5
        seeded.append(seed_individual(noise_std=noise))

    random_inds = [random_individual() for _ in range(n_random)]
    return seeded + random_inds


############################################################
# FITNESS
############################################################

def evaluate_individual(individual):
    rewards = []
    env = gym.make("HalfCheetah-v5")
    for _ in range(N_EVALS):
        observation, _ = env.reset()
        keyframe_index = 0
        remaining_steps = int(individual[keyframe_index][-1])
        episode_reward = 0
        while True:
            action = individual[keyframe_index][:-1]
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            remaining_steps -= 1
            if remaining_steps == 0:
                keyframe_index = (keyframe_index + 1) % K
                remaining_steps = int(individual[keyframe_index][-1])
            if terminated or truncated:
                break
        rewards.append(episode_reward)
    env.close()
    return float(np.mean(rewards))


def evaluate_population(population):
    with Pool(processes=N_WORKERS) as pool:
        return pool.map(evaluate_individual, population)


############################################################
# SELECTION
############################################################

def tournament_selection(population, fitness):
    candidates = random.sample(range(len(population)), TOURNAMENT_SIZE)
    best = max(candidates, key=lambda c: fitness[c])
    return population[best]


def roulette_selection(population, fitness):
    min_f = min(fitness)
    shifted = [f - min_f + 1e-6 for f in fitness]
    total = sum(shifted)
    probs = [f / total for f in shifted]
    r = random.random()
    cumulative = 0
    for i, p in enumerate(probs):
        cumulative += p
        if r <= cumulative:
            return population[i]
    return population[-1]


############################################################
# CROSSOVER
#
# TWO crossover operators:
#
# 1. keyframe_crossover (original): single split point at the
#    keyframe level. Fast but destroys timing relationships
#    as discussed — included for comparison.
#
# 2. uniform_crossover (recommended): for every individual
#    torque and duration value, randomly choose which parent
#    it comes from. This preserves per-joint relationships
#    better than splicing whole keyframe halves, since each
#    joint's torque pattern stays more coherent.
############################################################

def keyframe_crossover(parent1, parent2):
    """Single-point crossover at keyframe boundary."""
    point = random.randint(1, K - 1)
    return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]


def uniform_crossover(parent1, parent2):
    """
    Uniform crossover at the individual parameter level.
    For each value in each keyframe, flip a coin to decide
    which parent contributes it. Produces children that are
    genuine blends rather than half-A-half-B splits.
    """
    child1, child2 = [], []
    for kf1, kf2 in zip(parent1, parent2):
        new_kf1 = kf1.copy()
        new_kf2 = kf2.copy()
        for i in range(len(kf1)):
            if random.random() < 0.5:
                new_kf1[i], new_kf2[i] = new_kf2[i], new_kf1[i]
        child1.append(new_kf1)
        child2.append(new_kf2)
    return child1, child2


############################################################
# MUTATION — adaptive decay
############################################################

def mutate(individual, generation, max_generations):
    progress = generation / max_generations
    noise_std = 0.5 * (1.0 - 0.8 * progress)
    rate = MUTATION_RATE * (1.0 + (1.0 - progress))

    for keyframe in individual:
        mask = np.random.random(6) < rate
        noise = np.random.normal(0, noise_std, 6)
        keyframe[:6] = np.clip(keyframe[:6] + mask * noise, TORQUE_MIN, TORQUE_MAX)
        if random.random() < rate:
            keyframe[6] = np.clip(
                keyframe[6] + random.randint(-8, 8), DURATION_MIN, DURATION_MAX
            )
    return individual


############################################################
# SURVIVOR SELECTION
############################################################

def elitism_survival(old_pop, old_fit, children, child_fitness, hall_of_fame):
    new_pop = [hall_of_fame]
    sorted_parents = np.argsort(old_fit)[::-1]
    for i in sorted_parents[:ELITE_SIZE - 1]:
        new_pop.append(old_pop[i])
    n_needed = POP_SIZE - ELITE_SIZE
    sorted_children = np.argsort(child_fitness)[::-1]
    for i in sorted_children[:n_needed]:
        new_pop.append(children[i])
    return new_pop


def truncation_survival(old_pop, old_fit, children, child_fitness, hall_of_fame):
    combined = [hall_of_fame] + old_pop + children
    combined_fitness = [max(old_fit)] + list(old_fit) + list(child_fitness)
    sorted_indices = np.argsort(combined_fitness)[::-1]
    seen = set()
    new_pop = []
    for i in sorted_indices:
        uid = id(combined[i])
        if uid not in seen:
            seen.add(uid)
            new_pop.append(combined[i])
        if len(new_pop) == POP_SIZE:
            break
    return new_pop


############################################################
# CHILD GENERATION
############################################################

def generate_children(population, fitness, parent_method, crossover_method,
                      generation, max_generations):
    children = []
    select = tournament_selection if parent_method == "tournament" else roulette_selection
    cross = uniform_crossover if crossover_method == "uniform" else keyframe_crossover

    while len(children) < POP_SIZE:
        p1 = select(population, fitness)
        p2 = select(population, fitness)
        c1, c2 = cross(p1, p2)
        children.append(mutate(c1, generation, max_generations))
        if len(children) < POP_SIZE:
            children.append(mutate(c2, generation, max_generations))
    return children


############################################################
# EVOLUTIONARY ALGORITHM
############################################################

def evolutionary_algorithm(parent_method="tournament", survival_method="elitism",
                            crossover_method="uniform"):

    # Seed population from the starter keyframes
    population = initialize_population()

    hall_of_fame = None
    hall_of_fame_fitness = -float("inf")
    running_best = []
    gen_best_log = []

    for generation in range(GENERATIONS):
        fitness = evaluate_population(population)

        gen_best_idx = int(np.argmax(fitness))
        if fitness[gen_best_idx] > hall_of_fame_fitness:
            hall_of_fame_fitness = fitness[gen_best_idx]
            hall_of_fame = [kf.copy() for kf in population[gen_best_idx]]

        running_best.append(hall_of_fame_fitness)
        gen_best_log.append(fitness[gen_best_idx])

        print(
            f"{parent_method}+{survival_method}+{crossover_method} | "
            f"Gen {generation:03d} | "
            f"Gen best: {fitness[gen_best_idx]:8.2f} | "
            f"All-time best: {hall_of_fame_fitness:8.2f}"
        )

        children = generate_children(population, fitness, parent_method,
                                     crossover_method, generation, GENERATIONS)
        child_fitness = evaluate_population(children)

        if survival_method == "elitism":
            population = elitism_survival(population, fitness, children,
                                          child_fitness, hall_of_fame)
        elif survival_method == "truncation":
            population = truncation_survival(population, fitness, children,
                                             child_fitness, hall_of_fame)

    return hall_of_fame, running_best, gen_best_log


############################################################
# SAVE / PLOT
############################################################

def save_keyframes(individual, path="best_keyframes_FINAL.txt"):
    with open(path, "w") as f:
        f.write(str(K) + "\n")
        for kf in individual:
            f.write(",".join([str(v) for v in kf]) + "\n")
    print(f"Saved best keyframes to {path}")


def plot_rewards(results):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for label, (running, noisy) in results.items():
        axes[0].plot(running, label=label)
        axes[1].plot(noisy, label=label, alpha=0.6)

    axes[0].set_title("All-time Best (Hall of Fame)")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Avg Episode Reward")
    axes[0].legend(fontsize=7)

    axes[1].set_title("Per-generation Best (noisy)")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Avg Episode Reward")
    axes[1].legend(fontsize=7)

    plt.tight_layout()
    plt.savefig("ea_convergence_plot_v5.png", dpi=300)
    plt.show()


############################################################
# MAIN
############################################################

if __name__ == "__main__":

    # All 4 required combinations + uniform crossover variants for comparison
    experiments = [
        ("tournament", "elitism",    "uniform"),
        ("tournament", "truncation", "uniform"),
        ("roulette",   "elitism",    "uniform"),
        ("roulette",   "truncation", "uniform"),
        # Keyframe crossover variants kept for the comparison report removed for final 200 generation training
        #("tournament", "elitism",    "keyframe"),
        #("roulette",   "elitism",    "keyframe"),
    ]

    results = {}
    best_solution = None
    best_reward = -float("inf")

    for parent, survival, crossover in experiments:
        solution, running_best, gen_best = evolutionary_algorithm(
            parent, survival, crossover
        )
        label = f"{parent}+{survival}+{crossover}"
        results[label] = (running_best, gen_best)

        if max(running_best) > best_reward:
            best_reward = max(running_best)
            best_solution = solution

    print("\nBest reward achieved:", best_reward)
    save_keyframes(best_solution)
    plot_rewards(results)