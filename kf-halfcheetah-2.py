import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

############################################################
# PARAMETERS (adjust these for experiments)
############################################################

POP_SIZE = 100
GENERATIONS = 200
K = 8

TOURNAMENT_SIZE = 3
MUTATION_RATE = 0.2

TORQUE_MIN = -1.0
TORQUE_MAX = 1.0

DURATION_MIN = 5
DURATION_MAX = 60

ELITE_SIZE = 5
N_WORKERS = cpu_count()  # parallelize across all CPU cores


############################################################
# INITIALIZATION
############################################################

def random_individual():
    individual = []
    for _ in range(K):
        torques = np.random.uniform(TORQUE_MIN, TORQUE_MAX, 6)
        duration = np.random.randint(DURATION_MIN, DURATION_MAX)
        keyframe = np.append(torques, duration)
        individual.append(keyframe)
    return individual


def initialize_population():
    return [random_individual() for _ in range(POP_SIZE)]


############################################################
# FITNESS FUNCTION
############################################################
# Top-level function required for multiprocessing pickling.

def evaluate_individual(individual):
    """Evaluate a single individual in its own env instance."""
    env = gym.make("HalfCheetah-v5")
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

    env.close()
    return episode_reward


def evaluate_population(population):
    """Evaluate entire population in parallel."""
    with Pool(processes=N_WORKERS) as pool:
        fitness = pool.map(evaluate_individual, population)
    return fitness


############################################################
# PARENT SELECTION METHODS
############################################################

def tournament_selection(population, fitness):
    candidates = random.sample(range(len(population)), TOURNAMENT_SIZE)
    best = max(candidates, key=lambda c: fitness[c])
    return population[best]


def roulette_selection(population, fitness):
    # Shift fitness to be non-negative (handles negative rewards)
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
############################################################

def crossover(parent1, parent2):
    point = random.randint(1, K - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


############################################################
# MUTATION
############################################################

def mutate(individual):
    for keyframe in individual:
        # Vectorized torque mutation: generate mask and noise in one shot
        mask = np.random.random(6) < MUTATION_RATE
        noise = np.random.normal(0, 0.2, 6)
        keyframe[:6] = np.clip(keyframe[:6] + mask * noise, TORQUE_MIN, TORQUE_MAX)

        if random.random() < MUTATION_RATE:
            keyframe[6] = np.clip(
                keyframe[6] + random.randint(-5, 5), DURATION_MIN, DURATION_MAX
            )
    return individual


############################################################
# SURVIVOR SELECTION METHODS
############################################################

def elitism_survival(old_pop, old_fit, children, child_fitness):
    """
    Keeps top ELITE_SIZE parents, then fills with best children.
    Reuses already-computed fitness — no re-evaluation.
    """
    sorted_parent_idx = np.argsort(old_fit)[::-1]
    elites = [old_pop[i] for i in sorted_parent_idx[:ELITE_SIZE]]

    # Fill remaining slots with best children
    n_needed = POP_SIZE - ELITE_SIZE
    sorted_child_idx = np.argsort(child_fitness)[::-1]
    best_children = [children[i] for i in sorted_child_idx[:n_needed]]

    return elites + best_children


def truncation_survival(old_pop, old_fit, children, child_fitness):
    """
    Combines parents + children using pre-computed fitness — no re-evaluation.
    """
    combined = old_pop + children
    combined_fitness = list(old_fit) + list(child_fitness)
    sorted_indices = np.argsort(combined_fitness)[::-1]
    return [combined[i] for i in sorted_indices[:POP_SIZE]]


############################################################
# CHILD GENERATION
############################################################

def generate_children(population, fitness, parent_method):
    children = []
    select = tournament_selection if parent_method == "tournament" else roulette_selection

    # Generate exactly POP_SIZE children
    while len(children) < POP_SIZE:
        p1 = select(population, fitness)
        p2 = select(population, fitness)
        c1, c2 = crossover(p1, p2)
        children.append(mutate(c1))
        if len(children) < POP_SIZE:
            children.append(mutate(c2))

    return children


############################################################
# EVOLUTIONARY ALGORITHM
############################################################

def evolutionary_algorithm(parent_method="tournament", survival_method="elitism"):
    population = initialize_population()
    best_rewards = []
    best_individual = None
    best_fitness = -float("inf")

    for generation in range(GENERATIONS):
        # Evaluate population in parallel
        fitness = evaluate_population(population)

        gen_best_idx = int(np.argmax(fitness))
        gen_best = fitness[gen_best_idx]

        if gen_best > best_fitness:
            best_fitness = gen_best
            best_individual = population[gen_best_idx]

        best_rewards.append(gen_best)
        print(f"{parent_method}+{survival_method} | Gen {generation:02d} | Best: {gen_best:.2f} | Workers: {N_WORKERS}")

        # Generate and evaluate children (also in parallel)
        children = generate_children(population, fitness, parent_method)
        child_fitness = evaluate_population(children)

        # Survivor selection — no redundant re-evaluation
        if survival_method == "elitism":
            population = elitism_survival(population, fitness, children, child_fitness)
        elif survival_method == "truncation":
            population = truncation_survival(population, fitness, children, child_fitness)

    return best_individual, best_rewards


############################################################
# SAVE BEST KEYFRAMES
############################################################

def save_keyframes(individual):
    with open("best_keyframes.txt", "w") as f:
        f.write(str(K) + "\n")
        for kf in individual:
            f.write(",".join([str(v) for v in kf]) + "\n")


############################################################
# PLOT CONVERGENCE
############################################################

def plot_rewards(results):
    for label, rewards in results.items():
        plt.plot(rewards, label=label)
    plt.xlabel("Generation")
    plt.ylabel("Episode Reward")
    plt.title("EA Convergence Comparison")
    plt.legend()
    plt.savefig("ea_convergence_plot.png", dpi=300)
    plt.show()


############################################################
# MAIN PROGRAM
############################################################

if __name__ == "__main__":
    experiments = [
        ("tournament", "elitism"),
        ("tournament", "truncation"),
        ("roulette", "elitism"),
        ("roulette", "truncation"),
    ]

    results = {}
    best_solution = None
    best_reward = -float("inf")

    for parent, survival in experiments:
        solution, rewards = evolutionary_algorithm(parent, survival)
        results[f"{parent}+{survival}"] = rewards

        if max(rewards) > best_reward:
            best_reward = max(rewards)
            best_solution = solution

    print("\nBest reward achieved:", best_reward)
    save_keyframes(best_solution)
    plot_rewards(results)