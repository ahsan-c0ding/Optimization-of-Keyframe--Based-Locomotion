import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt


############################################################
# PARAMETERS (can be adjusted for experimentation)
############################################################

POP_SIZE = 30          # Number of chromosomes in population
GENERATIONS = 40       # Number of evolutionary generations
K = 5                  # Number of keyframes in each chromosome
TOURNAMENT_SIZE = 3    # Tournament size for parent selection
MUTATION_RATE = 0.1    # Probability of mutation per gene

TORQUE_MIN = -1.0      # Torque limits
TORQUE_MAX = 1.0

DURATION_MIN = 5       # Duration limits (timesteps)
DURATION_MAX = 60


############################################################
# INITIALIZATION
############################################################
# Each chromosome is a sequence of keyframes
# Each keyframe contains:
#   - 6 torque values
#   - 1 duration value

def random_individual():

    individual = []

    for _ in range(K):

        torques = np.random.uniform(TORQUE_MIN, TORQUE_MAX, 6)
        duration = np.random.randint(DURATION_MIN, DURATION_MAX)

        keyframe = np.append(torques, duration)
        individual.append(keyframe)

    return individual


def initialize_population():

    population = []

    for _ in range(POP_SIZE):
        population.append(random_individual())

    return population


############################################################
# FITNESS FUNCTION
############################################################
# Runs the keyframe sequence in the HalfCheetah environment
# and returns the total episode reward.

def evaluate(individual, env):

    observation, info = env.reset()

    keyframe_index = 0
    remaining_steps = int(individual[keyframe_index][-1])

    episode_reward = 0

    while True:

        action = individual[keyframe_index][:-1]

        observation, reward, terminated, truncated, info = env.step(action)

        episode_reward += reward

        remaining_steps -= 1

        # Move to next keyframe when duration expires
        if remaining_steps == 0:

            keyframe_index = (keyframe_index + 1) % K
            remaining_steps = int(individual[keyframe_index][-1])

        # Stop episode when environment terminates
        if terminated or truncated:
            break

    return episode_reward


############################################################
# PARENT SELECTION
############################################################
# Tournament selection is used to choose parents.
# The best individual among randomly chosen candidates wins.

def tournament_selection(population, fitness):

    candidates = random.sample(range(len(population)), TOURNAMENT_SIZE)

    best = candidates[0]

    for c in candidates:
        if fitness[c] > fitness[best]:
            best = c

    return population[best]


############################################################
# CROSSOVER
############################################################
# Single-point crossover performed at the keyframe level.
# The child inherits part of its motion cycle from each parent.

def crossover(parent1, parent2):

    point = random.randint(1, K-1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2


############################################################
# MUTATION
############################################################
# Gaussian noise is applied to torque values.
# Durations are randomly adjusted.

def mutate(individual):

    for keyframe in individual:

        # mutate torque values
        for i in range(6):

            if random.random() < MUTATION_RATE:

                keyframe[i] += np.random.normal(0, 0.2)
                keyframe[i] = np.clip(keyframe[i], TORQUE_MIN, TORQUE_MAX)

        # mutate duration
        if random.random() < MUTATION_RATE:

            keyframe[6] += random.randint(-5, 5)
            keyframe[6] = np.clip(keyframe[6], DURATION_MIN, DURATION_MAX)

    return individual


############################################################
# SURVIVAL SELECTION
############################################################
# Elitism keeps the best individuals in the population.

def survival_selection(population, fitness):

    sorted_indices = np.argsort(fitness)[::-1]

    new_population = []

    for i in range(POP_SIZE):
        new_population.append(population[sorted_indices[i]])

    return new_population


############################################################
# EVOLUTIONARY ALGORITHM LOOP
############################################################

def evolutionary_algorithm():

    env = gym.make("HalfCheetah-v5")

    population = initialize_population()

    best_rewards = []

    best_individual = None
    best_fitness = -float("inf")

    for generation in range(GENERATIONS):

        # Evaluate fitness of each chromosome
        fitness = [evaluate(ind, env) for ind in population]

        # Track the best solution found so far
        gen_best = max(fitness)

        if gen_best > best_fitness:
            best_fitness = gen_best
            best_individual = population[fitness.index(gen_best)]

        best_rewards.append(gen_best)

        print(f"Generation {generation} | Best Reward: {gen_best}")

        ################################################
        # Create next generation
        ################################################

        new_population = []

        while len(new_population) < POP_SIZE:

            parent1 = tournament_selection(population, fitness)
            parent2 = tournament_selection(population, fitness)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutate(child1)
            child2 = mutate(child2)

            new_population.append(child1)
            new_population.append(child2)

        population = new_population[:POP_SIZE]

    env.close()

    return best_individual, best_rewards


############################################################
# SAVE BEST KEYFRAMES
############################################################

def save_keyframes(individual):

    with open("best_keyframes.txt", "w") as f:

        f.write(str(K) + "\n")

        for kf in individual:

            line = ",".join([str(v) for v in kf])
            f.write(line + "\n")


############################################################
# PLOT CONVERGENCE GRAPH
############################################################

def plot_rewards(rewards):

    plt.plot(rewards)

    plt.xlabel("Generation")
    plt.ylabel("Episode Reward")
    plt.title("Evolutionary Algorithm Convergence")
    plt.savefig("fitness_plot.png" ,dpi=300)
    plt.show()


############################################################
# MAIN PROGRAM
############################################################

if __name__ == "__main__":

    best_solution, reward_history = evolutionary_algorithm()

    print("\nBest reward achieved:", max(reward_history))

    save_keyframes(best_solution)

    plot_rewards(reward_history)