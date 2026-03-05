import gymnasium as gym
import numpy as np
import time


############################################################
# LOAD KEYFRAMES FROM FILE
############################################################

def load_keyframes(path="best_keyframes_FINAL.txt"):
    with open(path, "r") as f:
        lines = f.read().strip().splitlines()

    k = int(lines[0])
    individual = []

    for line in lines[1:k + 1]:
        values = [float(v) for v in line.split(",")]
        individual.append(np.array(values))

    return individual, k


############################################################
# SIMULATE AND RENDER
############################################################

def simulate(individual, k, n_episodes=3, slow_motion=False):
    env = gym.make("HalfCheetah-v5", render_mode="human")

    for episode in range(n_episodes):
        observation, _ = env.reset()

        keyframe_index = 0
        remaining_steps = int(individual[keyframe_index][-1])
        episode_reward = 0
        step = 0

        print(f"\n--- Episode {episode + 1} ---")

        while True:
            action = individual[keyframe_index][:-1]
            observation, reward, terminated, truncated, _ = env.step(action)

            episode_reward += reward
            remaining_steps -= 1
            step += 1

            # Print keyframe transitions
            if remaining_steps == 0:
                prev = keyframe_index
                keyframe_index = (keyframe_index + 1) % k
                remaining_steps = int(individual[keyframe_index][-1])
                print(f"  Step {step:4d} | Keyframe {prev} → {keyframe_index} | Cumulative reward: {episode_reward:.2f}")

            if slow_motion:
                time.sleep(0.02)  # ~50 fps cap for easier viewing

            if terminated or truncated:
                break

        print(f"  Episode {episode + 1} total reward: {episode_reward:.2f}")

    env.close()


############################################################
# MAIN
############################################################

if __name__ == "__main__":
    individual, k = load_keyframes("best_keyframes.txt")

    print(f"Loaded {k} keyframes:")
    for i, kf in enumerate(individual):
        torques = kf[:6]
        duration = int(kf[6])
        print(f"  Keyframe {i}: torques=[{', '.join(f'{t:.2f}' for t in torques)}]  duration={duration} steps")

    print("\nStarting visualization (3 episodes)...")
    simulate(individual, k, n_episodes=3, slow_motion=True)