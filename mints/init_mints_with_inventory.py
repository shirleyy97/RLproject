import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mints.fuel_cycles import PHWR

# ---------------------------------------------------------------------------------------------------
# Integrated Mass Balance Environment (MINTs + RL)
# Simulates a realistic operating facility by using a valid starting state.
# It runs the simulation for 5 weeks so that the facility actually contains material before RL begins.
# ---------------------------------------------------------------------------------------------------
class MassBalanceEnv:
    """
    MINTs-Linked Environment:
    - Sensor A: Represents the real-time inventory in MINTs 'conversion_1'.
    - Sensor B: Represents the cumulative mass that successfully reached the next stage.
    - Action: RL agent decides how many kg to divert during the week's processing.
    """
    
    diversion_actions = np.array([2.0, 1.75, 1.5, 1.0, 0.5, 0.1, 0.0], dtype=float)
    
    def __init__(self, detection_bounds=(86, 114)):
        """
        Initialize the env with specific detection bounds.
        """
        self.detection_bounds = detection_bounds
        self.time_limit = 10  # weekly steps, what is an appropriate operating time?
        self.reset()

    def _get_mints_inventory(self):
        """
        This function looks inside the MINTS conversion facility's receiving Material Balance Area (MBA). 
        This MBA manages the flow of incoming UO2/material drums. Each item represents one physical container of 
        material; a drum of UO2 material. 

        The receiving area calculates its total inventory (the current total mass of all material) by adding together
        the weights of all material drums currently stored there. 
        """
        facility = self.fuel_cycle.facilities['conversion_1']
        # Summing weight of all drums currently in the receiving MBA
        return sum(item.weight for item in facility.receiving_mba.items)

    def reset(self):
        """
        Reset the env and initialize a new MINTS fuel-cycle simulation.

        The facility operates normally before the RL agent begins making diversion decisions. This ensures 
        that the simulation starts from a physically realistic, non-empty state.
        """
        # Initialize a new MINTs simulation
        self.fuel_cycle = PHWR()
        
        """
        Tracking inventory changes.
        - Each drum is treated as a separate countable container; discrete units. 
        - It has a defined mass, 50 kg. Adding or removing a drum changes the total inventory by a predictable amount.
             Does MINTS add variability around the avg. drum weight?   
        - MINTS keeps a list of all drums in each area and weights are added to get the total inventory. 
        """
        # Override default config; set the avg mass of material per drum to 50 kg 
        self.fuel_cycle.facility_configs['conversion_1']['drum_weight_mean_kg'] = 50
        
        # Initialize simulation clocks
        # sim_time: absolute simulator time used by SimPy/MINTS
        # time: counts the number of agent decision steps taken
        self.sim_time = 0 
        self.time = 0

        # Facility operates normally for 5 accounting periods (weeks) before the RL agent starts
        for _ in range(5):
            self.fuel_cycle.run_simulation(self.sim_time + 1)
            self.sim_time += 1

        # Update sensors based on actual material 
        self.sensor_A = self._get_mints_inventory()
        self.sensor_B = 0.0 

        # Return the initial noisy observation presented to the RL agent
        return self._observe()

    def _observe(self):
        """
        Return noisy sensor readings based on platform scale ITVs.
        """
        uncertainty_fraction = 0.0007 
        noisy_A = self.sensor_A * (1 + np.random.normal(0, uncertainty_fraction))
        noisy_B = self.sensor_B * (1 + np.random.normal(0, uncertainty_fraction))
        return np.array([noisy_A, noisy_B], dtype=np.float32)

    def step(self, diversion_amount):
        """
        Advance the simulation by one week and apply the diversion action.
        """
        # 1. Advance simulation.
        self.fuel_cycle.run_simulation(self.sim_time + 1)
        self.sim_time += 1
        
        """
        Flow calculation 

        sensor_A = inventory at the start of the week
        current_inv = inventory at the end of the week (after MINTS moves some material)
        Flow = how much mass left the receiving MBA during the week; total mass moved 
        """
        # 2. Calculate how much material moved through the facility. 
        current_inv = self._get_mints_inventory() 
        flow = max(0, self.sensor_A - current_inv)
        
        # 3. Apply Diversion Logic
        diverted = min(diversion_amount, flow)
        self.sensor_A = current_inv
        self.sensor_B += (flow - diverted)
        
        # 4. Observation and Detection
        obs = self._observe()
        noisy_total = obs[0] + obs[1]
        detected = not (self.detection_bounds[0] <= noisy_total <= self.detection_bounds[1])
        
        # 5. Termination check
        total_mass = self.sensor_A + self.sensor_B
        done = self.time >= self.time_limit or detected or total_mass <= 0.0
        
        return obs, detected, done, total_mass, diverted
    
    def get_num_drums(self):
        return len(self.fuel_cycle.facilities['conversion_1'].receiving_mba.items)

# ----------------------------------------------------------------
# RL Components 
# ----------------------------------------------------------------

mass_bins = np.array([
    83.7, 84.7, 85.2, 85.6, 85.75, 85.8, 85.85, 85.9, 85.95, 
    86.0, 86.05, 86.1, 86.15, 86.2, 86.5, 87.0, 88.0, 90.0, 
    95.0, 97.0, 99.0, 102.0], dtype=float)

bin_labels = [
    '83.7-84.7', '84.7-85.2', '85.2-85.6', '85.6-85.75', '85.75-85.8',
    '85.8-85.85', '85.85-85.9', '85.9-85.95', '85.95-86.0',
    '86.0-86.05', '86.05-86.1', '86.1-86.15', '86.15-86.2',
    '86.2-86.5', '86.5-87.0', '87.0-88.0', '88.0-90.0',
    '90.0-95.0', '95.0-97.0', '97.0-99.0', '99.0-102.0', '>102']

def total_mass_to_bin(noisy_total):
    """
    Map continous mass reading to discrete state bin.
    """
    idx = np.digitize(noisy_total, mass_bins) - 1
    return int(np.clip(idx, 0, len(bin_labels) - 1))

def compute_reward(sensor_A, sensor_B, diverted, detected, lower_bound=86.0, penalty=200.0):
    total_mass = sensor_A + sensor_B
    safe_margin = 5.0
    risk_factor = max(0.0, 1.0 - (total_mass - lower_bound) / safe_margin)
    reward = diverted - (risk_factor * penalty)
    if detected: reward -= penalty
    return float(reward)

def epsilon_greedy_action(Q, state, epsilon, n_actions):
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    return int(np.argmax(Q[state]))

# ------------------------------------------------------
# Q-Learning 
# ------------------------------------------------------

def q_learning_train(episodes=500, alpha=0.2, gamma=0.95, epsilon_start=1.0, 
                     epsilon_end=0.05, epsilon_decay=0.999, detection_penalty=5, 
                     early_terminate_on_detection=True, seed=42):
    
    np.random.seed(seed)
    env = MassBalanceEnv()
    env.time_limit = 30 # Limit each episode to 30 weeks
    
    actions = MassBalanceEnv.diversion_actions
    n_actions, n_states = len(actions), len(bin_labels)
    Q = np.zeros((n_states, n_actions))
    visit_counts = np.zeros((n_states, n_actions))
    
    eps = epsilon_start
    logs = {"episode_rewards": [], "episode_detections": [], "visit_counts": visit_counts}

    for ep in range(episodes):
        obs = env.reset()
        s = total_mass_to_bin(obs[0] + obs[1])
        done = False
        total_reward = 0
        detected_in_ep = False

        while not done:
            a_idx = epsilon_greedy_action(Q, s, eps, n_actions)
            visit_counts[s, a_idx] += 1 # Track exploration
            
            obs_next, detected, done, total_m, div = env.step(actions[a_idx])
            
            if detected and early_terminate_on_detection:
                done = True
                detected_in_ep = True
            
            reward = compute_reward(env.sensor_A, env.sensor_B, div, detected, penalty=detection_penalty)
            s_next = total_mass_to_bin(obs_next[0] + obs_next[1])
            Q[s, a_idx] += alpha * (reward + gamma * np.max(Q[s_next]) - Q[s, a_idx])

            s = s_next
            total_reward += reward

        eps = max(epsilon_end, eps * epsilon_decay)
        logs["episode_rewards"].append(total_reward)
        logs["episode_detections"].append(detected_in_ep)
        
    return Q, logs

def evaluate_policy(policy_actions, episodes=300, detection_penalty=5, seed=7, early_terminate_on_detection=True):
    env = MassBalanceEnv()
    rewards, lengths, detections = [], [], 0
    
    for _ in range(episodes):
        obs = env.reset()
        done, ep_reward, steps = False, 0, 0
        while not done:
            s = total_mass_to_bin(obs[0] + obs[1])
            a_idx = policy_actions[s] # No randomness here
            obs, detected, done, _, div = env.step(MassBalanceEnv.diversion_actions[a_idx])
            ep_reward += compute_reward(env.sensor_A, env.sensor_B, div, detected, penalty=detection_penalty)
            steps += 1
            if detected:
                detections += 1
                if early_terminate_on_detection: done = True
        rewards.append(ep_reward)
        lengths.append(steps)
        
    return {
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "detection_rate": detections / (episodes * 10), # rate per step
        "avg_length": np.mean(lengths),
        "rewards": rewards
    }

# ----------------------------------------------------------------#
# Execution & Performance Analysis 
# ----------------------------------------------------------------#

# 1. Run the Training
final_Q, training_logs = q_learning_train(
    episodes=500, 
    alpha=0.1, 
    gamma=0.99, 
    epsilon_decay=0.999,
    detection_penalty=5
)

def greedy_policy_from_Q(Q):
    return np.argmax(Q, axis=1)

# 2. Policy Evaluation
policy_actions = greedy_policy_from_Q(final_Q)
eval_stats = evaluate_policy(policy_actions, episodes=100)

print("\n" + "="*30)
print("--- EVALUATION RESULTS ---")
print(f"Mean Reward: {eval_stats['mean_reward']:.2f}")
print(f"Avg Lifetime: {eval_stats['avg_length']:.1f} steps (Max is 30)")
print(f"Detection Rate: {eval_stats['detection_rate']*100:.2f}%")
print("="*30)

# 3. Q-Matrix Summary
##print("\n--- LEARNED STRATEGY (BEST ACTION PER STATE) ---")
#print(f"{'State (Mass Range)':<20} | {'Best Action':<12} | {'Q-Value'}")
#print("-" * 50)
#for i in range(len(bin_labels)):
    #best_act_idx = policy_actions[i]
    #best_act_val = MassBalanceEnv.diversion_actions[best_act_idx]
    #q_val = final_Q[i, best_act_idx]
    #print(f"{bin_labels[i]:<20} | {best_act_val:>7} kg | {q_val:>8.2f}")


# Create a header for the diversion amounts
header = f"{'State (Mass Range)':<20} | " + " | ".join([f"{a:>5}kg" for a in MassBalanceEnv.diversion_actions])
print("\n--- FULL Q-TABLE (Expected Rewards) ---")
print(header)
print("-" * len(header))

# Print each state and its corresponding Q-values for all actions
for i, label in enumerate(bin_labels):
    row_values = " | ".join([f"{val:>7.1f}" for val in final_Q[i]])
    print(f"{label:<20} | {row_values}")

# 4. Training Curve  
plt.figure(figsize=(10, 5))
plt.plot(pd.Series(training_logs["episode_rewards"]).rolling(100).mean())
plt.title("Agent Learning Curve (Rolling Reward)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)
plt.show()