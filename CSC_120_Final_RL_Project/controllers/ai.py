import gymnasium as gym
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

# =========================================================
# 1. CONFIGURATION (Based on your logs)
# =========================================================
# Replace this with the exact name of your environment
ENV_NAME = "CartPole-v1" 
LOG_DIR = "./logs/"
os.makedirs(LOG_DIR, exist_ok=True)

# =========================================================
# 2. ENVIRONMENT SETUP (The "Fix")
# =========================================================
def make_env():
    # Create the environment
    env = gym.make(ENV_NAME)
    
    # [CRITICAL ADDITION] Monitor
    # This records the "Raw" un-normalized reward to 'monitor.csv'.
    # Without this, your graphs will show tiny numbers (like 1.5) instead of real scores.
    env = Monitor(env, LOG_DIR)
    return env

# Step A: Vectorize (Required structure for PPO)
env = DummyVecEnv([make_env])

# Step B: Normalize (The "Value Loss" Fix)
# This divides your massive rewards (e.g., -3000) by a running average.
# It solves the "Exploding Gradient" problem where your Value Loss was 21,000.
env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

# =========================================================
# 3. MODEL SETUP (Merged with your Log settings)
# =========================================================
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    
    # [MATCHING YOUR LOGS]
    # Your logs showed 1 update = 512 steps (e.g., 2048 timesteps at iter 4).
    # Default is usually 2048, but your logs imply 512.
    n_steps=512, 
    
    # [MATCHING YOUR LOGS]
    # Your logs showed a learning rate of 0.001.
    learning_rate=0.001,
    
    tensorboard_log=LOG_DIR
)

# =========================================================
# 4. TRAINING
# =========================================================
print(f"🚀 Training started on {ENV_NAME} with Normalization...")

# Training for 100,000 steps (Adjust as needed)
model.learn(total_timesteps=100_000)

# =========================================================
# 5. SAVING (Crucial for VecNormalize)
# =========================================================
SAVE_PATH = "./models/"
os.makedirs(SAVE_PATH, exist_ok=True)

# Save the Brain (Weights)
model.save(f"{SAVE_PATH}/my_ppo_model")

# [CRITICAL] Save the Eyes (Normalization Stats)
# If you don't save this, the model will fail when you load it later
# because it won't know how to scale the inputs.
env.save(f"{SAVE_PATH}/vec_normalize.pkl")

print("✅ Training finished. Model and Normalization stats saved.")