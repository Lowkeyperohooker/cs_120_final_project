from gymnasium import spaces
import numpy as np
from controller import Supervisor
from stable_baselines3 import PPO

def normalizeToRange(value, min_val, max_val, target_min=-1.0, target_max=1.0, clip=False):
	scaled = target_min + (value - min_val) * (target_max - target_min) / (max_val - min_val)
	if clip:
		return max(min(scaled, target_max), target_min)
	return scaled

class BallFollowEnv(Supervisor):
	def __init__(self):
		super().__init__()

		self.robot = self.getSelf()
		self.__timestep = int(self.getBasicTimeStep())

		# === Motor setup ===
		self.left_motor = self.getDevice('left_motor')
		self.right_motor = self.getDevice('right_motor')
		self.left_motor.setPosition(float('inf'))
		self.right_motor.setPosition(float('inf'))
		self.left_motor.setVelocity(0.0)
		self.right_motor.setVelocity(0.0)

		# === Camera setup ===
		self.camera = self.getDevice('camera')
		self.camera.enable(self.__timestep)
		self.camera.recognitionEnable(self.__timestep)
		self.width = self.camera.getWidth()
		self.height = self.camera.getHeight()

		# === Action space ===
		self.action_space = spaces.Discrete(3)
		self.max_speed = 6.28

		# === Observation space (COMPLETE THIS) ===
		self.observation_space = spaces.Box(
			low=np.array([-1.0, 0.0], dtype=np.float32),
			high=np.array([1.0, 1.0], dtype=np.float32),
			dtype=np.float32
		)

		# === Target Object ===
		self.__target_object = self.getFromDef('FIFA_SOCCER_BALL')
		self.__target_object_Transfield = self.__target_object.getField('translation')

		# === State ===
		self.target_location = 0.0
		self.target_size = 0.0
		self.prev_ball_size = 0.0
		self.step_counter = 0
		self.max_steps = 512

	def step(self, action):
		super().step(self.__timestep)

		# === Action effects (COMPLETE THIS) ===
		if action == 0:
			# Veer left
			left_speed = 0.2 * self.max_speed
			right_speed = 1.0 * self.max_speed
		elif action == 1:
			# Go straight
			left_speed = 1.0 * self.max_speed
			right_speed = 1.0 * self.max_speed
		elif action == 2:
			# Veer right
			left_speed = 1.0 * self.max_speed
			right_speed = 0.2 * self.max_speed

		self.left_motor.setVelocity(left_speed)
		self.right_motor.setVelocity(right_speed)

		self.step_counter += 1

		# === Observation update using object detection (DO NOT MODIFY) ===
		ball_detected = self._update_observation()
		obs = np.array([self.target_location, self.target_size], dtype=np.float32)

		# === Reward function (COMPLETE THIS) ===
		reward = 0.0
		if ball_detected:
			# INSERT CODE FOR POSITIVE REWARD HERE
			center_alignment = 1.0 - abs(self.target_location)
			approach_reward = self.target_size - self.prev_ball_size
			reward += center_alignment + approach_reward
		else:
			# INSERT CODE FOR NEGATIVE REWARD HERE
			reward += -0.5

		self.prev_ball_size = self.target_size

		# === Termination conditions (COMPLETE THIS) ===
		terminated = self.target_size > 0.12   # e.g., if target_size > threshold
		truncated = self.step_counter >= self.max_steps    # e.g., if self.step_counter exceeds limit

		return obs, reward, terminated, truncated, {}

	def reset(self, seed=None, options=None):
		self.simulationResetPhysics()
		self.simulationReset()
		super().step(self.__timestep)

		self.left_motor.setPosition(float('inf'))
		self.right_motor.setPosition(float('inf'))
		self.left_motor.setVelocity(0.0)
		self.right_motor.setVelocity(0.0)

		self.prev_ball_size = 0.0
		self.step_counter = 0
		self.target_location = 0.0
		self.target_size = 0.0

		# Randomize ball location
		newY_Pos = np.random.uniform(low=-0.65, high=0.65)
		self.__target_object_Transfield.setSFVec3f([-0.81, newY_Pos, 0.12])

		self._update_observation()
		return np.array([self.target_location, self.target_size], dtype=np.float32), {}

	def _update_observation(self):
		objs = self.camera.getRecognitionObjects()
		for obj in objs:
			if obj.getModel() == 'soccer ball':
				x_on_image = obj.getPositionOnImage()[0]
				box_size = obj.getSizeOnImage()
				ball_size = (box_size[0] * box_size[1]) / (self.width * self.height)
				self.target_location = normalizeToRange(x_on_image, 0, self.width, -1.0, 1.0, clip=True)
				self.target_size = ball_size
				return True
		return False

def main():
	env = BallFollowEnv()
	model = PPO("MlpPolicy", env, n_steps=512,verbose=1, learning_rate=0.001,tensorboard_log='.ppo_discrete_log/')
	# model = DQN("MlpPolicy", env,verbose=1, learning_rate=0.001,tensorboard_log='.dqn_discrete_log/')
	# model = A2C("MlpPolicy", env,verbose=1, learning_rate=0.001,tensorboard_log='.a2c_discrete_log/')
	model.learn(total_timesteps=100000)
	model.save("ppo_discrete_ball_follow")
	# model.save("dqn_discrete_ball_follow")
	# model.save("a2c_discrete_ball_follow")

	obs, _ = env.reset()
	for _ in range(1000):
		action, _ = model.predict(obs)
		obs, reward, terminated, truncated, info = env.step(action)
		if terminated or truncated:
			obs, _ = env.reset()

if __name__ == "__main__":
	main()
