from gymnasium import Env, spaces
import numpy as np
from controller import Supervisor
from stable_baselines3 import PPO, DQN, A2C

def normalizeToRange(value, min_val, max_val, target_min=-1.0, target_max=1.0, clip=False):
    scaled = target_min + (value - min_val) * (target_max - target_min) / (max_val - min_val)
    if clip:
        return max(min(scaled, target_max), target_min)
    return scaled

class BallFollowEnv(Env):
    def __init__(self):
        super().__init__()
        
        # Initialize Webots Supervisor
        self.supervisor = Supervisor()
        self.__timestep = int(self.supervisor.getBasicTimeStep())

        # === Motor setup ===
        self.robot = self.supervisor.getSelf()
        self.left_motor = self.supervisor.getDevice('left_motor')
        self.right_motor = self.supervisor.getDevice('right_motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # === Camera setup ===
        self.camera = self.supervisor.getDevice('camera')
        self.camera.enable(self.__timestep)
        self.camera.recognitionEnable(self.__timestep)
        self.width = self.camera.getWidth()
        self.height = self.camera.getHeight()

        # === Gymnasium spaces ===
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # === Target Object ===
        self.__target_object = self.supervisor.getFromDef('FIFA_SOCCER_BALL')
        self.__target_object_Transfield = self.__target_object.getField('translation')

        # === State ===
        self.target_location = 0.0
        self.target_size = 0.0
        self.prev_ball_size = 0.0
        self.step_counter = 0
        self.max_steps = 512
        self.max_speed = 6.28
        self.episode_reward = 0.0  # Track cumulative reward per episode

    def step(self, action):
        # Execute action
        if action == 0:
            # Veer left
            left_speed = 0.25 * self.max_speed
            right_speed = 0.75 * self.max_speed
        elif action == 1:
            # Go straight
            left_speed = 0.75 * self.max_speed
            right_speed = 0.75 * self.max_speed
        elif action == 2:
            # Veer right
            left_speed = 0.75 * self.max_speed
            right_speed = 0.25 * self.max_speed

        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

        # Step simulation
        self.supervisor.step(self.__timestep)
        self.step_counter += 1

        # Get observation
        ball_detected = self._update_observation()
        obs = np.array([self.target_location, self.target_size], dtype=np.float32)

        # Calculate reward
        reward = 0.0
        if ball_detected:
            reward = self.target_size * 10.0
            reward += (1.0 - abs(self.target_location)) * 2.0
            if self.target_size > self.prev_ball_size:
                reward += 5.0
        else:
            reward = -10.0

        self.episode_reward += reward
        self.prev_ball_size = self.target_size

        # Check termination
        terminated = self.target_size > 0.5
        truncated = self.step_counter >= self.max_steps

        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        # Reset simulation
        self.supervisor.simulationResetPhysics()
        self.supervisor.simulationReset()
        self.supervisor.step(self.__timestep)

        # Reset motors
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # Reset state
        self.prev_ball_size = 0.0
        self.step_counter = 0
        self.target_location = 0.0
        self.target_size = 0.0
        self.episode_reward = 0.0  # Reset cumulative reward

        # Randomize ball position
        newY_Pos = np.random.uniform(low=-0.65, high=0.65)
        self.__target_object_Transfield.setSFVec3f([-0.81, newY_Pos, 0.12])

        # Get initial observation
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

    def render(self, mode='human'):
        pass  # Webots handles rendering

    def close(self):
        pass  # Cleanup if needed

def main():
    env = BallFollowEnv()
    
    # # Train PPO model
    model_ppo = PPO("MlpPolicy", env, n_steps=512, verbose=1, learning_rate=0.001, tensorboard_log='./logs/')
    model_ppo.learn(total_timesteps=100000)
    model_ppo.save("ppo_discrete_ball_follow")
    
    # Train DQN model
    # model_dqn = DQN("MlpPolicy", env, verbose=1, learning_rate=0.001, tensorboard_log='./logs/')
    # model_dqn.learn(total_timesteps=100000)
    # model_dqn.save("dqn_discrete_ball_follow")
    
    # Train A2C model
    # model_a2c = A2C("MlpPolicy", env, verbose=1, learning_rate=0.001, tensorboard_log='./logs/')
    # model_a2c.learn(total_timesteps=100000)
    # model_a2c.save("a2c_discrete_ball_follow")

    # Test the best performing model
    obs, _ = env.reset()
    for _ in range(1000):
        action, _ = model_ppo.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()

if __name__ == "__main__":
    main()