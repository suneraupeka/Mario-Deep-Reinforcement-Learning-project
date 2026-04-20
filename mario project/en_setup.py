import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
import gym
from gym.wrappers import GrayScaleObservation, ResizeObservation, FrameStack

def make_env():
    env = gym_super_mario_bros.make('SuperMarioBros-v0')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)       # Limit to 7 actions
    env = GrayScaleObservation(env, keep_dim=True) # Convert to grayscale
    env = ResizeObservation(env, shape=84)         # Resize to 84x84
    env = FrameStack(env, num_stack=4)             # Stack 4 frames
    return env