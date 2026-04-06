import gym 
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from gym.wrappers import GrayScaleObservation, ResizeObservation, FrameStack

def make_env(render = None):
    env = gym_super_mario_bros.make('SuperMarioBros-v0', apply_api_compatibility = True, render_mode = 'human' if render else None)
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    # Preprocessing 
    env = GrayScaleObservation(env)  # RGB --> grayscale
    env = ResizeObservation(env, 84) # x*y pixels --> 84*84
    env = FrameStack(env, 4)   # stack 4 frames
    return env 