# Future work --> add all the functions inside a class named Agent
import os 
import torch
import random
import itertools
import numpy as np
import torch.nn as nn
from dqn import DQN
from env import make_env
from experience_memory import ReplayMemory

def soft_update(target, policy, tau = 0.005):
    for tar_param, pol_param in zip(target.parameters(), policy.parameters()):
        tar_param.data.copy_(tau * pol_param.data + (1 - tau) * tar_param.data)

def optimize(mini_batch, policy_dq, target_dq, optimizer, gamma, device):

    states, actions, next_states, rewards, dones = zip(*mini_batch)

    states = torch.tensor(np.array(states), dtype = torch.float32).to(device) / 255.0
    next_states = torch.tensor(np.array(next_states), dtype = torch.float32).to(device) / 255.0
 
    actions = torch.tensor(actions, dtype = torch.long).to(device)
    rewards = torch.tensor(rewards, dtype = torch.float32).to(device)
    dones = torch.tensor(dones, dtype = torch.float32).to(device)
# Current Q
    current_q = policy_dq(states).gather(1, actions.unsqueeze(1)).squeeze()
# Target Q (Double DQN)
    with torch.no_grad():
        best_actions = policy_dq(next_states).argmax(dim=1, keepdim = True)
        next_q = target_dq(next_states).gather(1, best_actions).squeeze()

        target_q = rewards + (1 - dones) * gamma * next_q

    loss = nn.MSELoss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_dq.parameters(), max_norm = 10)
    optimizer.step()


def run(is_training = False, render = False):
    env = make_env(render)
    epsilon = 1.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy_dq = DQN(env.action_space.n).to(device)
    if os.path.isfile('best_model.pt'):
        checkpoint = torch.load('best_model.pt', map_location = device)
        policy_dq.load_state_dict(checkpoint['model'])
        epsilon = checkpoint['epsilon']
    memory = ReplayMemory(100000)
    epsilon_decay = 0.9995
    epsilon_min = 0.02
    rewards_history = []
    best_avg_reward = -float('inf')
    best_single_reward = -float('inf')
    if os.path.isfile('training_log.txt'):
        with open('training_log.txt', 'r') as f:
            lines = f.readlines()
            if len(lines) > 0:
                last_line = lines[-1]

                # extract avg reward
                try:
                    avg_str = last_line.split("avg reward :")[-1].strip()
                    best_avg_reward = float(avg_str)
                    print(f"Loaded best_avg_reward: {best_avg_reward}")
                except:
                    print("Could not parse avg reward, starting fresh")
        
    if is_training:
        policy_dq.train()
        target_dq = DQN(env.action_space.n).to(device)
        target_dq.load_state_dict(policy_dq.state_dict())

        optimizer = torch.optim.Adam(policy_dq.parameters(), lr = 1e-4)
        
    else:
        checkpoint = torch.load('best_model.pt', map_location=device)
        # handle both old and new save formats
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            policy_dq.load_state_dict(checkpoint['model'])
        else:
            policy_dq.load_state_dict(checkpoint)
        policy_dq.eval()

    for episode in itertools.count():
        state, _ = env.reset()
        state = np.array(state).squeeze(-1)

        total_reward = 0
        step_count = 0
        while True:

            if is_training and random.random() < epsilon: # explore
                action = random.randint(0, env.action_space.n - 1)
            else:
                s = torch.tensor(state, dtype = torch.float32).unsqueeze(0).to(device) / 255.0   # exploit
                with torch.no_grad():
                    action = policy_dq(s).argmax(dim = 1).item()
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.array(next_state).squeeze(-1)

            memory.append((state, action, next_state, reward, done))

            state = next_state
            total_reward += reward

            if is_training and len(memory) > 64 and step_count % 4 ==0:
                batch = memory.sample(64)
                optimize(batch, policy_dq, target_dq, optimizer, gamma = 0.99, device = device)
                soft_update(target_dq, policy_dq)

            if done or step_count > 5000:
                break
            step_count += 1
        if is_training:
            epsilon = max(epsilon_min, epsilon * epsilon_decay)
            rewards_history.append(total_reward)

            # rolling average (last 100 episodes)
            avg_reward = sum(rewards_history[-100:]) / min(len(rewards_history), 100)

            if total_reward > best_single_reward:
                torch.save({'model' : policy_dq.state_dict(), 'epsilon' : epsilon}, "best_single_model.pt")
                best_single_reward = total_reward

            if avg_reward > best_avg_reward:
                torch.save({'model' : policy_dq.state_dict(),'epsilon' : epsilon}, "best_model.pt")
                best_avg_reward = avg_reward


                with open('training_log.txt', 'a') as f:
                    f.write(f'Episode : {episode + 1} , Reward : {total_reward}, avg reward : {avg_reward}\n')
            print(f'Episode :{episode + 1} | Reward :{total_reward} | Average Reward :{avg_reward}| Epsilon :{epsilon}')

        else:
            print(f"Episode :{episode + 1} | Reward :{total_reward}")


run(is_training = False, render=True)