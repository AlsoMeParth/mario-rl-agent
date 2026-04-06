import matplotlib.pyplot as plt
import re

episodes = []
rewards = []
avg_rewards = []

with open('training_log.txt', 'r') as f:
    for line in f.readlines():
        ep = int(re.search(r'Episode : (\d+)', line).group(1))
        reward = float(re.search(r'Reward : ([\d.]+)', line).group(1))
        avg = float(re.search(r'avg reward : ([\d.]+)', line).group(1))
        
        episodes.append(ep)
        rewards.append(reward)
        avg_rewards.append(avg)

plt.figure(figsize=(12, 5))

plt.plot(episodes, rewards, alpha=0.3, color='steelblue', label='Episode Reward')
plt.plot(episodes, avg_rewards, color='crimson', linewidth=2, label='Avg Reward (100 ep)')

plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Double DQN - Super Mario Bros Training Curve')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_curve.png', dpi=150)
plt.show()