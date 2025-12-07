# main_train.py

import argparse
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

# MountainCar Wrapper 가져오기
from mountain_car_env import make_mountain_car_env 

# ----------------------------------------------------------------------
# 핵심: DQN Agent 및 Network (간소화)
# ----------------------------------------------------------------------
# 실제 구현 시에는 이 부분을 dqn_agent.py 및 networks.py로 분리해야 함

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class DQN_Agent:
    def __init__(self, state_dim, action_dim, device, gamma=0.99, lr=1e-3, target_update_freq=10):
        self.device = device
        self.gamma = gamma
        self.action_dim = action_dim
        
        self.policy_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = deque(maxlen=10000) # Replay Memory
        self.batch_size = 64
        self.epsilon = 1.0 # 탐험률

        self.update_count = 0
        self.target_update_freq = target_update_freq

    def select_action(self, state):
        # Epsilon-Greedy 탐험 policy
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()

    def store_transition(self, state, action, reward, next_state, terminated):
        # Replay Memory에 경험 저장
        self.memory.append((state, action, reward, next_state, terminated))

    def update_policy(self):
        # 1. Memory가 Batch 크기보다 작으면 학습하지 않음
        if len(self.memory) < self.batch_size:
            return

        # 2. Replay Memory에서 MiniBatch sampling
        minibatch = random.sample(self.memory, self.batch_size)
        
        # 튜플의 리스트를 전치하여 각 요소(state, action, reward 등)의 리스트로 만듦
        state, action, reward, next_state, terminated = zip(*minibatch)

        # NumPy 배열을 PyTorch Tensor로 변환하고 디바이스로 이동
        state = torch.FloatTensor(np.array(state)).to(self.device)
        action = torch.LongTensor(action).unsqueeze(1).to(self.device) # (Batch, 1)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        next_state = torch.FloatTensor(np.array(next_state)).to(self.device)
        # 'terminated' (종료 여부)를 부동 소수점 형태로 변환 (1.0이면 종료, 0.0이면 진행 중)
        terminated = torch.FloatTensor(np.array(terminated)).unsqueeze(1).to(self.device) 
        
        # 3. 현재 Q 값 계산 (Q(s, a))
        # policy_net을 통해 모든 Action에 대한 Q 값을 얻은 후, 실제로 취했던 Action의 Q 값만 추출
        current_q_values = self.policy_net(state).gather(1, action)
        
        # 4. TD target (Expected Q 값) 계산
        # Q_target = r + gamma * max(Q_target(s', a')) * (1 - terminated)

        # 4.1 다음 상태의 Q 값 계산: Target Network 사용 (안정성 확보)
        # 다음 상태에서 Target Network가 예측하는 Q 값 중 최댓값 (max Q(s', a'))을 사용
        with torch.no_grad():
            # max(Q_target(s', a'))
            next_q_values = self.target_net(next_state).max(1)[0].unsqueeze(1)
            
            # 최종 TD target 계산: r + gamma * max(Q_target(s', a')) * (1 - terminated)
            # terminated가 1이면 다음 상태의 Q 값은 0이 됨
            td_target = reward + self.gamma * next_q_values * (1 - terminated)

        # 5. 손실(Loss) 계산 및 역전파
        # 손실 함수: MSE (Mean Squared Error)
        loss = nn.MSELoss()(current_q_values, td_target)

        # 6. Policy 신경망 업데이트
        self.optimizer.zero_grad() # 이전 Gradient 초기화
        loss.backward()            # BackProp를 통해 Gradient 계산
        # Gradient Clipping (선택 사항): 불안정한 학습 방지
        # torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()      # 가중치 업데이트 (경사 하강)

        # 7. Target 신경망 업데이트 (일정 주기마다 복사)
        # 이 부분을 update_policy 밖의 main_train 루프에서 처리하는 것이 일반적
        # 여기서는 편의상 10번 업데이트마다 동기화한다고 가정
        if self.update_count % self.target_update_freq == 0:
             self.target_net.load_state_dict(self.policy_net.state_dict())
        self.update_count += 1

# ----------------------------------------------------------------------
# 핵심: 학습 함수
# ----------------------------------------------------------------------

def train_agent(env, agent, num_episodes, log_path, update_freq=10):
    """
    Agent를 학습시키고 결과를 기록하는 핵심 함수
    """
    total_rewards = []
    
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        terminated = False
        truncated = False
        
        while not terminated and not truncated:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, terminated)
            agent.update_policy() # Policy 업데이트
            
            state = next_state
            episode_reward += reward
        
        total_rewards.append(episode_reward)
        agent.epsilon = max(0.01, agent.epsilon * 0.995) # Epsilon 감쇠
        
        # 로그 기록 (보고서 작성을 위해 필요)
        with open(log_path, 'a') as f:
            f.write(f"{episode},{episode_reward}\n")

        if episode % 100 == 0:
            avg_reward = np.mean(total_rewards[-100:])
            print(f"Episode: {episode}, Avg Reward (100 episodes): {avg_reward:.2f}, Epsilon: {agent.epsilon:.2f}")

    return total_rewards

# ----------------------------------------------------------------------
# 핵심: Main 실행 블록
# ----------------------------------------------------------------------

if __name__ == "__main__":
    
    # 1. Hyperparameter 및 실험 설정
    NUM_EPISODES = 500 # Episode 수 (시간 절약을 위해 낮게 설정, 실제 실험 시 높여야 함)
    SEEDS = [1, 10, 20, 30, 42] # 신뢰구간 작성을 위한 5개 이상의 시드
    REWARD_TYPES = ['sparse', 'position_based', 'speed_and_position']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 결과 폴더 생성
    if not os.path.exists('results'):
        os.makedirs('results')

    # 2. Reward Function 및 시드별 실험 반복
    for reward_type in REWARD_TYPES:
        print(f"\n--- Starting Experiment for Reward Type: {reward_type} ---")
        
        for seed in SEEDS:
            print(f"  > Running with Seed: {seed}")
            
            # Seed 설정 (재현성 확보)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            # 환경 및 Agent 초기화
            env = make_mountain_car_env(reward_type=reward_type, seed=seed)
            state_dim = env.observation_space.shape[0]
            action_dim = env.action_space.n
            
            agent = DQN_Agent(state_dim, action_dim, device)
            
            # 학습 로그 파일 설정
            log_file = f"results/log_{reward_type}_seed_{seed}.csv"
            with open(log_file, 'w') as f:
                f.write("episode,reward\n") # 헤더 작성

            # 학습 실행
            train_agent(env, agent, NUM_EPISODES, log_file)
            
            env.close()

    print("\n--- All Experiments Completed. Check the 'results/' folder for logs. ---")