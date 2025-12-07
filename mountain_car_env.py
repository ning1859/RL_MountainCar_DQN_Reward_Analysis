import gymnasium as gym
import numpy as np

# A. 기본 보상 (Sparse Reward)
def sparse_reward(state, reward, terminated, truncated):
    """
    MountainCar-v0의 기본 보상 로직:
    - 목표 도달 시 +100
    - 그 외는 -1
    """
    # Gymnasium은 목표 도달 시 reward=0, terminated=True를 반환
    # 하지만 MountainCar의 전통적인 보상 방식은 목표 도달 시 +100을 줌
    if terminated:
        return 100.0  # 목표 도달 시 큰 보상
    return -1.0 # 매 스텝마다 작은 페널티 (시간당 비용)

# B. Dense Reward 1: 위치 기반 (목표 지향)
def position_based_reward(state, reward, terminated, truncated, previous_state):
    """
    기본 보상에 현재 위치(position)에 비례하는 보상을 추가
    Agent가 오른쪽으로 갈수록 더 큰 보상을 받도록 유도
    """
    current_position = state[0]
    
    # 0.5는 목표 지점. 목표에 가까울수록 보상을 크게 줌
    # 기본 보상 (-1.0)에 목표 지향 보상을 더함
    if terminated:
        return 100.0
        
    # 현재 위치를 이용한 보상: -1.2(시작 위치) ~ 0.5(목표 위치)
    # 현재 위치가 0.5에 가까울수록 (1 - 1.2 = 2.2)만큼 보상을 높임
    position_bonus = (current_position + 1.2) * 2.0  # -1.2 ~ 0.5 범위 -> 0 ~ 3.4 범위로 스케일 조정 (하이퍼파라미터로 볼 수 있음)

    return -1.0 + position_bonus

# C. Dense Reward 2: 속도와 위치 결합 (효율성 강조)
def speed_and_position_reward(state, reward, terminated, truncated, previous_state):
    """
    위치 기반 보상에 속도(velocity)에 비례하는 보상을 추가하여
    Agent가 에너지를 효율적으로 축적하도록 유도
    """
    current_position = state[0]
    current_velocity = state[1]
    
    if terminated:
        return 100.0
        
    # 1. 위치 기반 보상 (Dense Reward 1과 유사)
    position_bonus = (current_position + 1.2) * 2.0 
    
    # 2. 속도 기반 보상: 속도의 절댓값 사용 (양쪽으로 가속하는 것을 장려)
    # 속도의 최대 범위는 -0.07 ~ 0.07이므로 스케일링 필요
    velocity_bonus = abs(current_velocity) * 10.0 # 0 ~ 0.7 범위의 보너스 (하이퍼파라미터)

    return -1.0 + position_bonus + velocity_bonus


class MountainCarWrapper(gym.Wrapper):
    def __init__(self, env, reward_type='sparse'):
        super().__init__(env)
        self.reward_type = reward_type
        self.previous_state = None
        print(f"MountainCar 환경 초기화: 보상 타입 = {reward_type}")

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        
        # ----------------------------------------------------
        # 세 가지 보상 로직 적용
        # ----------------------------------------------------
        if self.reward_type == 'sparse':
            modified_reward = sparse_reward(state, reward, terminated, truncated)
        elif self.reward_type == 'position_based':
            # Dense Reward는 이전 상태를 사용하여 변화량을 계산하는 것이 일반적
            modified_reward = position_based_reward(state, reward, terminated, truncated, self.previous_state)
        elif self.reward_type == 'speed_and_position':
            modified_reward = speed_and_position_reward(state, reward, terminated, truncated, self.previous_state)
        else:
            raise ValueError("Invalid reward_type specified.")
        
        self.previous_state = state # 현재 상태를 다음 스텝을 위해 저장
        
        return state, modified_reward, terminated, truncated, info

    def reset(self, **kwargs):
        state, info = self.env.reset(**kwargs)
        self.previous_state = state
        return state, info

# 환경 생성 헬퍼 함수
def make_mountain_car_env(reward_type='sparse', seed=None):
    env = gym.make("MountainCar-v0")
    if seed is not None:
        env.action_space.seed(seed)
    # 정의한 Wrapper 적용
    return MountainCarWrapper(env, reward_type=reward_type)