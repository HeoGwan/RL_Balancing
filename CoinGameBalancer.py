import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Normal

# --- 1. DQN / OARL 용 모델 (이산적 행동) ---
class BalancerQNet(nn.Module):
    def __init__(self, device, input_dim=2, output_dim=3):
        super(BalancerQNet, self).__init__()
        self.device = device
        
        # 입력: [WinRate, Difficulty] -> 2개
        # 출력: [Decrease, Keep, Increase] -> 3개
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
        self.to(device)

    def forward(self, x):
        return self.fc(x)

    def sample_action(self, obs, epsilon):
        """Epsilon-Greedy 행동 선택"""
        if np.random.random() < epsilon:
            return np.random.randint(0, 3)
        else:
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            return self.forward(obs_tensor).argmax().item()
            
    def get_action(self, obs):
        """테스트용 (Greedy)"""
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        return self.forward(obs_tensor).argmax().item()


# --- 2. PPO 용 모델 (연속적 행동) ---
class BalancerPPO(nn.Module):
    def __init__(self, device):
        super(BalancerPPO, self).__init__()
        self.device = device
        
        # Actor: 상태 -> 행동 (Mean)
        self.actor = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh() # -1 ~ 1 출력
        )
        
        # Critic: 상태 -> 가치 (Value)
        self.critic = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 행동의 분산(std) 학습
        self.log_std = nn.Parameter(torch.zeros(1))
        self.to(device)

    def get_action(self, x):
        """학습용: 확률 분포에서 샘플링"""
        x = torch.from_numpy(x).float().unsqueeze(0).to(self.device)
        mu = self.actor(x)
        std = torch.exp(self.log_std)
        dist = Normal(mu, std)
        
        action = dist.sample()
        log_prob = dist.log_prob(action)
        action = torch.clamp(action, -1.0, 1.0)
        
        return action.item(), log_prob.item()

    def get_action_deterministic(self, x):
        """테스트용: 평균값(mu) 반환"""
        x = torch.from_numpy(x).float().unsqueeze(0).to(self.device)
        mu = self.actor(x)
        return torch.clamp(mu, -1.0, 1.0).item()