import torch
import torch.nn as nn
import numpy as np
import random

class PlayerQNet(nn.Module):
    def __init__(self, device):
        super(PlayerQNet, self).__init__()
        self.device = device
        
        # 신경망 구조 (Input 4 -> Output 3)
        self.fc = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )
        
        # 모델 생성 시 자동으로 해당 장치로 이동
        self.to(self.device)

    def forward(self, x):
        return self.fc(x)

    def get_action(self, obs):
        """
        결정론적 행동 (테스트용): 가장 높은 Q값을 가진 행동 선택
        """
        # numpy 배열을 텐서로 변환하고 GPU/CPU로 올림
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad(): # 그래디언트 계산 방지 (속도 향상)
            out = self.forward(obs_tensor)
            return out.argmax().item()

    def sample_action(self, obs, epsilon):
        """
        탐험적 행동 (학습용): Epsilon-Greedy
        """
        if random.random() < epsilon:
            return random.randint(0, 2)
        else:
            return self.get_action(obs)