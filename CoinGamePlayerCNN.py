import torch
import torch.nn as nn
import numpy as np
import random

class PlayerCnnNet(nn.Module):
    def __init__(self, device, input_shape=(4, 84, 84), output_dim=3):
        super(PlayerCnnNet, self).__init__()
        self.device = device
        
        # CNN 레이어 (이미지 특징 추출)
        self.features = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        # FC 레이어 입력 크기 자동 계산
        self.fc_input_dim = self._get_conv_out(input_shape)
        
        # Fully Connected 레이어 (행동 결정)
        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
        
        self.to(self.device)

    def _get_conv_out(self, shape):
        o = self.features(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, x):
        # [수정] Env에서 이미 0~1로 정규화되어 들어오므로, 여기서 255로 나누면 안 됨!
        # 만약 Env가 0~255(uint8)로 준다면 나눠야 하지만, 현재 코드는 float32(0~1)임.
        # x = x / 255.0  <-- 삭제
        
        x = self.features(x)
        x = x.view(x.size(0), -1) # Flatten
        return self.fc(x)

    def get_action(self, obs):
        # (4, 84, 84) -> (1, 4, 84, 84) 배치 차원 추가
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            out = self.forward(obs_tensor)
            return out.argmax().item()

    def sample_action(self, obs, epsilon):
        if random.random() < epsilon:
            return random.randint(0, 2)
        else:
            return self.get_action(obs)