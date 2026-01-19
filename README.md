# 파이썬 환경
3.10.19 버전에서 진행하였습니다.
## 패키지 설치
```
pip install -r requirements.txt
```

---

# 학습 방법
**학습 및 테스트는 항상 CoinGame 폴더에서 이루어져야 함**

## train_player.py
```
python -m train.train_player
```
### 매개변수(train_player.py)
```
--mode [mlp, cnn] (default='mlp')
```

## train_balancer.py
```
python -m train.train_balancer
```
### 매개변수(train_balancer.py)
```
--mode [mlp, cnn] (default='mlp')
--algorithm [dqn, ppo, oarl] (default='dqn')
--player_path
```

---

# 테스트 방법
## 게임 테스트
### game_test.py
```
python -m test.visual_test.game_test
```

### player_test.py
```
python -m test.visual_test.player_test
```
#### 매개변수(player_test.py)
```
--mode [mlp, cnn] (default='mlp')
--model_path
```

### balancer_test.py
```
python -m test.visual_test.balancer_test
```
#### 매개변수(balancer_test.py)
```
--mode [mlp, cnn] (default='mlp')
--algorithm [dqn, ppo, oarl] (default='dqn')
--player_path
--balancer_path
--episodes (default=10)
```

## 그래프 테스트
### balancer_test.py
```
python -m test.graph_test.balancer_test
```
#### 매개변수(balancer_test.py)
```
--mode [mlp, cnn] (default='mlp')
--algorithm [dqn, ppo, oarl] (default='dqn')
--player_path
--balancer_path
--episodes (default=10)
```

---

현재 플레이어는 train/logs_mlp/dqn_player_mlp_1/dqn_player_mlp_final.pth 모델이 제일 잘 작동하므로, player_path에는 이 모델을 사용하시면 됩니다.