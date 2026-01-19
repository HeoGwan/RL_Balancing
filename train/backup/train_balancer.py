# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # import numpy as np
# # import random
# # import collections
# # import os
# # import argparse
# # import time
# # import matplotlib.pyplot as plt 
# # from torch.utils.tensorboard import SummaryWriter
# # from torch.distributions import Normal

# # # --- 루트 경로의 모듈 가져오기 ---
# # from CoinGameEnv import CoinGameEnv
# # from CoinGamePlayer import PlayerQNet
# # from CoinGamePlayerCNN import PlayerCnnNet
# # from CoinGameBalancer import BalancerQNet, BalancerPPO

# # # --- 설정 ---
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # print(f"🔥 학습 장치: {device}")

# # # --- 하이퍼파라미터 ---
# # TARGET_WIN_RATE = 0.5
# # GRAVITY_MIN = 0.05
# # GRAVITY_MAX = 5.0
# # MAX_GRAVITY_CHANGE_PPO = 0.5  
# # GRAVITY_STEP_DQN = 0.05       

# # class ReplayBuffer:
# #     def __init__(self):
# #         self.buffer = collections.deque(maxlen=20000)
# #     def put(self, transition):
# #         self.buffer.append(transition)
# #     def sample(self, n):
# #         batch = random.sample(self.buffer, n)
# #         s, a, r, ns, d = zip(*batch)
# #         return (torch.tensor(np.array(s), dtype=torch.float).to(device),
# #                 torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
# #                 torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
# #                 torch.tensor(np.array(ns), dtype=torch.float).to(device),
# #                 torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
# #     def size(self): return len(self.buffer)

# # def run_simulation(env, player, gravity, mode, coins_to_test=30):
# #     env.set_difficulty(gravity)
# #     state = env.reset()
# #     coins_caught = 0
# #     finished_coins = 0
    
# #     while finished_coins < coins_to_test:
# #         action = player.get_action(state)
# #         next_state, reward, done, info = env.step(action)
# #         state = next_state
        
# #         if info['caught']:
# #             coins_caught += 1
# #             finished_coins += 1
# #         elif info['missed']:
# #             finished_coins += 1
            
# #     return coins_caught / coins_to_test

# # def main(args):
# #     mode = args.mode
# #     algo = args.algorithm
    
# #     # --- 경로 설정 ---
# #     current_file_dir = os.path.dirname(os.path.abspath(__file__))
# #     base_root_dir = os.path.join(current_file_dir, "logs_balancer")
# #     if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
# #     run_name = f"{algo}_{mode}"
# #     run_id = 0
# #     while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
# #         run_id += 1
        
# #     log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
# #     os.makedirs(log_dir)
    
# #     writer = SummaryWriter(log_dir=log_dir)
# #     print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
# #     print(f"📂 결과 저장 경로: {log_dir}")

# #     # --- 플레이어 모델 로드 ---
# #     base_player_dir = os.path.join(current_file_dir, f"logs_{mode}")
# #     player_model_path = ""
    
# #     # 가장 최신 플레이어 모델 자동 검색
# #     if os.path.exists(base_player_dir):
# #         subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
# #         if subdirs:
# #             # 폴더명 끝의 숫자 기준으로 정렬
# #             subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
# #             player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
    
# #     if mode == 'mlp':
# #         env = CoinGameEnv(use_image=False, headless=True)
# #         player = PlayerQNet(device)
# #     else:
# #         env = CoinGameEnv(use_image=True, headless=True)
# #         player = PlayerCnnNet(device)
        
# #     if os.path.exists(player_model_path):
# #         player.load_state_dict(torch.load(player_model_path, map_location=device))
# #         player.eval()
# #         print(f"✅ 플레이어 모델 로드: {player_model_path}")
# #     else:
# #         print(f"❌ 플레이어 모델 없음: {player_model_path}")
# #         print("   -> train_player.py를 먼저 실행하세요.")
# #         return

# #     # --- 밸런서 모델 초기화 ---
# #     if algo in ['dqn', 'oarl']:
# #         balancer = BalancerQNet(device)
# #         target_balancer = BalancerQNet(device)
# #         target_balancer.load_state_dict(balancer.state_dict())
# #         optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
# #         memory = ReplayBuffer()
# #     elif algo == 'ppo':
# #         balancer = BalancerPPO(device)
# #         optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
# #         ppo_data = []

# #     # [중요] 그래프 데이터 저장소 초기화
# #     history_step = []
# #     history_win = []
# #     history_grav = []
# #     history_reward = [] # 보상 데이터 저장용

# #     total_steps = 3000
# #     current_gravity = 0.15
# #     recent_win_rate = 0.0
# #     epsilon = 1.0 
    
# #     start_time = time.time()
    
# #     # --- 학습 루프 ---
# #     for step in range(total_steps):
# #         balancer_obs = np.array([recent_win_rate, current_gravity], dtype=np.float32)
# #         action_idx = 0
# #         action_val = 0.0
# #         log_prob = 0.0
        
# #         # 1. 밸런서 행동
# #         if algo in ['dqn', 'oarl']:
# #             action_idx = balancer.sample_action(balancer_obs, epsilon)
# #             if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
# #             elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
# #         elif algo == 'ppo':
# #             action_val, log_prob = balancer.get_action(balancer_obs)
# #             current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

# #         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
# #         # 2. 시뮬레이션
# #         real_win_rate = run_simulation(env, player, current_gravity, mode)
# #         recent_win_rate = real_win_rate
        
# #         # 3. 보상 계산
# #         diff = abs(real_win_rate - TARGET_WIN_RATE)
# #         reward = 1.0 - (diff * 2.0)
# #         if real_win_rate > 0.8 and current_gravity < 0.2: 
# #             reward -= 1.0
            
# #         next_balancer_obs = np.array([recent_win_rate, current_gravity], dtype=np.float32)
        
# #         # 4. 학습 업데이트 (DQN/PPO)
# #         if algo in ['dqn', 'oarl']:
# #             memory.put((balancer_obs, action_idx, reward, next_balancer_obs, False))
# #             if memory.size() > 500:
# #                 s, a, r, ns, d = memory.sample(128)
# #                 q_out = balancer(s).gather(1, a)
# #                 with torch.no_grad():
# #                     max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
# #                     target = r + (0.99 * max_next * (1 - d))
# #                 loss = nn.functional.mse_loss(q_out, target)
# #                 optimizer.zero_grad()
# #                 loss.backward()
# #                 optimizer.step()
# #             if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
# #             epsilon = max(0.05, epsilon * 0.995)
            
# #         elif algo == 'ppo':
# #             done = False
# #             ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done))
# #             if len(ppo_data) == 64:
# #                 # PPO Batch Update
# #                 s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
# #                 for d in ppo_data:
# #                     s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
# #                     ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([0])
# #                 s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
# #                 a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
# #                 r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
# #                 ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
# #                 old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
                
# #                 for _ in range(3):
# #                     td_target = r + 0.99 * balancer.critic(ns)
# #                     delta = td_target - balancer.critic(s)
# #                     delta = delta.detach().cpu().numpy()
# #                     adv_lst = []
# #                     adv = 0.0
# #                     for dt in delta[::-1]:
# #                         adv = 0.99 * 0.95 * adv + dt[0]
# #                         adv_lst.append([adv])
# #                     adv_lst.reverse()
# #                     advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
# #                     mu = balancer.actor(s)
# #                     std = torch.exp(balancer.log_std)
# #                     dist = Normal(mu, std)
# #                     log_prob = dist.log_prob(a)
# #                     ratio = torch.exp(log_prob - old_prob)
# #                     surr1 = ratio * advantage
# #                     surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
# #                     loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
# #                     optimizer.zero_grad()
# #                     loss.mean().backward()
# #                     optimizer.step()
# #                 ppo_data = []

# #         # 5. 기록 및 로깅
# #         writer.add_scalar("Train/WinRate", real_win_rate, step)
# #         writer.add_scalar("Train/Gravity", current_gravity, step)
# #         writer.add_scalar("Train/Reward", reward, step)
        
# #         # [핵심] 리스트에 데이터 추가
# #         history_step.append(step)
# #         history_win.append(real_win_rate)
# #         history_grav.append(current_gravity)
# #         history_reward.append(reward) # <-- 보상 데이터 저장 확인!
        
# #         if step % 20 == 0:
# #             elapsed = time.time() - start_time
# #             print(f"Step {step:4d} | Gravity: {current_gravity:.2f} | WinRate: {real_win_rate*100:.1f}% | Reward: {reward:.2f}")

# #     # --- 저장 ---
# #     save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
# #     torch.save(balancer.state_dict(), save_path)
# #     print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
# #     writer.close()
    
# #     # --- [수정] 3단 그래프 그리기 (Reward 포함) ---
# #     print("📊 결과 그래프 생성 중...")
# #     plt.figure(figsize=(10, 12)) # 세로 길이를 늘려서(12) 3개가 잘 보이게 함
    
# #     # 1. Win Rate
# #     plt.subplot(3, 1, 1)
# #     plt.plot(history_step, history_win, label='Win Rate', color='red', alpha=0.6)
# #     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
# #     plt.ylabel('Win Rate')
# #     plt.title(f'Balancer Performance ({algo.upper()})')
# #     plt.legend()
# #     plt.grid(True, alpha=0.3)
    
# #     # 2. Gravity
# #     plt.subplot(3, 1, 2)
# #     plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
# #     plt.ylabel('Gravity')
# #     plt.title('Difficulty Adjustment')
# #     plt.legend()
# #     plt.grid(True, alpha=0.3)
    
# #     # 3. Reward (여기가 안 보였던 부분)
# #     plt.subplot(3, 1, 3)
# #     plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
# #     plt.ylabel('Reward')
# #     plt.xlabel('Training Steps')
# #     plt.title('Reward History')
# #     plt.legend()
# #     plt.grid(True, alpha=0.3)
    
# #     plt.tight_layout() # 그래프 간격 자동 조정
# #     graph_path = os.path.join(log_dir, "training_result.png")
# #     plt.savefig(graph_path)
# #     print(f"📈 그래프 저장 완료: {graph_path}")

# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# #     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
# #     args = parser.parse_args()
    
# #     main(args)

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import random
# import collections
# import os
# import argparse
# import time
# import matplotlib.pyplot as plt 
# from torch.utils.tensorboard import SummaryWriter
# from torch.distributions import Normal

# # --- 루트 경로의 모듈 가져오기 ---
# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# # --- 설정 ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"🔥 학습 장치: {device}")

# # --- 하이퍼파라미터 ---
# TARGET_WIN_RATE = 0.5
# GRAVITY_MIN = 0.05
# GRAVITY_MAX = 5.0
# MAX_GRAVITY_CHANGE_PPO = 0.5   
# GRAVITY_STEP_DQN = 0.05       

# class ReplayBuffer:
#     def __init__(self):
#         self.buffer = collections.deque(maxlen=20000)
#     def put(self, transition):
#         self.buffer.append(transition)
#     def sample(self, n):
#         batch = random.sample(self.buffer, n)
#         s, a, r, ns, d = zip(*batch)
#         return (torch.tensor(np.array(s), dtype=torch.float).to(device),
#                 torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
#                 torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
#                 torch.tensor(np.array(ns), dtype=torch.float).to(device),
#                 torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
#     def size(self): return len(self.buffer)

# def run_simulation(env, player, gravity, mode, coins_to_test=30):
#     env.set_difficulty(gravity)
#     state = env.reset()
#     coins_caught = 0
#     finished_coins = 0
    
#     while finished_coins < coins_to_test:
#         action = player.get_action(state)
#         next_state, reward, done, info = env.step(action)
#         state = next_state
        
#         if info['caught']:
#             coins_caught += 1
#             finished_coins += 1
#         elif info['missed']:
#             finished_coins += 1
            
#     return coins_caught / coins_to_test

# def main(args):
#     mode = args.mode
#     algo = args.algorithm
    
#     # --- 경로 설정 ---
#     current_file_dir = os.path.dirname(os.path.abspath(__file__))
#     base_root_dir = os.path.join(current_file_dir, "logs_balancer")
#     if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
#     run_name = f"{algo}_{mode}"
#     run_id = 0
#     while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
#         run_id += 1
        
#     log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
#     os.makedirs(log_dir)
    
#     writer = SummaryWriter(log_dir=log_dir)
#     print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
#     print(f"📂 결과 저장 경로: {log_dir}")

#     # --- 플레이어 모델 로드 ---
#     base_player_dir = os.path.join(current_file_dir, f"logs_{mode}")
#     player_model_path = ""
    
#     # 가장 최신 플레이어 모델 자동 검색
#     if os.path.exists(base_player_dir):
#         subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
#         if subdirs:
#             # 폴더명 끝의 숫자 기준으로 정렬
#             subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
#             player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
    
#     if mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=True)
#         player = PlayerCnnNet(device)
        
#     if os.path.exists(player_model_path):
#         player.load_state_dict(torch.load(player_model_path, map_location=device))
#         player.eval()
#         print(f"✅ 플레이어 모델 로드: {player_model_path}")
#     else:
#         print(f"❌ 플레이어 모델 없음: {player_model_path}")
#         print("   -> train_player.py를 먼저 실행하세요.")
#         return

#     # --- 밸런서 모델 초기화 ---
#     if algo in ['dqn', 'oarl']:
#         balancer = BalancerQNet(device)
#         target_balancer = BalancerQNet(device)
#         target_balancer.load_state_dict(balancer.state_dict())
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
#         memory = ReplayBuffer()
#     elif algo == 'ppo':
#         balancer = BalancerPPO(device)
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
#         ppo_data = []

#     # [중요] 그래프 데이터 저장소 초기화
#     history_step = []
#     history_win = []
#     history_grav = []
#     history_reward = [] # 보상 데이터 저장용

#     total_steps = 3000
#     current_gravity = 0.15
#     recent_win_rate = 0.0
#     epsilon = 1.0 
    
#     start_time = time.time()
    
#     # --- 학습 루프 ---
#     for step in range(total_steps):
        
#         # [수정 1] 입력 데이터 정규화 (Normalization)
#         # 중력(최대 5.0)을 0~1 사이로 줄여서 승률과 스케일을 맞춤
#         norm_gravity = current_gravity / GRAVITY_MAX
#         balancer_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
#         action_idx = 0
#         action_val = 0.0
#         log_prob = 0.0
        
#         # 1. 밸런서 행동
#         if algo in ['dqn', 'oarl']:
#             action_idx = balancer.sample_action(balancer_obs, epsilon)
#             if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
#             elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
#         elif algo == 'ppo':
#             action_val, log_prob = balancer.get_action(balancer_obs)
#             current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

#         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
#         # 2. 시뮬레이션
#         real_win_rate = run_simulation(env, player, current_gravity, mode)
#         recent_win_rate = real_win_rate
        
#         # [수정 2] 보상 함수 강화 (Lazy Reward 방지)
#         dist = abs(real_win_rate - TARGET_WIN_RATE)
        
#         # 기본 보상: 목표에 가까우면 양수, 멀면 음수
#         if dist < 0.05:
#             reward = 1.0
#         elif dist < 0.1:
#             reward = 0.5
#         else:
#             reward = -dist # 0.4면 -0.4점 (벌점)
            
#         # [핵심] 엣지 케이스 강력 처벌 (승률 바닥인데 난이도 안 낮추면 -2.0)
#         if real_win_rate < 0.2 and current_gravity > 0.5: 
#             reward -= 2.0
#         # 승률 천장인데 난이도 안 높이면 -2.0
#         if real_win_rate > 0.8 and current_gravity < 1.0:
#             reward -= 2.0
            
#         # Next State도 정규화
#         next_norm_gravity = current_gravity / GRAVITY_MAX
#         next_balancer_obs = np.array([recent_win_rate, next_norm_gravity], dtype=np.float32)
        
#         # 4. 학습 업데이트 (DQN/PPO)
#         if algo in ['dqn', 'oarl']:
#             memory.put((balancer_obs, action_idx, reward, next_balancer_obs, False))
#             if memory.size() > 500:
#                 s, a, r, ns, d = memory.sample(128)
#                 q_out = balancer(s).gather(1, a)
#                 with torch.no_grad():
#                     max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
#                     target = r + (0.99 * max_next * (1 - d))
#                 loss = nn.functional.mse_loss(q_out, target)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#             if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
#             epsilon = max(0.05, epsilon * 0.995)
            
#         elif algo == 'ppo':
#             done = False
#             ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done))
#             if len(ppo_data) == 64:
#                 # PPO Batch Update
#                 s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
#                 for d in ppo_data:
#                     s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
#                     ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([0])
#                 s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
#                 a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
#                 r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
#                 ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
#                 old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
                
#                 for _ in range(3):
#                     td_target = r + 0.99 * balancer.critic(ns)
#                     delta = td_target - balancer.critic(s)
#                     delta = delta.detach().cpu().numpy()
#                     adv_lst = []
#                     adv = 0.0
#                     for dt in delta[::-1]:
#                         adv = 0.99 * 0.95 * adv + dt[0]
#                         adv_lst.append([adv])
#                     adv_lst.reverse()
#                     advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
#                     mu = balancer.actor(s)
#                     std = torch.exp(balancer.log_std)
#                     dist = Normal(mu, std)
#                     log_prob = dist.log_prob(a)
#                     ratio = torch.exp(log_prob - old_prob)
#                     surr1 = ratio * advantage
#                     surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
#                     loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
#                     optimizer.zero_grad()
#                     loss.mean().backward()
#                     optimizer.step()
#                 ppo_data = []

#         # 5. 기록 및 로깅
#         writer.add_scalar("Train/WinRate", real_win_rate, step)
#         writer.add_scalar("Train/Gravity", current_gravity, step)
#         writer.add_scalar("Train/Reward", reward, step)
        
#         # [핵심] 리스트에 데이터 추가
#         history_step.append(step)
#         history_win.append(real_win_rate)
#         history_grav.append(current_gravity)
#         history_reward.append(reward) # <-- 보상 데이터 저장 확인!
        
#         if step % 20 == 0:
#             elapsed = time.time() - start_time
#             print(f"Step {step:4d} | Gravity: {current_gravity:.2f} | WinRate: {real_win_rate*100:.1f}% | Reward: {reward:.2f}")

#     # --- 저장 ---
#     save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
#     torch.save(balancer.state_dict(), save_path)
#     print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
#     writer.close()
    
#     # --- [수정] 3단 그래프 그리기 (Reward 포함) ---
#     print("📊 결과 그래프 생성 중...")
#     plt.figure(figsize=(10, 12)) # 세로 길이를 늘려서(12) 3개가 잘 보이게 함
    
#     # 1. Win Rate
#     plt.subplot(3, 1, 1)
#     plt.plot(history_step, history_win, label='Win Rate', color='red', alpha=0.6)
#     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
#     plt.ylabel('Win Rate')
#     plt.title(f'Balancer Performance ({algo.upper()})')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     # 2. Gravity
#     plt.subplot(3, 1, 2)
#     plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
#     plt.ylabel('Gravity')
#     plt.title('Difficulty Adjustment')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     # 3. Reward (여기가 안 보였던 부분)
#     plt.subplot(3, 1, 3)
#     plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
#     plt.ylabel('Reward')
#     plt.xlabel('Training Steps')
#     plt.title('Reward History')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.tight_layout() # 그래프 간격 자동 조정
#     graph_path = os.path.join(log_dir, "training_result.png")
#     plt.savefig(graph_path)
#     print(f"📈 그래프 저장 완료: {graph_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     args = parser.parse_args()
    
#     main(args)

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import random
# import collections
# import os
# import argparse
# import time
# import matplotlib.pyplot as plt 
# from torch.utils.tensorboard import SummaryWriter
# from torch.distributions import Normal
# import sys

# # --- 루트 경로 설정 ---
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)

# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# # --- 설정 ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"🔥 학습 장치: {device}")

# # --- 하이퍼파라미터 ---
# TARGET_WIN_RATE = 0.5
# GRAVITY_MIN = 0.05
# GRAVITY_MAX = 5.0

# # # [수정 1] 변화폭을 0.05 -> 0.2로 상향
# # # 이유: 너무 작으면 절벽(잘못된 난이도)에서 탈출하는 데 너무 오래 걸려 학습이 더딥니다.
# # MAX_GRAVITY_CHANGE_PPO = 0.2  
# # GRAVITY_STEP_DQN = 0.2     

# # # [수정 포인트 1] 파라미터 미세 조정
# # PPO는 더 과감하게 움직이도록 냅두고, DQN은 더 세밀하게 움직이도록 설정
# MAX_GRAVITY_CHANGE_PPO = 0.2  # 유지 (반응 속도 확보)
# GRAVITY_STEP_DQN = 0.01       # [변경] 0.05 -> 0.01 (DQN의 진동을 잡기 위해 보폭을 줄임)  

# class ReplayBuffer:
#     def __init__(self):
#         self.buffer = collections.deque(maxlen=20000)
#     def put(self, transition):
#         self.buffer.append(transition)
#     def sample(self, n):
#         batch = random.sample(self.buffer, n)
#         s, a, r, ns, d = zip(*batch)
#         return (torch.tensor(np.array(s), dtype=torch.float).to(device),
#                 torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
#                 torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
#                 torch.tensor(np.array(ns), dtype=torch.float).to(device),
#                 torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
#     def size(self): return len(self.buffer)

# def run_simulation(env, player, gravity, mode, coins_to_test=30):
#     env.set_difficulty(gravity)
#     state = env.reset()
#     coins_caught = 0
#     finished_coins = 0
    
#     while finished_coins < coins_to_test:
#         action = player.get_action(state)
#         next_state, reward, done, info = env.step(action)
#         state = next_state
        
#         if info['caught']:
#             coins_caught += 1
#             finished_coins += 1
#         elif info['missed']:
#             finished_coins += 1
            
#     return coins_caught / coins_to_test

# def main(args):
#     mode = args.mode
#     algo = args.algorithm
    
#     base_root_dir = os.path.join(current_dir, "logs_balancer")
#     if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
#     run_name = f"{algo}_{mode}"
#     run_id = 0
#     while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
#         run_id += 1
        
#     log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
#     os.makedirs(log_dir)
    
#     writer = SummaryWriter(log_dir=log_dir)
#     print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
#     print(f"📂 결과 저장 경로: {log_dir}")

#     # --- 플레이어 모델 로드 ---
#     base_player_dir = os.path.join(current_dir, f"logs_{mode}")
#     player_model_path = ""
    
#     if os.path.exists(base_player_dir):
#         subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
#         if subdirs:
#             subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
#             player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
    
#     if mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=True)
#         player = PlayerCnnNet(device)
        
#     if os.path.exists(player_model_path):
#         player.load_state_dict(torch.load(player_model_path, map_location=device))
#         player.eval()
#         print(f"✅ 플레이어 모델 로드: {player_model_path}")
#     else:
#         print(f"❌ 플레이어 모델 없음: {player_model_path}")
#         return

#     # --- 밸런서 모델 초기화 ---
#     if algo in ['dqn', 'oarl']:
#         balancer = BalancerQNet(device)
#         target_balancer = BalancerQNet(device)
#         target_balancer.load_state_dict(balancer.state_dict())
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
#         memory = ReplayBuffer()
#     elif algo == 'ppo':
#         balancer = BalancerPPO(device)
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
#         ppo_data = []

#     history_step = []
#     history_win = []
#     history_grav = []
#     history_reward = [] 

#     total_steps = 5000 # 학습 횟수 조금 늘림
    
#     # [수정 2] 초기 중력값 랜덤화
#     current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
#     recent_win_rate = 0.5 
#     epsilon = 1.0 
    
#     start_time = time.time()
    
#     # --- 학습 루프 ---
#     for step in range(total_steps):
        
#         # [수정 3] Soft Reset (강제 리셋)
#         # 100 스텝마다 중력을 강제로 랜덤 변경하여 '고착(Stagnation)' 방지
#         is_reset_step = (step % 100 == 0) and (step > 0)
#         if is_reset_step:
#             current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
#             recent_win_rate = 0.5 # 리셋 직후엔 승률 정보 초기화
        
#         # 정규화 (Normalization)
#         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         balancer_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
#         action_idx = 0
#         action_val = 0.0
#         log_prob = 0.0
        
#         # 1. 밸런서 행동 결정
#         if algo in ['dqn', 'oarl']:
#             action_idx = balancer.sample_action(balancer_obs, epsilon)
#             if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
#             elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
#         elif algo == 'ppo':
#             action_val, log_prob = balancer.get_action(balancer_obs)
#             action_val = np.clip(action_val, -1.0, 1.0)
#             current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

#         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
#         # 2. 시뮬레이션
#         real_win_rate = run_simulation(env, player, current_gravity, mode)
#         recent_win_rate = real_win_rate
        
#         # [수정 4] 보상 함수 재설계 (Reward Shaping)
#         # 목표: "결과(승률)"와 "과정(행동 방향)" 모두에 보상을 줌
        
#         dist = real_win_rate - TARGET_WIN_RATE
        
#         # (A) 기본 거리 보상: 0.5에 가까우면 +1.0, 멀어질수록 감점
#         reward = 1.0 - (abs(dist) * 2.0)
        
#         # (B) 방향성 보상 (Alignment Reward) - 가장 중요!!
#         # 승률이 낮음(dist < 0) & 난이도 낮춤(action < 0) => 곱하면 양수(+)
#         # 승률이 높음(dist > 0) & 난이도 높임(action > 0) => 곱하면 양수(+)
#         # 즉, 올바른 '방향'으로 행동하면 결과가 당장 안 좋아도 보너스를 줌
#         if algo == 'ppo':
#             alignment_bonus = (dist * action_val) * 5.0
#             reward += alignment_bonus

#         # 2. [핵심 변경] 엣지 케이스 페널티 비대칭 적용
        
#         # Case A: 게임이 너무 쉬운데(승률 > 0.65) 난이도를 안 올린다?
#         # -> 에이전트에게 "직무 유기" 죄를 물어 강력하게 처벌
#         if real_win_rate > 0.65 and action_val < 0.1:
#             reward -= 5.0  # [강화] "쉬운 꼴은 절대 못 본다"

#         # Case B: 게임이 너무 어려운데(승률 < 0.15) 난이도를 안 낮춘다?
#         # -> 처벌하되, 위보다는 조금 약하게 해서 "한번 어렵게 만들어보는 시도"를 허용
#         if real_win_rate < 0.15 and action_val > -0.1:
#             reward -= 2.0  # [완화] -5.0 -> -2.0 (공포감 조성 줄임)

#         # 3. [추가] 중력 값 자체에 대한 힌트 (옵션)
#         # 승률이 높은데 중력이 너무 낮으면(초반 상태), 그냥 중력을 올리는 것 자체에 가산점
#         if real_win_rate > 0.6 and current_gravity < 1.0:
#              if action_val > 0:
#                  reward += 1.0

#         # # (C) 엣지 케이스 강력 처벌
#         # # 플레이어가 너무 못하는데(승률<15%) 난이도를 높이거나 유지하려 하면 큰 벌점
#         # if real_win_rate < 0.15 and action_val > -0.1:
#         #     reward -= 5.0
#         # # 플레이어가 너무 잘하는데(승률>85%) 난이도를 낮추거나 유지하려 하면 큰 벌점
#         # elif real_win_rate > 0.85 and action_val < 0.1:
#         #     reward -= 5.0

#         # Next State
#         next_norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         next_balancer_obs = np.array([recent_win_rate, next_norm_gravity], dtype=np.float32)
        
#         # 리셋 직전 스텝이라면 done=True 처리하여 PPO 학습 시 끊어줌
#         done_flag = False
#         if (step + 1) % 100 == 0: 
#             done_flag = True

#         # 4. 학습 업데이트
#         if algo in ['dqn', 'oarl']:
#             memory.put((balancer_obs, action_idx, reward, next_balancer_obs, done_flag))
#             if memory.size() > 500:
#                 s, a, r, ns, d = memory.sample(128)
#                 q_out = balancer(s).gather(1, a)
#                 with torch.no_grad():
#                     max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
#                     target = r + (0.99 * max_next * (1 - d))
#                 loss = nn.functional.mse_loss(q_out, target)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#             if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
#             epsilon = max(0.05, epsilon * 0.995)
            
#         elif algo == 'ppo':
#             ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done_flag))
            
#             if len(ppo_data) == 64:
#                 # PPO Batch Update
#                 s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
#                 for d in ppo_data:
#                     s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
#                     ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([d[5]])
                
#                 s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
#                 a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
#                 r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
#                 ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
#                 old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
#                 d_mask = torch.tensor(np.array(done_lst), dtype=torch.float).to(device)
                
#                 for _ in range(3):
#                     # TD Target 계산 시 done 마스킹 적용 (리셋 구간 끊기)
#                     td_target = r + 0.99 * balancer.critic(ns) * (1 - d_mask)
#                     delta = td_target - balancer.critic(s)
#                     delta = delta.detach().cpu().numpy()
                    
#                     adv_lst = []
#                     adv = 0.0
#                     for dt, mask in zip(delta[::-1], done_lst[::-1]):
#                         if mask: adv = 0.0 # done이면 advantage 리셋
#                         adv = 0.99 * 0.95 * adv + dt[0]
#                         adv_lst.append([adv])
#                     adv_lst.reverse()
#                     advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
#                     mu = balancer.actor(s)
#                     std = torch.exp(balancer.log_std)
#                     dist_normal = Normal(mu, std)
#                     log_prob_now = dist_normal.log_prob(a)
#                     ratio = torch.exp(log_prob_now - old_prob)
#                     surr1 = ratio * advantage
#                     surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
#                     loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
#                     optimizer.zero_grad()
#                     loss.mean().backward()
#                     optimizer.step()
#                 ppo_data = []

#         writer.add_scalar("Train/WinRate", real_win_rate, step)
#         writer.add_scalar("Train/Gravity", current_gravity, step)
#         writer.add_scalar("Train/Reward", reward, step)
        
#         history_step.append(step)
#         history_win.append(real_win_rate)
#         history_grav.append(current_gravity)
#         history_reward.append(reward)
        
#         if step % 20 == 0:
#             elapsed = time.time() - start_time
#             print(f"Step {step:4d} | Gravity: {current_gravity:.2f} | WinRate: {real_win_rate*100:.1f}% | Reward: {reward:.2f} | Time: {elapsed:.2f}")

#     save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
#     torch.save(balancer.state_dict(), save_path)
#     print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
#     writer.close()
    
#     print("📊 결과 그래프 생성 중...")
#     plt.figure(figsize=(10, 12)) 
    
#     plt.subplot(3, 1, 1)
#     plt.plot(history_step, history_win, label='Win Rate', color='red', alpha=0.6)
#     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
#     plt.ylabel('Win Rate')
#     plt.title(f'Balancer Performance ({algo.upper()})')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 2)
#     plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
#     plt.ylabel('Gravity')
#     plt.title('Difficulty Adjustment')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 3)
#     plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
#     plt.ylabel('Reward')
#     plt.xlabel('Training Steps')
#     plt.title('Reward History')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     graph_path = os.path.join(log_dir, "training_result.png")
#     plt.savefig(graph_path)
#     print(f"📈 그래프 저장 완료: {graph_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     args = parser.parse_args()
    
#     main(args)

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import random
# import collections
# import os
# import argparse
# import time
# import matplotlib.pyplot as plt 
# from torch.utils.tensorboard import SummaryWriter
# from torch.distributions import Normal
# import sys

# # --- 루트 경로 설정 ---
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)

# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# # --- 설정 ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"🔥 학습 장치: {device}")

# # --- 하이퍼파라미터 ---
# TARGET_WIN_RATE = 0.5
# GRAVITY_MIN = 0.05
# GRAVITY_MAX = 5.0

# # EMA (지수 이동 평균) 적용 계수
# # 0.1 ~ 0.3 추천. 작을수록 과거 데이터 비중이 커져서 변화가 느림(안정적).
# # 클수록 최신 데이터 비중이 커져서 민감함.
# WIN_RATE_ALPHA = 0.2  

# MAX_GRAVITY_CHANGE_PPO = 0.2  
# GRAVITY_STEP_DQN = 0.05       

# class ReplayBuffer:
#     def __init__(self):
#         self.buffer = collections.deque(maxlen=20000)
#     def put(self, transition):
#         self.buffer.append(transition)
#     def sample(self, n):
#         batch = random.sample(self.buffer, n)
#         s, a, r, ns, d = zip(*batch)
#         return (torch.tensor(np.array(s), dtype=torch.float).to(device),
#                 torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
#                 torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
#                 torch.tensor(np.array(ns), dtype=torch.float).to(device),
#                 torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
#     def size(self): return len(self.buffer)

# def run_simulation(env, player, gravity, mode, coins_to_test=30):
#     env.set_difficulty(gravity)
#     state = env.reset()
#     coins_caught = 0
#     finished_coins = 0
    
#     while finished_coins < coins_to_test:
#         action = player.get_action(state)
#         next_state, reward, done, info = env.step(action)
#         state = next_state
        
#         if info['caught']:
#             coins_caught += 1
#             finished_coins += 1
#         elif info['missed']:
#             finished_coins += 1
            
#     return coins_caught / coins_to_test

# def main(args):
#     mode = args.mode
#     algo = args.algorithm
    
#     base_root_dir = os.path.join(current_dir, "logs_balancer")
#     if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
#     run_name = f"{algo}_{mode}"
#     run_id = 0
#     while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
#         run_id += 1
        
#     log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
#     os.makedirs(log_dir)
    
#     writer = SummaryWriter(log_dir=log_dir)
#     print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
#     print(f"📂 결과 저장 경로: {log_dir}")

#     # --- 플레이어 모델 로드 ---
#     base_player_dir = os.path.join(current_dir, f"logs_{mode}")
#     player_model_path = ""
    
#     if os.path.exists(base_player_dir):
#         subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
#         if subdirs:
#             subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
#             player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
    
#     if mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=True)
#         player = PlayerCnnNet(device)
        
#     if os.path.exists(player_model_path):
#         player.load_state_dict(torch.load(player_model_path, map_location=device))
#         player.eval()
#         print(f"✅ 플레이어 모델 로드: {player_model_path}")
#     else:
#         print(f"❌ 플레이어 모델 없음: {player_model_path}")
#         return

#     # --- 밸런서 모델 초기화 ---
#     if algo in ['dqn', 'oarl']:
#         balancer = BalancerQNet(device)
#         target_balancer = BalancerQNet(device)
#         target_balancer.load_state_dict(balancer.state_dict())
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
#         memory = ReplayBuffer()
#     elif algo == 'ppo':
#         balancer = BalancerPPO(device)
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
#         ppo_data = []

#     history_step = []
#     history_win = []
#     history_grav = []
#     history_reward = [] 

#     total_steps = 5000 
    
#     current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
    
#     # [수정 1] 평균 승률 변수 추가 (초기값 0.5)
#     # 이것이 '진짜 실력 추세'를 담게 됩니다.
#     avg_win_rate = 0.5 
#     epsilon = 1.0 
    
#     start_time = time.time()
    
#     # --- 학습 루프 ---
#     for step in range(total_steps):
        
#         # Soft Reset
#         is_reset_step = (step % 100 == 0) and (step > 0)
#         if is_reset_step:
#             current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
#             avg_win_rate = 0.5 # 리셋 시 추세도 초기화
        
#         # 정규화
#         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        
#         # [수정 2] Observation에 '순간 승률'이 아니라 '평균 승률'을 넣음
#         balancer_obs = np.array([avg_win_rate, norm_gravity], dtype=np.float32)
        
#         action_idx = 0
#         action_val = 0.0
#         log_prob = 0.0
        
#         # 1. 행동 결정
#         if algo in ['dqn', 'oarl']:
#             action_idx = balancer.sample_action(balancer_obs, epsilon)
#             if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
#             elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
#         elif algo == 'ppo':
#             action_val, log_prob = balancer.get_action(balancer_obs)
#             action_val = np.clip(action_val, -1.0, 1.0)
#             current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

#         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
#         # 2. 시뮬레이션 (순간 승률 측정)
#         real_win_rate = run_simulation(env, player, current_gravity, mode)
        
#         # [수정 3] 이동 평균(EMA) 업데이트
#         # alpha가 0.2라면: 기존 믿음 80% + 새로운 결과 20% 반영
#         avg_win_rate = (avg_win_rate * (1 - WIN_RATE_ALPHA)) + (real_win_rate * WIN_RATE_ALPHA)
        
#         # [수정 4] 보상 계산도 '평균 승률' 기준으로 변경
#         # 이렇게 해야 우연히 이기거나 진 것에 대해 모델이 덜 흔들림
#         dist = avg_win_rate - TARGET_WIN_RATE
        
#         # (A) 거리 보상
#         reward = 1.0 - (abs(dist) * 2.0)
        
#         # (B) 방향성 보상 (Alignment)
#         if algo == 'ppo':
#             alignment_bonus = (dist * action_val) * 5.0
#             reward += alignment_bonus

#         # (C) 엣지 케이스 처벌 (평균 승률 기준)
#         if avg_win_rate > 0.65 and action_val < 0.1:
#             reward -= 5.0 
#         if avg_win_rate < 0.15 and action_val > -0.1:
#             reward -= 2.0 

#         # (D) 가산점
#         if avg_win_rate > 0.6 and current_gravity < 1.0:
#              if action_val > 0:
#                  reward += 1.0

#         # Next State
#         next_norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         # [수정 5] Next State도 평균 승률 사용
#         next_balancer_obs = np.array([avg_win_rate, next_norm_gravity], dtype=np.float32)
        
#         done_flag = False
#         if (step + 1) % 100 == 0: 
#             done_flag = True

#         # 4. 학습 업데이트
#         if algo in ['dqn', 'oarl']:
#             memory.put((balancer_obs, action_idx, reward, next_balancer_obs, done_flag))
#             if memory.size() > 500:
#                 s, a, r, ns, d = memory.sample(128)
#                 q_out = balancer(s).gather(1, a)
#                 with torch.no_grad():
#                     max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
#                     target = r + (0.99 * max_next * (1 - d))
#                 loss = nn.functional.mse_loss(q_out, target)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#             if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
#             epsilon = max(0.05, epsilon * 0.995)
            
#         elif algo == 'ppo':
#             ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done_flag))
#             if len(ppo_data) == 64:
#                 # PPO Batch Update
#                 s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
#                 for d in ppo_data:
#                     s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
#                     ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([d[5]])
                
#                 s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
#                 a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
#                 r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
#                 ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
#                 old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
#                 d_mask = torch.tensor(np.array(done_lst), dtype=torch.float).to(device)
                
#                 for _ in range(3):
#                     td_target = r + 0.99 * balancer.critic(ns) * (1 - d_mask)
#                     delta = td_target - balancer.critic(s)
#                     delta = delta.detach().cpu().numpy()
#                     adv_lst = []
#                     adv = 0.0
#                     for dt, mask in zip(delta[::-1], done_lst[::-1]):
#                         if mask: adv = 0.0
#                         adv = 0.99 * 0.95 * adv + dt[0]
#                         adv_lst.append([adv])
#                     adv_lst.reverse()
#                     advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
#                     mu = balancer.actor(s)
#                     std = torch.exp(balancer.log_std)
#                     dist_normal = Normal(mu, std)
#                     log_prob_now = dist_normal.log_prob(a)
#                     ratio = torch.exp(log_prob_now - old_prob)
#                     surr1 = ratio * advantage
#                     surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
#                     loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
#                     optimizer.zero_grad()
#                     loss.mean().backward()
#                     optimizer.step()
#                 ppo_data = []

#         # 로그는 실제 승률과 평균 승률 모두 기록하면 분석에 좋음
#         writer.add_scalar("Train/RealWinRate", real_win_rate, step)
#         writer.add_scalar("Train/AvgWinRate", avg_win_rate, step)
#         writer.add_scalar("Train/Gravity", current_gravity, step)
#         writer.add_scalar("Train/Reward", reward, step)
        
#         history_step.append(step)
#         history_win.append(avg_win_rate) # 그래프는 부드러운 평균선으로 그리기
#         history_grav.append(current_gravity)
#         history_reward.append(reward)
        
#         if step % 20 == 0:
#             elapsed = time.time() - start_time
#             # 출력 시 두 승률을 같이 보면 차이를 알 수 있음
#             print(f"Step {step:4d} | G: {current_gravity:.2f} | RealWin: {real_win_rate*100:.0f}% | AvgWin: {avg_win_rate*100:.0f}% | Rew: {reward:.2f} | Time: {elapsed:.2f}")

#     save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
#     torch.save(balancer.state_dict(), save_path)
#     print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
#     writer.close()
    
#     print("📊 결과 그래프 생성 중...")
#     plt.figure(figsize=(10, 12)) 
    
#     plt.subplot(3, 1, 1)
#     plt.plot(history_step, history_win, label='Avg Win Rate', color='red', alpha=0.6)
#     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
#     plt.ylabel('Win Rate')
#     plt.title(f'Balancer Performance ({algo.upper()})')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 2)
#     plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
#     plt.ylabel('Gravity')
#     plt.title('Difficulty Adjustment')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 3)
#     plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
#     plt.ylabel('Reward')
#     plt.xlabel('Training Steps')
#     plt.title('Reward History')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     graph_path = os.path.join(log_dir, "training_result.png")
#     plt.savefig(graph_path)
#     print(f"📈 그래프 저장 완료: {graph_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     args = parser.parse_args()
    
#     main(args)

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import random
# import collections
# import os
# import argparse
# import time
# import matplotlib.pyplot as plt 
# from torch.utils.tensorboard import SummaryWriter
# from torch.distributions import Normal
# import sys

# # --- 루트 경로 설정 ---
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)

# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# # --- 설정 ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"🔥 학습 장치: {device}")

# # --- 하이퍼파라미터 ---
# TARGET_WIN_RATE = 0.5
# GRAVITY_MIN = 0.05
# GRAVITY_MAX = 5.0

# # EMA (지수 이동 평균) 적용 계수
# WIN_RATE_ALPHA = 0.2  

# MAX_GRAVITY_CHANGE_PPO = 0.2  
# GRAVITY_STEP_DQN = 0.05       

# class ReplayBuffer:
#     def __init__(self):
#         self.buffer = collections.deque(maxlen=20000)
#     def put(self, transition):
#         self.buffer.append(transition)
#     def sample(self, n):
#         batch = random.sample(self.buffer, n)
#         s, a, r, ns, d = zip(*batch)
#         return (torch.tensor(np.array(s), dtype=torch.float).to(device),
#                 torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
#                 torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
#                 torch.tensor(np.array(ns), dtype=torch.float).to(device),
#                 torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
#     def size(self): return len(self.buffer)

# def run_simulation(env, player, gravity, mode, coins_to_test=30):
#     env.set_difficulty(gravity)
#     state = env.reset()
#     coins_caught = 0
#     finished_coins = 0
    
#     while finished_coins < coins_to_test:
#         action = player.get_action(state)
#         next_state, reward, done, info = env.step(action)
#         state = next_state
        
#         if info['caught']:
#             coins_caught += 1
#             finished_coins += 1
#         elif info['missed']:
#             finished_coins += 1
            
#     return coins_caught / coins_to_test

# def main(args):
#     mode = args.mode
#     algo = args.algorithm
    
#     base_root_dir = os.path.join(current_dir, "logs_balancer")
#     if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
#     run_name = f"{algo}_{mode}"
#     run_id = 0
#     while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
#         run_id += 1
        
#     log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
#     os.makedirs(log_dir)
    
#     writer = SummaryWriter(log_dir=log_dir)
#     print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
#     print(f"📂 결과 저장 경로: {log_dir}")

#     # --- 플레이어 모델 로드 ---
#     base_player_dir = os.path.join(current_dir, f"logs_{mode}")
#     player_model_path = ""
    
#     if os.path.exists(base_player_dir):
#         subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
#         if subdirs:
#             subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
#             player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
    
#     if mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=True)
#         player = PlayerCnnNet(device)
        
#     if os.path.exists(player_model_path):
#         player.load_state_dict(torch.load(player_model_path, map_location=device))
#         player.eval()
#         print(f"✅ 플레이어 모델 로드: {player_model_path}")
#     else:
#         print(f"❌ 플레이어 모델 없음: {player_model_path}")
#         return

#     # --- 밸런서 모델 초기화 ---
#     if algo in ['dqn', 'oarl']:
#         balancer = BalancerQNet(device)
#         target_balancer = BalancerQNet(device)
#         target_balancer.load_state_dict(balancer.state_dict())
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
#         memory = ReplayBuffer()
#     elif algo == 'ppo':
#         balancer = BalancerPPO(device)
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
#         ppo_data = []

#     history_step = []
#     history_win = []
#     history_grav = []
#     history_reward = [] 

#     total_steps = 5000 
    
#     current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
    
#     # 평균 승률 변수 (EMA)
#     avg_win_rate = 0.5 
#     epsilon = 1.0 
    
#     start_time = time.time()
    
#     # --- 학습 루프 ---
#     for step in range(total_steps):
        
#         # Soft Reset
#         is_reset_step = (step % 100 == 0) and (step > 0)
#         if is_reset_step:
#             current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
#             avg_win_rate = 0.5 # 리셋 시 추세도 초기화
        
#         # 정규화
#         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        
#         # Observation: '평균 승률' 사용
#         balancer_obs = np.array([avg_win_rate, norm_gravity], dtype=np.float32)
        
#         action_idx = 0
#         action_val = 0.0
#         log_prob = 0.0
        
#         # 1. 행동 결정
#         if algo in ['dqn', 'oarl']:
#             action_idx = balancer.sample_action(balancer_obs, epsilon)
#             if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
#             elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
#         elif algo == 'ppo':
#             action_val, log_prob = balancer.get_action(balancer_obs)
#             action_val = np.clip(action_val, -1.0, 1.0)
#             current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

#         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
#         # 2. 시뮬레이션 (순간 승률 측정)
#         real_win_rate = run_simulation(env, player, current_gravity, mode)
        
#         # 3. 이동 평균(EMA) 업데이트
#         avg_win_rate = (avg_win_rate * (1 - WIN_RATE_ALPHA)) + (real_win_rate * WIN_RATE_ALPHA)
        
#         # --- [보상 함수 핵심 수정 구간] ---
        
#         # (A) 기본 거리 보상: 0.5에 가까울수록 점수가 큼 (최대 +1.0)
#         dist = avg_win_rate - TARGET_WIN_RATE
#         reward = 1.0 - (abs(dist) * 2.0)
        
#         # (B) [신규] Sweet Spot 보너스
#         # 0.45 ~ 0.55 사이에 들어오면 "아주 잘하고 있다"고 확실하게 칭찬 (+1.0)
#         # -> 에이전트가 0.4에서 멈추지 않고 0.5로 진입하도록 유도
#         if 0.45 <= avg_win_rate <= 0.55:
#             reward += 1.0 

#         # (C) 방향성 보상 (가중치 완화: 5.0 -> 2.0)
#         if algo == 'ppo':
#             alignment_bonus = (dist * action_val) * 2.0 
#             reward += alignment_bonus

#         # (D) 엣지 케이스 처벌 (대칭성 확보 및 공포 해소)
        
#         # Case 1: 너무 쉬움 (승률 > 0.70)
#         # 이전에는 0.65에 -5.0점이라 무서워서 못 올렸음 -> -2.0점으로 완화
#         if avg_win_rate > 0.70 and action_val < 0.0: 
#             reward -= 2.0 

#         # Case 2: 너무 어려움 (승률 < 0.30)
#         # 이전에는 0.15까지 봐줬음 -> 0.30만 돼도 위험하다고 알려줌 (반응 속도 향상)
#         if avg_win_rate < 0.30 and action_val > 0.0: 
#             reward -= 2.0 
            
#         # (E) 초반 탐색 가산점
#         if avg_win_rate > 0.6 and current_gravity < 1.0:
#              if action_val > 0:
#                  reward += 1.0
        
#         # ----------------------------------

#         # Next State
#         next_norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         next_balancer_obs = np.array([avg_win_rate, next_norm_gravity], dtype=np.float32)
        
#         done_flag = False
#         if (step + 1) % 100 == 0: 
#             done_flag = True

#         # 4. 학습 업데이트
#         if algo in ['dqn', 'oarl']:
#             memory.put((balancer_obs, action_idx, reward, next_balancer_obs, done_flag))
#             if memory.size() > 500:
#                 s, a, r, ns, d = memory.sample(128)
#                 q_out = balancer(s).gather(1, a)
#                 with torch.no_grad():
#                     max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
#                     target = r + (0.99 * max_next * (1 - d))
#                 loss = nn.functional.mse_loss(q_out, target)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#             if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
#             epsilon = max(0.05, epsilon * 0.995)
            
#         elif algo == 'ppo':
#             ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done_flag))
#             if len(ppo_data) == 64:
#                 # PPO Batch Update
#                 s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
#                 for d in ppo_data:
#                     s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
#                     ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([d[5]])
                
#                 s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
#                 a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
#                 r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
#                 ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
#                 old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
#                 d_mask = torch.tensor(np.array(done_lst), dtype=torch.float).to(device)
                
#                 for _ in range(3):
#                     td_target = r + 0.99 * balancer.critic(ns) * (1 - d_mask)
#                     delta = td_target - balancer.critic(s)
#                     delta = delta.detach().cpu().numpy()
#                     adv_lst = []
#                     adv = 0.0
#                     for dt, mask in zip(delta[::-1], done_lst[::-1]):
#                         if mask: adv = 0.0
#                         adv = 0.99 * 0.95 * adv + dt[0]
#                         adv_lst.append([adv])
#                     adv_lst.reverse()
#                     advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
#                     mu = balancer.actor(s)
#                     std = torch.exp(balancer.log_std)
#                     dist_normal = Normal(mu, std)
#                     log_prob_now = dist_normal.log_prob(a)
#                     ratio = torch.exp(log_prob_now - old_prob)
#                     surr1 = ratio * advantage
#                     surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
#                     loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
#                     optimizer.zero_grad()
#                     loss.mean().backward()
#                     optimizer.step()
#                 ppo_data = []

#         writer.add_scalar("Train/RealWinRate", real_win_rate, step)
#         writer.add_scalar("Train/AvgWinRate", avg_win_rate, step)
#         writer.add_scalar("Train/Gravity", current_gravity, step)
#         writer.add_scalar("Train/Reward", reward, step)
        
#         history_step.append(step)
#         history_win.append(avg_win_rate)
#         history_grav.append(current_gravity)
#         history_reward.append(reward)
        
#         if step % 20 == 0:
#             elapsed = time.time() - start_time
#             print(f"Step {step:4d} | G: {current_gravity:.2f} | RealWin: {real_win_rate*100:.0f}% | AvgWin: {avg_win_rate*100:.0f}% | Rew: {reward:.2f} | Time: {elapsed:.2f}")

#     save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
#     torch.save(balancer.state_dict(), save_path)
#     print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
#     writer.close()
    
#     print("📊 결과 그래프 생성 중...")
#     plt.figure(figsize=(10, 12)) 
    
#     plt.subplot(3, 1, 1)
#     plt.plot(history_step, history_win, label='Avg Win Rate', color='red', alpha=0.6)
#     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
#     plt.ylabel('Win Rate')
#     plt.title(f'Balancer Performance ({algo.upper()})')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 2)
#     plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
#     plt.ylabel('Gravity')
#     plt.title('Difficulty Adjustment')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 3)
#     plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
#     plt.ylabel('Reward')
#     plt.xlabel('Training Steps')
#     plt.title('Reward History')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     graph_path = os.path.join(log_dir, "training_result.png")
#     plt.savefig(graph_path)
#     print(f"📈 그래프 저장 완료: {graph_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     args = parser.parse_args()
    
#     main(args)

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import random
# import collections
# import os
# import argparse
# import time
# import matplotlib.pyplot as plt 
# from torch.utils.tensorboard import SummaryWriter
# from torch.distributions import Normal
# import sys

# # --- 루트 경로 설정 ---
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)

# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# # --- 설정 ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"🔥 학습 장치: {device}")

# # --- 하이퍼파라미터 ---
# TARGET_WIN_RATE = 0.5
# GRAVITY_MIN = 0.05
# GRAVITY_MAX = 5.0
# SWEET_MIN = TARGET_WIN_RATE - (TARGET_WIN_RATE / 10.0)
# SWEET_MAX = TARGET_WIN_RATE + (TARGET_WIN_RATE / 10.0)

# # EMA (지수 이동 평균) 적용 계수
# WIN_RATE_ALPHA = 0.2  

# MAX_GRAVITY_CHANGE_PPO = 0.2  
# GRAVITY_STEP_DQN = 0.05       

# class ReplayBuffer:
#     def __init__(self):
#         self.buffer = collections.deque(maxlen=20000)
#     def put(self, transition):
#         self.buffer.append(transition)
#     def sample(self, n):
#         batch = random.sample(self.buffer, n)
#         s, a, r, ns, d = zip(*batch)
#         return (torch.tensor(np.array(s), dtype=torch.float).to(device),
#                 torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
#                 torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
#                 torch.tensor(np.array(ns), dtype=torch.float).to(device),
#                 torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
#     def size(self): return len(self.buffer)

# def run_simulation(env, player, gravity, mode, coins_to_test=30):
#     env.set_difficulty(gravity)
#     state = env.reset()
#     coins_caught = 0
#     finished_coins = 0
    
#     while finished_coins < coins_to_test:
#         action = player.get_action(state)
#         next_state, reward, done, info = env.step(action)
#         state = next_state
        
#         if info['caught']:
#             coins_caught += 1
#             finished_coins += 1
#         elif info['missed']:
#             finished_coins += 1
            
#     return coins_caught / coins_to_test

# def main(args):
#     mode = args.mode
#     algo = args.algorithm
    
#     base_root_dir = os.path.join(current_dir, "logs_balancer")
#     if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
#     run_name = f"{algo}_{mode}"
#     run_id = 0
#     while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
#         run_id += 1
        
#     log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
#     os.makedirs(log_dir)
    
#     writer = SummaryWriter(log_dir=log_dir)
#     print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
#     print(f"📂 결과 저장 경로: {log_dir}")

#     # --- [수정] 플레이어 모델 경로 결정 로직 ---
#     player_model_path = args.player_path # 1. 인자로 받은 경로 우선 확인

#     # 2. 인자가 없다면(None), 자동 검색 시도
#     if player_model_path is None:
#         base_player_dir = os.path.join(current_dir, f"logs_{mode}")
#         if os.path.exists(base_player_dir):
#             subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
#             if subdirs:
#                 # 폴더명 끝의 숫자 기준으로 정렬 (예: dqn_player_mlp_0)
#                 subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
#                 player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
#                 print(f"🔍 자동 검색된 최신 모델: {player_model_path}")
    
#     # 3. 모델 로드 준비
#     if mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=True)
#         player = PlayerCnnNet(device)
        
#     # 4. 실제 로드 수행
#     if player_model_path and os.path.exists(player_model_path):
#         player.load_state_dict(torch.load(player_model_path, map_location=device))
#         player.eval()
#         print(f"✅ 플레이어 모델 로드 성공: {player_model_path}")
#     else:
#         print(f"❌ 플레이어 모델을 찾을 수 없음: {player_model_path}")
#         print("   -> --player_path로 직접 지정하거나, logs 폴더를 확인하세요.")
#         return

#     # --- 밸런서 모델 초기화 ---
#     if algo in ['dqn', 'oarl']:
#         balancer = BalancerQNet(device)
#         target_balancer = BalancerQNet(device)
#         target_balancer.load_state_dict(balancer.state_dict())
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
#         memory = ReplayBuffer()
#     elif algo == 'ppo':
#         balancer = BalancerPPO(device)
#         optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
#         ppo_data = []

#     history_step = []
#     history_win = []
#     history_grav = []
#     history_reward = [] 

#     total_steps = 5000 
    
#     current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
    
#     # 평균 승률 변수 (EMA)
#     avg_win_rate = 0.5 
#     epsilon = 1.0 
    
#     start_time = time.time()
    
#     # --- 학습 루프 ---
#     for step in range(total_steps):
        
#         # Soft Reset
#         is_reset_step = (step % 100 == 0) and (step > 0)
#         if is_reset_step:
#             current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
#             avg_win_rate = 0.5 # 리셋 시 추세도 초기화
        
#         # 정규화
#         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        
#         # Observation: '평균 승률' 사용
#         balancer_obs = np.array([avg_win_rate, norm_gravity], dtype=np.float32)
        
#         action_idx = 0
#         action_val = 0.0
#         log_prob = 0.0
        
#         # 1. 행동 결정
#         if algo in ['dqn', 'oarl']:
#             action_idx = balancer.sample_action(balancer_obs, epsilon)
#             if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
#             elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
#         elif algo == 'ppo':
#             action_val, log_prob = balancer.get_action(balancer_obs)
#             action_val = np.clip(action_val, -1.0, 1.0)
#             current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

#         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
#         # 2. 시뮬레이션 (순간 승률 측정)
#         real_win_rate = run_simulation(env, player, current_gravity, mode)
        
#         # 3. 이동 평균(EMA) 업데이트
#         avg_win_rate = (avg_win_rate * (1 - WIN_RATE_ALPHA)) + (real_win_rate * WIN_RATE_ALPHA)
        
#         # --- [보상 함수] ---
        
#         # (A) 기본 거리 보상
#         dist = avg_win_rate - TARGET_WIN_RATE
#         reward = 1.0 - (abs(dist) * 2.0)
        
#         # (B) Sweet Spot 보너스
#         if SWEET_MIN <= avg_win_rate <= SWEET_MAX:
#             reward += 1.0 

#         # (C) 방향성 보상
#         if algo == 'ppo':
#             alignment_bonus = (dist * action_val) * 2.0 
#             reward += alignment_bonus

#         # (D) 엣지 케이스 처벌 (대칭성 확보)
#         # Case 1: 너무 쉬움 (승률 > 0.70)
#         if avg_win_rate > 0.70 and action_val < 0.0: 
#             reward -= 2.0 

#         # Case 2: 너무 어려움 (승률 < 0.30)
#         if avg_win_rate < 0.30 and action_val > 0.0: 
#             reward -= 2.0 
            
#         # (E) 초반 탐색 가산점
#         if avg_win_rate > 0.6 and current_gravity < 1.0:
#              if action_val > 0:
#                  reward += 1.0
        
#         # ----------------------------------

#         # Next State
#         next_norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         next_balancer_obs = np.array([avg_win_rate, next_norm_gravity], dtype=np.float32)
        
#         done_flag = False
#         if (step + 1) % 100 == 0: 
#             done_flag = True

#         # 4. 학습 업데이트
#         if algo in ['dqn', 'oarl']:
#             memory.put((balancer_obs, action_idx, reward, next_balancer_obs, done_flag))
#             if memory.size() > 500:
#                 s, a, r, ns, d = memory.sample(128)
#                 q_out = balancer(s).gather(1, a)
#                 with torch.no_grad():
#                     max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
#                     target = r + (0.99 * max_next * (1 - d))
#                 loss = nn.functional.mse_loss(q_out, target)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#             if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
#             epsilon = max(0.05, epsilon * 0.995)
            
#         elif algo == 'ppo':
#             ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done_flag))
#             if len(ppo_data) == 64:
#                 # PPO Batch Update
#                 s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
#                 for d in ppo_data:
#                     s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
#                     ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([d[5]])
                
#                 s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
#                 a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
#                 r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
#                 ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
#                 old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
#                 d_mask = torch.tensor(np.array(done_lst), dtype=torch.float).to(device)
                
#                 for _ in range(3):
#                     td_target = r + 0.99 * balancer.critic(ns) * (1 - d_mask)
#                     delta = td_target - balancer.critic(s)
#                     delta = delta.detach().cpu().numpy()
#                     adv_lst = []
#                     adv = 0.0
#                     for dt, mask in zip(delta[::-1], done_lst[::-1]):
#                         if mask: adv = 0.0
#                         adv = 0.99 * 0.95 * adv + dt[0]
#                         adv_lst.append([adv])
#                     adv_lst.reverse()
#                     advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
#                     mu = balancer.actor(s)
#                     std = torch.exp(balancer.log_std)
#                     dist_normal = Normal(mu, std)
#                     log_prob_now = dist_normal.log_prob(a)
#                     ratio = torch.exp(log_prob_now - old_prob)
#                     surr1 = ratio * advantage
#                     surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
#                     loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
#                     optimizer.zero_grad()
#                     loss.mean().backward()
#                     optimizer.step()
#                 ppo_data = []

#         writer.add_scalar("Train/RealWinRate", real_win_rate, step)
#         writer.add_scalar("Train/AvgWinRate", avg_win_rate, step)
#         writer.add_scalar("Train/Gravity", current_gravity, step)
#         writer.add_scalar("Train/Reward", reward, step)
        
#         history_step.append(step)
#         history_win.append(avg_win_rate)
#         history_grav.append(current_gravity)
#         history_reward.append(reward)
        
#         if step % 20 == 0:
#             elapsed = time.time() - start_time
#             print(f"Step {step:4d} | G: {current_gravity:.2f} | RealWin: {real_win_rate*100:.0f}% | AvgWin: {avg_win_rate*100:.0f}% | Rew: {reward:.2f} | Time: {elapsed:.2f}")

#     save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
#     torch.save(balancer.state_dict(), save_path)
#     print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
#     writer.close()
    
#     print("📊 결과 그래프 생성 중...")
#     plt.figure(figsize=(10, 12)) 
    
#     plt.subplot(3, 1, 1)
#     plt.plot(history_step, history_win, label='Avg Win Rate', color='red', alpha=0.6)
#     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
#     plt.ylabel('Win Rate')
#     plt.title(f'Balancer Performance ({algo.upper()})')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 2)
#     plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
#     plt.ylabel('Gravity')
#     plt.title('Difficulty Adjustment')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.subplot(3, 1, 3)
#     plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
#     plt.ylabel('Reward')
#     plt.xlabel('Training Steps')
#     plt.title('Reward History')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     graph_path = os.path.join(log_dir, "training_result.png")
#     plt.savefig(graph_path)
#     print(f"📈 그래프 저장 완료: {graph_path}")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     # [수정] 인자 추가
#     parser.add_argument('--player_path', type=str, default=None, help="학습에 사용할 특정 플레이어 모델 경로")
#     args = parser.parse_args()
    
#     main(args)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import collections
import os
import argparse
import time
import matplotlib.pyplot as plt 
from torch.utils.tensorboard import SummaryWriter
from torch.distributions import Normal
import sys

# --- 루트 경로 설정 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGamePlayerCNN import PlayerCnnNet
from CoinGameBalancer import BalancerQNet, BalancerPPO

# --- 설정 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 학습 장치: {device}")

# --- 하이퍼파라미터 ---
TARGET_WIN_RATE = 0.5
GRAVITY_MIN = 0.05
GRAVITY_MAX = 5.0
SWEET_MIN = TARGET_WIN_RATE - (TARGET_WIN_RATE / 10.0)
SWEET_MAX = TARGET_WIN_RATE + (TARGET_WIN_RATE / 10.0)

# EMA (지수 이동 평균) 적용 계수
WIN_RATE_ALPHA = 0.2  

MAX_GRAVITY_CHANGE_PPO = 0.2  
GRAVITY_STEP_DQN = 0.05       

class ReplayBuffer:
    def __init__(self):
        self.buffer = collections.deque(maxlen=20000)
    def put(self, transition):
        self.buffer.append(transition)
    def sample(self, n):
        batch = random.sample(self.buffer, n)
        s, a, r, ns, d = zip(*batch)
        return (torch.tensor(np.array(s), dtype=torch.float).to(device),
                torch.tensor(np.array(a), dtype=torch.int64).unsqueeze(1).to(device),
                torch.tensor(np.array(r), dtype=torch.float).unsqueeze(1).to(device),
                torch.tensor(np.array(ns), dtype=torch.float).to(device),
                torch.tensor(np.array(d), dtype=torch.float).unsqueeze(1).to(device))
    def size(self): return len(self.buffer)

def run_simulation(env, player, gravity, mode, coins_to_test=30):
    env.set_difficulty(gravity)
    state = env.reset()
    coins_caught = 0
    finished_coins = 0
    
    while finished_coins < coins_to_test:
        action = player.get_action(state)
        next_state, reward, done, info = env.step(action)
        state = next_state
        
        if info['caught']:
            coins_caught += 1
            finished_coins += 1
        elif info['missed']:
            finished_coins += 1
            
    return coins_caught / coins_to_test

def main(args):
    mode = args.mode
    algo = args.algorithm
    
    base_root_dir = os.path.join(current_dir, "logs_balancer")
    if not os.path.exists(base_root_dir): os.makedirs(base_root_dir)
    
    run_name = f"{algo}_{mode}"
    run_id = 0
    while os.path.exists(os.path.join(base_root_dir, f"{run_name}_{run_id}")):
        run_id += 1
        
    log_dir = os.path.join(base_root_dir, f"{run_name}_{run_id}")
    os.makedirs(log_dir)
    
    writer = SummaryWriter(log_dir=log_dir)
    print(f"🚀 설정: 모드=[{mode}], 알고리즘=[{algo}]")
    print(f"📂 결과 저장 경로: {log_dir}")

    # --- [수정] 플레이어 모델 경로 결정 로직 ---
    player_model_path = args.player_path # 1. 인자로 받은 경로 우선 확인

    # 2. 인자가 없다면(None), 자동 검색 시도
    if player_model_path is None:
        base_player_dir = os.path.join(current_dir, f"logs_{mode}")
        if os.path.exists(base_player_dir):
            subdirs = [d for d in os.listdir(base_player_dir) if os.path.isdir(os.path.join(base_player_dir, d))]
            if subdirs:
                # 폴더명 끝의 숫자 기준으로 정렬 (예: dqn_player_mlp_0)
                subdirs.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
                player_model_path = os.path.join(base_player_dir, subdirs[-1], f"dqn_player_{mode}_final.pth")
                print(f"🔍 자동 검색된 최신 모델: {player_model_path}")
    
    # 3. 모델 로드 준비
    if mode == 'mlp':
        env = CoinGameEnv(use_image=False, headless=True)
        player = PlayerQNet(device)
    else:
        env = CoinGameEnv(use_image=True, headless=True)
        player = PlayerCnnNet(device)
        
    # 4. 실제 로드 수행
    if player_model_path and os.path.exists(player_model_path):
        player.load_state_dict(torch.load(player_model_path, map_location=device))
        player.eval()
        print(f"✅ 플레이어 모델 로드 성공: {player_model_path}")
    else:
        print(f"❌ 플레이어 모델을 찾을 수 없음: {player_model_path}")
        print("   -> --player_path로 직접 지정하거나, logs 폴더를 확인하세요.")
        return

    # --- 밸런서 모델 초기화 ---
    if algo in ['dqn', 'oarl']:
        balancer = BalancerQNet(device)
        target_balancer = BalancerQNet(device)
        target_balancer.load_state_dict(balancer.state_dict())
        optimizer = optim.Adam(balancer.parameters(), lr=0.0005)
        memory = ReplayBuffer()
    elif algo == 'ppo':
        balancer = BalancerPPO(device)
        optimizer = optim.Adam(balancer.parameters(), lr=0.0003)
        ppo_data = []

    history_step = []
    history_win = []
    history_grav = []
    history_reward = [] 

    total_steps = 5000 
    
    current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
    
    # 평균 승률 변수 (EMA)
    avg_win_rate = 0.5 
    prev_avg_win_rate = avg_win_rate
    epsilon = 1.0 
    
    start_time = time.time()
    
    # --- 학습 루프 ---
    for step in range(total_steps):
        
        # Soft Reset
        is_reset_step = (step % 100 == 0) and (step > 0)
        if is_reset_step:
            current_gravity = random.uniform(GRAVITY_MIN, GRAVITY_MAX)
            avg_win_rate = 0.5 # 리셋 시 추세도 초기화
            prev_avg_win_rate = avg_win_rate
        
        # 정규화
        norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        
        # [주의] Observation에는 현재 모델 구조상 2개(승률, 난이도)만 들어갑니다.
        # 만약 Trend까지 넣으려면 모델(CoinGameBalancer.py)의 input_dim을 3으로 늘려야 합니다.
        # 여기서는 Reward 계산에만 Trend를 활용합니다.
        balancer_obs = np.array([avg_win_rate, norm_gravity], dtype=np.float32)
        
        action_idx = 0
        action_val = 0.0
        log_prob = 0.0
        
        # 1. 행동 결정
        if algo in ['dqn', 'oarl']:
            action_idx = balancer.sample_action(balancer_obs, epsilon)
            if action_idx == 0: current_gravity -= GRAVITY_STEP_DQN
            elif action_idx == 2: current_gravity += GRAVITY_STEP_DQN
        elif algo == 'ppo':
            action_val, log_prob = balancer.get_action(balancer_obs)
            action_val = np.clip(action_val, -1.0, 1.0)
            current_gravity += (action_val * MAX_GRAVITY_CHANGE_PPO)

        current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        
        # 2. 시뮬레이션
        real_win_rate = run_simulation(env, player, current_gravity, mode)
        
        # 3. 이동 평균(EMA) 업데이트
        avg_win_rate = (avg_win_rate * (1 - WIN_RATE_ALPHA)) + (real_win_rate * WIN_RATE_ALPHA)
        
        # [추가] 추세(Trend) 계산: +면 승률 상승 중, -면 하락 중
        win_rate_trend = avg_win_rate - prev_avg_win_rate 

        # --- [보상 함수: 이상치 대응형] ---
        
        # 상태 정의
        is_safe = 0.4 <= avg_win_rate <= 0.6    # 안전 구간 (개입 X)
        is_dangerous_hard = avg_win_rate < 0.3  # 너무 어려움 (개입 O)
        is_dangerous_easy = avg_win_rate > 0.7  # 너무 쉬움 (개입 O)
        
        action_magnitude = abs(action_val) if algo == 'ppo' else (1.0 if action_idx != 1 else 0.0)
        reward = 0.0

        if is_safe:
            # [철학] 안전할 땐 '가만히(Action=0)' 있는 게 최고
            if action_magnitude < 0.1: 
                reward = 2.0 
            else:
                reward = -0.5 # 불필요한 개입 감점
                
        elif is_dangerous_hard:
            # [철학] 어려울 땐 '낮춰야(Action<0)' 함
            # [추세 반영] 이미 승률이 오르고 있다면(Trend > 0), 굳이 개입 안 해도 될 수 있음
            if win_rate_trend > 0.02: 
                reward = 0.5 # 자정 작용 중이므로 관망 보상
            elif (algo == 'ppo' and action_val < -0.1) or (algo != 'ppo' and action_idx == 0):
                reward = 2.0 + abs(avg_win_rate - 0.5) * 2.0 # 적극 개입 보상
            else:
                reward = -2.0 # 방치 시 처벌
                
        elif is_dangerous_easy:
            # [철학] 쉬울 땐 '높여야(Action>0)' 함
            if win_rate_trend < -0.02:
                reward = 0.5 # 자정 작용 중
            elif (algo == 'ppo' and action_val > 0.1) or (algo != 'ppo' and action_idx == 2):
                reward = 2.0 + abs(avg_win_rate - 0.5) * 2.0
            else:
                reward = -2.0

        else:
            # 애매한 구간 (0.3~0.4, 0.6~0.7)
            # 천천히 정상화 유도
            dist = avg_win_rate - TARGET_WIN_RATE
            is_correct_direction = (dist > 0 and (action_val > 0 or action_idx == 2)) or \
                                   (dist < 0 and (action_val < 0 or action_idx == 0))
            if is_correct_direction:
                reward = 0.5
            else:
                reward = -0.1
        
        # ----------------------------------

        # [추가] 다음 스텝을 위해 현재 승률을 '이전 승률'로 저장
        prev_avg_win_rate = avg_win_rate

        # Next State
        next_norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        next_balancer_obs = np.array([avg_win_rate, next_norm_gravity], dtype=np.float32)
        
        done_flag = False
        if (step + 1) % 100 == 0: 
            done_flag = True

        # 4. 학습 업데이트
        if algo in ['dqn', 'oarl']:
            memory.put((balancer_obs, action_idx, reward, next_balancer_obs, done_flag))
            if memory.size() > 500:
                s, a, r, ns, d = memory.sample(128)
                q_out = balancer(s).gather(1, a)
                with torch.no_grad():
                    max_next = target_balancer(ns).max(1)[0].unsqueeze(1)
                    target = r + (0.99 * max_next * (1 - d))
                loss = nn.functional.mse_loss(q_out, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if step % 20 == 0: target_balancer.load_state_dict(balancer.state_dict())
            epsilon = max(0.05, epsilon * 0.995)
            
        elif algo == 'ppo':
            ppo_data.append((balancer_obs, action_val, reward, next_balancer_obs, log_prob, done_flag))
            if len(ppo_data) == 64:
                # PPO Batch Update
                s_lst, a_lst, r_lst, ns_lst, prob_lst, done_lst = [], [], [], [], [], []
                for d in ppo_data:
                    s_lst.append(d[0]); a_lst.append([d[1]]); r_lst.append([d[2]])
                    ns_lst.append(d[3]); prob_lst.append([d[4]]); done_lst.append([d[5]])
                
                s = torch.tensor(np.array(s_lst), dtype=torch.float).to(device)
                a = torch.tensor(np.array(a_lst), dtype=torch.float).to(device)
                r = torch.tensor(np.array(r_lst), dtype=torch.float).to(device)
                ns = torch.tensor(np.array(ns_lst), dtype=torch.float).to(device)
                old_prob = torch.tensor(np.array(prob_lst), dtype=torch.float).to(device)
                d_mask = torch.tensor(np.array(done_lst), dtype=torch.float).to(device)
                
                for _ in range(3):
                    td_target = r + 0.99 * balancer.critic(ns) * (1 - d_mask)
                    delta = td_target - balancer.critic(s)
                    delta = delta.detach().cpu().numpy()
                    adv_lst = []
                    adv = 0.0
                    for dt, mask in zip(delta[::-1], done_lst[::-1]):
                        if mask: adv = 0.0
                        adv = 0.99 * 0.95 * adv + dt[0]
                        adv_lst.append([adv])
                    adv_lst.reverse()
                    advantage = torch.tensor(adv_lst, dtype=torch.float).to(device)
                    
                    mu = balancer.actor(s)
                    std = torch.exp(balancer.log_std)
                    dist_normal = Normal(mu, std)
                    log_prob_now = dist_normal.log_prob(a)
                    ratio = torch.exp(log_prob_now - old_prob)
                    surr1 = ratio * advantage
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantage
                    loss = -torch.min(surr1, surr2) + 0.5 * nn.functional.mse_loss(balancer.critic(s), td_target.detach())
                    optimizer.zero_grad()
                    loss.mean().backward()
                    optimizer.step()
                ppo_data = []

        writer.add_scalar("Train/RealWinRate", real_win_rate, step)
        writer.add_scalar("Train/AvgWinRate", avg_win_rate, step)
        writer.add_scalar("Train/Gravity", current_gravity, step)
        writer.add_scalar("Train/Reward", reward, step)
        
        history_step.append(step)
        history_win.append(avg_win_rate)
        history_grav.append(current_gravity)
        history_reward.append(reward)
        
        if step % 20 == 0:
            elapsed = time.time() - start_time
            print(f"Step {step:4d} | G: {current_gravity:.2f} | RealWin: {real_win_rate*100:.0f}% | AvgWin: {avg_win_rate*100:.0f}% | Rew: {reward:.2f} | Time: {elapsed:.2f}")

    save_path = os.path.join(log_dir, f"{algo}_balancer_final.pth")
    torch.save(balancer.state_dict(), save_path)
    print(f"✅ [{algo.upper()}] 모델 저장 완료: {save_path}")
    writer.close()
    
    print("📊 결과 그래프 생성 중...")
    plt.figure(figsize=(10, 12)) 
    
    plt.subplot(3, 1, 1)
    plt.plot(history_step, history_win, label='Avg Win Rate', color='red', alpha=0.6)
    plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
    plt.ylabel('Win Rate')
    plt.title(f'Balancer Performance ({algo.upper()})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 1, 2)
    plt.plot(history_step, history_grav, label='Gravity', color='blue', alpha=0.7)
    plt.ylabel('Gravity')
    plt.title('Difficulty Adjustment')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 1, 3)
    plt.plot(history_step, history_reward, label='Reward', color='purple', alpha=0.7, linewidth=1)
    plt.ylabel('Reward')
    plt.xlabel('Training Steps')
    plt.title('Reward History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    graph_path = os.path.join(log_dir, "training_result.png")
    plt.savefig(graph_path)
    print(f"📈 그래프 저장 완료: {graph_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
    # [수정] 인자 추가
    parser.add_argument('--player_path', type=str, default=None, help="학습에 사용할 특정 플레이어 모델 경로")
    args = parser.parse_args()
    
    main(args)