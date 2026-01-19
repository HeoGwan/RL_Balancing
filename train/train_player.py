# # # import torch
# # # import torch.nn as nn
# # # import torch.optim as optim
# # # import numpy as np
# # # import random
# # # import collections
# # # import os
# # # import argparse
# # # import time
# # # import csv
# # # import matplotlib.pyplot as plt
# # # from torch.utils.tensorboard import SummaryWriter

# # # # --- 커스텀 모듈 임포트 ---
# # # from CoinGameEnv import CoinGameEnv
# # # from CoinGamePlayer import PlayerQNet
# # # from CoinGamePlayerCNN import PlayerCnnNet

# # # # --- 기본 설정 ---
# # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # print(f"🔥 학습 장치: {device}")

# # # # --- [수정] Step 기반 하이퍼파라미터 설정 ---
# # # def get_hyperparameters(mode):
# # #     common_params = {
# # #         'GAMMA': 0.99,
# # #         'BUFFER_LIMIT': 100000,     
# # #         'LEARNING_STARTS': 2000,    
# # #         'TRAIN_FREQUENCY': 4,       
# # #         'TARGET_UPDATE_FREQ': 1000, 
# # #         'TOTAL_TIMESTEPS': 500000,  
# # #         'PRINT_INTERVAL': 20,       # [복구] 누락되었던 로그 출력 주기 설정 추가
# # #     }
    
# # #     if mode == 'mlp':
# # #         specific_params = {
# # #             'BATCH_SIZE': 128,
# # #             'LR': 0.0005,
# # #             'START_EPS': 1.0,
# # #             'END_EPS': 0.05,
# # #             'EPS_FRACTION': 0.5, 
# # #         }
# # #     else: # cnn
# # #         specific_params = {
# # #             'BATCH_SIZE': 32,    
# # #             'LR': 0.0001,        
# # #             'START_EPS': 1.0,
# # #             'END_EPS': 0.01,
# # #             'EPS_FRACTION': 0.3, 
# # #         }
    
# # #     return {**common_params, **specific_params}

# # # # --- [추가] 선형 Epsilon 감소 함수 (Code A 스타일) ---
# # # def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
# # #     slope = (end_e - start_e) / duration
# # #     return max(slope * t + start_e, end_e)

# # # # --- Replay Buffer (변경 없음) ---
# # # class ReplayBuffer:
# # #     def __init__(self, buffer_limit):
# # #         self.buffer = collections.deque(maxlen=buffer_limit)
    
# # #     def put(self, transition):
# # #         self.buffer.append(transition)
    
# # #     def sample(self, n):
# # #         mini_batch = random.sample(self.buffer, n)
        
# # #         s_lst = np.array([x[0] for x in mini_batch])
# # #         a_lst = np.array([x[1] for x in mini_batch])
# # #         r_lst = np.array([x[2] for x in mini_batch])
# # #         ns_lst = np.array([x[3] for x in mini_batch])
# # #         d_lst = np.array([x[4] for x in mini_batch])
        
# # #         return (torch.tensor(s_lst, dtype=torch.float).to(device),
# # #                 torch.tensor(a_lst, dtype=torch.int64).unsqueeze(1).to(device),
# # #                 torch.tensor(r_lst, dtype=torch.float).unsqueeze(1).to(device),
# # #                 torch.tensor(ns_lst, dtype=torch.float).to(device),
# # #                 torch.tensor(d_lst, dtype=torch.float).unsqueeze(1).to(device))
    
# # #     def size(self):
# # #         return len(self.buffer)

# # # # --- 학습 함수 ---
# # # def train_step(q_net, target_net, optimizer, memory, hp):
# # #     gamma = hp['GAMMA']
# # #     batch_size = hp['BATCH_SIZE']
    
# # #     s, a, r, ns, d = memory.sample(batch_size)
# # #     q_out = q_net(s)
# # #     q_val = q_out.gather(1, a)
    
# # #     with torch.no_grad():
# # #         max_next_q = target_net(ns).max(1)[0].unsqueeze(1)
# # #         target = r + (gamma * max_next_q * (1 - d))
    
# # #     # Code B의 장점인 Smooth L1 Loss 유지 (안정성)
# # #     loss = nn.functional.smooth_l1_loss(q_val, target)
    
# # #     optimizer.zero_grad()
# # #     loss.backward()
# # #     torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0) # 안전장치 유지
# # #     optimizer.step()
    
# # #     return loss.item()

# # # # --- 메인 실행 로직 (구조 대폭 변경) ---
# # # def main(args):
# # #     mode = args.mode
# # #     hp = get_hyperparameters(mode)
# # #     model_name = f"dqn_player_{mode}"
    
# # #     # 경로 설정
# # #     current_file_dir = os.path.dirname(os.path.abspath(__file__))
# # #     base_dir = os.path.join(current_file_dir, f"logs_{mode}")
# # #     if not os.path.exists(base_dir): os.makedirs(base_dir)
    
# # #     run_id = 0
# # #     while os.path.exists(os.path.join(base_dir, f"{model_name}_{run_id}")):
# # #         run_id += 1
    
# # #     log_dir = os.path.join(base_dir, f"{model_name}_{run_id}")
# # #     os.makedirs(log_dir)
    
# # #     # CSV 설정
# # #     csv_path = os.path.join(log_dir, "training_log.csv")
# # #     csv_file = open(csv_path, 'w', newline='', encoding='utf-8')
# # #     csv_writer = csv.writer(csv_file)
# # #     csv_writer.writerow(['Step', 'Episode', 'Score', 'Avg_Loss', 'Epsilon', 'Time_Elapsed'])
# # #     print(f"📝 CSV 로그 저장 경로: {csv_path}")

# # #     writer = SummaryWriter(log_dir=log_dir)
# # #     print(f"🚀 [{mode.upper()}] 모드로 학습을 시작합니다. (Total Steps: {hp['TOTAL_TIMESTEPS']})")
    
# # #     # 환경 및 모델 초기화
# # #     if mode == 'mlp':
# # #         env = CoinGameEnv(use_image=False, headless=True) 
# # #         q_net = PlayerQNet(device)
# # #         target_net = PlayerQNet(device)
# # #     elif mode == 'cnn':
# # #         env = CoinGameEnv(use_image=True, headless=True) 
# # #         q_net = PlayerCnnNet(device)
# # #         target_net = PlayerCnnNet(device)
        
# # #     # [중요] 난이도 초기값은 쉽게 설정 (학습 초반용)
# # #     env.set_difficulty(0.05) 
    
# # #     target_net.load_state_dict(q_net.state_dict())
# # #     optimizer = optim.Adam(q_net.parameters(), lr=hp['LR'])
# # #     memory = ReplayBuffer(hp['BUFFER_LIMIT'])
    
# # #     # 기록용 변수
# # #     start_time = time.time()
# # #     state = env.reset()
    
# # #     episode_num = 0
# # #     episode_reward = 0
# # #     loss_list = []
    
# # #     # --- [핵심] Step 기반 학습 루프 ---
# # #     for global_step in range(hp['TOTAL_TIMESTEPS']):
        
# # #         # 1. Epsilon 계산 (Linear Decay)
# # #         epsilon = linear_schedule(hp['START_EPS'], hp['END_EPS'], 
# # #                                   hp['EPS_FRACTION'] * hp['TOTAL_TIMESTEPS'], global_step)
        
# # #         # 2. 행동 결정
# # #         if random.random() < epsilon:
# # #             action = random.randint(0, 2) # 랜덤 (0:Left, 1:Stay, 2:Right 가정)
# # #         else:
# # #             action = q_net.get_action(state) # 모델 예측
            
# # #         # 3. 환경 진행
# # #         next_state, reward, done, info = env.step(action)
# # #         episode_reward += reward
        
# # #         # 4. 버퍼 저장
# # #         memory.put((state, action, reward, next_state, done))
# # #         state = next_state
        
# # #         # 5. 학습 (Learning Starts 이후 & 주기적으로)
# # #         if global_step > hp['LEARNING_STARTS']:
# # #             if global_step % hp['TRAIN_FREQUENCY'] == 0:
# # #                 loss = train_step(q_net, target_net, optimizer, memory, hp)
# # #                 loss_list.append(loss)
                
# # #             # 6. 타겟 네트워크 업데이트 (Step 주기)
# # #             if global_step % hp['TARGET_UPDATE_FREQ'] == 0:
# # #                 target_net.load_state_dict(q_net.state_dict())
        
# # #         # 7. 에피소드 종료 처리
# # #         if done:
# # #             episode_num += 1
# # #             avg_loss = np.mean(loss_list) if loss_list else 0
# # #             elapsed = time.time() - start_time
            
# # #             # 로그 출력
# # #             if episode_num % hp['PRINT_INTERVAL'] == 0:
# # #                 print(f"Step: {global_step}, Epi: {episode_num}, Score: {episode_reward:.1f}, Loss: {avg_loss:.4f}, Eps: {epsilon:.2f}, Time: {elapsed:.0f}s")
# # #                 writer.add_scalar("Train/Score", episode_reward, global_step)
# # #                 writer.add_scalar("Train/Loss", avg_loss, global_step)
# # #                 writer.add_scalar("Train/Epsilon", epsilon, global_step)
            
# # #             # CSV 저장
# # #             csv_writer.writerow([global_step, episode_num, episode_reward, avg_loss, epsilon, elapsed])
# # #             if episode_num % 10 == 0: csv_file.flush()
            
# # #             # 변수 초기화
# # #             state = env.reset()
# # #             episode_reward = 0
# # #             loss_list = []
            
# # #             # 체크포인트 저장
# # #             if episode_num % 500 == 0:
# # #                 save_path = os.path.join(log_dir, f"{model_name}_step{global_step}.pth")
# # #                 torch.save(q_net.state_dict(), save_path)

# # #     # 학습 종료
# # #     csv_file.close()
# # #     final_path = os.path.join(log_dir, f"{model_name}_final.pth")
# # #     torch.save(q_net.state_dict(), final_path)
# # #     print(f"✅ 학습 완료! 최종 모델 저장: {final_path}")
# # #     writer.close()

# # # if __name__ == "__main__":
# # #     parser = argparse.ArgumentParser()
# # #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# # #     args = parser.parse_args()
# # #     main(args)

# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # import numpy as np
# # import random
# # import collections
# # import os
# # import argparse
# # import time
# # import csv
# # import matplotlib.pyplot as plt
# # from torch.utils.tensorboard import SummaryWriter

# # # --- 커스텀 모듈 임포트 ---
# # from CoinGameEnv import CoinGameEnv
# # from CoinGamePlayer import PlayerQNet
# # from CoinGamePlayerCNN import PlayerCnnNet

# # # --- 기본 설정 ---
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # print(f"🔥 학습 장치: {device}")

# # # --- 하이퍼파라미터 설정 ---
# # def get_hyperparameters(mode):
# #     common_params = {
# #         'GAMMA': 0.995,             # [수정] 0.99 -> 0.995 (멀리 있는 보상을 위해 미래 가치 중요도 상향)
# #         'BUFFER_LIMIT': 100000,     
# #         'LEARNING_STARTS': 5000,    # [수정] CNN은 초반 데이터가 더 많이 필요함
# #         'TRAIN_FREQUENCY': 4,       
# #         'TARGET_UPDATE_FREQ': 1000, 
# #         'TOTAL_TIMESTEPS': 1000000, # [수정] 50만 -> 100만 (CNN + FrameSkip은 학습량이 더 필요)
# #         'PRINT_INTERVAL': 20,
# #         'FRAME_SKIP': 4,            # [추가] 액션 반복 횟수 (이동 거리 확보의 핵심)
# #     }
    
# #     if mode == 'mlp':
# #         specific_params = {
# #             'BATCH_SIZE': 128,
# #             'LR': 0.0005,
# #             'START_EPS': 1.0,
# #             'END_EPS': 0.05,
# #             'EPS_FRACTION': 0.5, 
# #         }
# #     else: # cnn
# #         specific_params = {
# #             'BATCH_SIZE': 32,    
# #             'LR': 0.0001,        
# #             'START_EPS': 1.0,
# #             'END_EPS': 0.01,
# #             'EPS_FRACTION': 0.2, # [수정] 탐험 기간 비율 조정
# #         }
    
# #     return {**common_params, **specific_params}

# # # --- 선형 Epsilon 감소 함수 ---
# # def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
# #     slope = (end_e - start_e) / duration
# #     return max(slope * t + start_e, end_e)

# # # --- Replay Buffer ---
# # class ReplayBuffer:
# #     def __init__(self, buffer_limit):
# #         self.buffer = collections.deque(maxlen=buffer_limit)
    
# #     def put(self, transition):
# #         self.buffer.append(transition)
    
# #     def sample(self, n):
# #         mini_batch = random.sample(self.buffer, n)
        
# #         s_lst = np.array([x[0] for x in mini_batch])
# #         a_lst = np.array([x[1] for x in mini_batch])
# #         r_lst = np.array([x[2] for x in mini_batch])
# #         ns_lst = np.array([x[3] for x in mini_batch])
# #         d_lst = np.array([x[4] for x in mini_batch])
        
# #         return (torch.tensor(s_lst, dtype=torch.float).to(device),
# #                 torch.tensor(a_lst, dtype=torch.int64).unsqueeze(1).to(device),
# #                 torch.tensor(r_lst, dtype=torch.float).unsqueeze(1).to(device),
# #                 torch.tensor(ns_lst, dtype=torch.float).to(device),
# #                 torch.tensor(d_lst, dtype=torch.float).unsqueeze(1).to(device))
    
# #     def size(self):
# #         return len(self.buffer)

# # # --- 학습 함수 ---
# # def train_step(q_net, target_net, optimizer, memory, hp):
# #     gamma = hp['GAMMA']
# #     batch_size = hp['BATCH_SIZE']
    
# #     s, a, r, ns, d = memory.sample(batch_size)
# #     q_out = q_net(s)
# #     q_val = q_out.gather(1, a)
    
# #     with torch.no_grad():
# #         max_next_q = target_net(ns).max(1)[0].unsqueeze(1)
# #         target = r + (gamma * max_next_q * (1 - d))
    
# #     loss = nn.functional.smooth_l1_loss(q_val, target)
    
# #     optimizer.zero_grad()
# #     loss.backward()
# #     torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
# #     optimizer.step()
    
# #     return loss.item()

# # # --- 메인 실행 로직 ---
# # def main(args):
# #     mode = args.mode
# #     hp = get_hyperparameters(mode)
# #     model_name = f"dqn_player_{mode}"
    
# #     # 경로 설정
# #     current_file_dir = os.path.dirname(os.path.abspath(__file__))
# #     base_dir = os.path.join(current_file_dir, f"logs_{mode}")
# #     if not os.path.exists(base_dir): os.makedirs(base_dir)
    
# #     run_id = 0
# #     while os.path.exists(os.path.join(base_dir, f"{model_name}_{run_id}")):
# #         run_id += 1
    
# #     log_dir = os.path.join(base_dir, f"{model_name}_{run_id}")
# #     os.makedirs(log_dir)
    
# #     # CSV 설정
# #     csv_path = os.path.join(log_dir, "training_log.csv")
# #     csv_file = open(csv_path, 'w', newline='', encoding='utf-8')
# #     csv_writer = csv.writer(csv_file)
# #     csv_writer.writerow(['Step', 'Episode', 'Score', 'Avg_Loss', 'Epsilon', 'Time_Elapsed'])
# #     print(f"📝 CSV 로그 저장 경로: {csv_path}")

# #     writer = SummaryWriter(log_dir=log_dir)
# #     print(f"🚀 [{mode.upper()}] 모드로 학습을 시작합니다. (Total Steps: {hp['TOTAL_TIMESTEPS']})")
    
# #     # 환경 및 모델 초기화
# #     if mode == 'mlp':
# #         env = CoinGameEnv(use_image=False, headless=True) 
# #         q_net = PlayerQNet(device)
# #         target_net = PlayerQNet(device)
# #     elif mode == 'cnn':
# #         env = CoinGameEnv(use_image=True, headless=True) 
# #         q_net = PlayerCnnNet(device)
# #         target_net = PlayerCnnNet(device)
        
# #     env.set_difficulty(0.05) 
    
# #     target_net.load_state_dict(q_net.state_dict())
# #     optimizer = optim.Adam(q_net.parameters(), lr=hp['LR'])
# #     memory = ReplayBuffer(hp['BUFFER_LIMIT'])
    
# #     # 기록용 변수
# #     start_time = time.time()
# #     state = env.reset()
    
# #     episode_num = 0
# #     episode_reward = 0
# #     loss_list = []
    
# #     # --- Step 기반 학습 루프 ---
# #     for global_step in range(hp['TOTAL_TIMESTEPS']):
        
# #         # 1. Epsilon 계산
# #         epsilon = linear_schedule(hp['START_EPS'], hp['END_EPS'], 
# #                                   hp['EPS_FRACTION'] * hp['TOTAL_TIMESTEPS'], global_step)
        
# #         # 2. 행동 결정
# #         if random.random() < epsilon:
# #             action = random.randint(0, 2)
# #         else:
# #             action = q_net.get_action(state)
            
# #         # 3. 환경 진행 [핵심 변경: Frame Skip 적용]
# #         # 한 번 선택한 행동을 FRAME_SKIP 횟수만큼 반복합니다.
# #         # 이를 통해 한 번의 결정으로 더 멀리 이동하게 하여, 멀리 있는 코인을 먹을 확률을 높입니다.
# #         total_step_reward = 0.0
        
# #         for _ in range(hp['FRAME_SKIP']):
# #             next_state, r, done, info = env.step(action)
# #             total_step_reward += r
# #             if done: # 중간에 죽거나 끝나면 반복 중단
# #                 break
        
# #         episode_reward += total_step_reward
        
# #         # 4. 버퍼 저장 (State와 Next_State는 4프레임 건너뛴 차이가 남)
# #         memory.put((state, action, total_step_reward, next_state, done))
# #         state = next_state
        
# #         # 5. 학습
# #         if global_step > hp['LEARNING_STARTS']:
# #             if global_step % hp['TRAIN_FREQUENCY'] == 0:
# #                 loss = train_step(q_net, target_net, optimizer, memory, hp)
# #                 loss_list.append(loss)
                
# #             if global_step % hp['TARGET_UPDATE_FREQ'] == 0:
# #                 target_net.load_state_dict(q_net.state_dict())
        
# #         # 6. 에피소드 종료 처리
# #         if done:
# #             episode_num += 1
# #             avg_loss = np.mean(loss_list) if loss_list else 0
# #             elapsed = time.time() - start_time
            
# #             # 로그 출력
# #             if episode_num % hp['PRINT_INTERVAL'] == 0:
# #                 print(f"Step: {global_step}, Epi: {episode_num}, Score: {episode_reward:.1f}, Loss: {avg_loss:.4f}, Eps: {epsilon:.2f}, Time: {elapsed:.0f}s")
# #                 writer.add_scalar("Train/Score", episode_reward, global_step)
# #                 writer.add_scalar("Train/Loss", avg_loss, global_step)
# #                 writer.add_scalar("Train/Epsilon", epsilon, global_step)
            
# #             # CSV 저장
# #             csv_writer.writerow([global_step, episode_num, episode_reward, avg_loss, epsilon, elapsed])
# #             if episode_num % 10 == 0: csv_file.flush()
            
# #             # --- [고정] 모델 저장 (사용자 요청: 이전 방식 엄수) ---
# #             if episode_num % 500 == 0:
# #                 save_path = os.path.join(log_dir, f"{model_name}_ep{episode_num}.pth")
# #                 torch.save(q_net.state_dict(), save_path)
# #                 print(f"💾 체크포인트 저장: {save_path}")

# #             # 변수 초기화
# #             state = env.reset()
# #             episode_reward = 0
# #             loss_list = []

# #     # 학습 종료
# #     csv_file.close()
# #     final_path = os.path.join(log_dir, f"{model_name}_final.pth")
# #     torch.save(q_net.state_dict(), final_path)
# #     print(f"✅ 학습 완료! 최종 모델 저장: {final_path}")
# #     writer.close()

# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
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
# import csv
# import matplotlib.pyplot as plt
# from torch.utils.tensorboard import SummaryWriter

# # --- 커스텀 모듈 임포트 ---
# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet

# # --- 기본 설정 ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"🔥 학습 장치: {device}")

# # --- 하이퍼파라미터 설정 ---
# def get_hyperparameters(mode):
#     common_params = {
#         'GAMMA': 0.995,             
#         'BUFFER_LIMIT': 100000,     
#         'LEARNING_STARTS': 5000,    
#         'TRAIN_FREQUENCY': 4,       
#         'TARGET_UPDATE_FREQ': 1000, 
#         'TOTAL_TIMESTEPS': 1000000, 
#         'PRINT_INTERVAL': 20,
#         'FRAME_SKIP': 4,            
#     }
    
#     if mode == 'mlp':
#         specific_params = {
#             'BATCH_SIZE': 128,
#             'LR': 0.0005,
#             'START_EPS': 1.0,
#             'END_EPS': 0.05,
#             'EPS_FRACTION': 0.5, 
#         }
#     else: # cnn
#         specific_params = {
#             'BATCH_SIZE': 32,    
#             'LR': 0.0001,        
#             'START_EPS': 1.0,
#             'END_EPS': 0.01,
#             'EPS_FRACTION': 0.2, 
#         }
    
#     return {**common_params, **specific_params}

# # --- 선형 Epsilon 감소 함수 ---
# def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
#     slope = (end_e - start_e) / duration
#     return max(slope * t + start_e, end_e)

# # --- Replay Buffer ---
# class ReplayBuffer:
#     def __init__(self, buffer_limit):
#         self.buffer = collections.deque(maxlen=buffer_limit)
    
#     def put(self, transition):
#         self.buffer.append(transition)
    
#     def sample(self, n):
#         mini_batch = random.sample(self.buffer, n)
        
#         s_lst = np.array([x[0] for x in mini_batch])
#         a_lst = np.array([x[1] for x in mini_batch])
#         r_lst = np.array([x[2] for x in mini_batch])
#         ns_lst = np.array([x[3] for x in mini_batch])
#         d_lst = np.array([x[4] for x in mini_batch])
        
#         return (torch.tensor(s_lst, dtype=torch.float).to(device),
#                 torch.tensor(a_lst, dtype=torch.int64).unsqueeze(1).to(device),
#                 torch.tensor(r_lst, dtype=torch.float).unsqueeze(1).to(device),
#                 torch.tensor(ns_lst, dtype=torch.float).to(device),
#                 torch.tensor(d_lst, dtype=torch.float).unsqueeze(1).to(device))
    
#     def size(self):
#         return len(self.buffer)

# # --- 학습 함수 ---
# def train_step(q_net, target_net, optimizer, memory, hp):
#     gamma = hp['GAMMA']
#     batch_size = hp['BATCH_SIZE']
    
#     s, a, r, ns, d = memory.sample(batch_size)
#     q_out = q_net(s)
#     q_val = q_out.gather(1, a)
    
#     with torch.no_grad():
#         max_next_q = target_net(ns).max(1)[0].unsqueeze(1)
#         target = r + (gamma * max_next_q * (1 - d))
    
#     loss = nn.functional.smooth_l1_loss(q_val, target)
    
#     optimizer.zero_grad()
#     loss.backward()
#     torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
#     optimizer.step()
    
#     return loss.item()

# # --- 메인 실행 로직 ---
# def main(args):
#     mode = args.mode
#     hp = get_hyperparameters(mode)
#     model_name = f"dqn_player_{mode}"
    
#     # 경로 설정
#     current_file_dir = os.path.dirname(os.path.abspath(__file__))
#     base_dir = os.path.join(current_file_dir, f"logs_{mode}")
#     if not os.path.exists(base_dir): os.makedirs(base_dir)
    
#     run_id = 0
#     while os.path.exists(os.path.join(base_dir, f"{model_name}_{run_id}")):
#         run_id += 1
    
#     log_dir = os.path.join(base_dir, f"{model_name}_{run_id}")
#     os.makedirs(log_dir)
    
#     # CSV 설정
#     csv_path = os.path.join(log_dir, "training_log.csv")
#     csv_file = open(csv_path, 'w', newline='', encoding='utf-8')
#     csv_writer = csv.writer(csv_file)
#     csv_writer.writerow(['Step', 'Episode', 'Score', 'Avg_Loss', 'Epsilon', 'Time_Elapsed'])
#     print(f"📝 CSV 로그 저장 경로: {csv_path}")

#     writer = SummaryWriter(log_dir=log_dir)
#     print(f"🚀 [{mode.upper()}] 모드로 학습을 시작합니다. (Total Steps: {hp['TOTAL_TIMESTEPS']})")
    
#     # 환경 및 모델 초기화
#     if mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True) 
#         q_net = PlayerQNet(device)
#         target_net = PlayerQNet(device)
#     elif mode == 'cnn':
#         env = CoinGameEnv(use_image=True, headless=True) 
#         q_net = PlayerCnnNet(device)
#         target_net = PlayerCnnNet(device)
        
#     env.set_difficulty(0.05) 
    
#     target_net.load_state_dict(q_net.state_dict())
#     optimizer = optim.Adam(q_net.parameters(), lr=hp['LR'])
#     memory = ReplayBuffer(hp['BUFFER_LIMIT'])
    
#     # 기록용 변수
#     start_time = time.time()
#     state = env.reset()
    
#     episode_num = 0
#     episode_reward = 0
#     loss_list = []
    
#     # --- Step 기반 학습 루프 ---
#     for global_step in range(hp['TOTAL_TIMESTEPS']):
        
#         # 1. Epsilon 계산
#         epsilon = linear_schedule(hp['START_EPS'], hp['END_EPS'], 
#                                   hp['EPS_FRACTION'] * hp['TOTAL_TIMESTEPS'], global_step)
        
#         # 2. 행동 결정
#         if random.random() < epsilon:
#             action = random.randint(0, 2)
#         else:
#             action = q_net.get_action(state)
            
#         # 3. 환경 진행 [Frame Skip 적용]
#         total_step_reward = 0.0
        
#         for _ in range(hp['FRAME_SKIP']):
#             next_state, r, done, info = env.step(action)
            
#             # [핵심 수정] Living Penalty (시간 벌점) 추가
#             # 매 프레임마다 아주 작은 벌점을 주어, 머뭇거리지 않고 빨리 움직이도록 유도
#             r -= 0.005 
            
#             total_step_reward += r
#             if done: 
#                 break
        
#         episode_reward += total_step_reward
        
#         # 4. 버퍼 저장
#         memory.put((state, action, total_step_reward, next_state, done))
#         state = next_state
        
#         # 5. 학습
#         if global_step > hp['LEARNING_STARTS']:
#             if global_step % hp['TRAIN_FREQUENCY'] == 0:
#                 loss = train_step(q_net, target_net, optimizer, memory, hp)
#                 loss_list.append(loss)
                
#             if global_step % hp['TARGET_UPDATE_FREQ'] == 0:
#                 target_net.load_state_dict(q_net.state_dict())
        
#         # 6. 에피소드 종료 처리
#         if done:
#             episode_num += 1
#             avg_loss = np.mean(loss_list) if loss_list else 0
#             elapsed = time.time() - start_time
            
#             # 로그 출력
#             if episode_num % hp['PRINT_INTERVAL'] == 0:
#                 print(f"Step: {global_step}, Epi: {episode_num}, Score: {episode_reward:.1f}, Loss: {avg_loss:.4f}, Eps: {epsilon:.2f}, Time: {elapsed:.0f}s")
#                 writer.add_scalar("Train/Score", episode_reward, global_step)
#                 writer.add_scalar("Train/Loss", avg_loss, global_step)
#                 writer.add_scalar("Train/Epsilon", epsilon, global_step)
            
#             # CSV 저장
#             csv_writer.writerow([global_step, episode_num, episode_reward, avg_loss, epsilon, elapsed])
#             if episode_num % 10 == 0: csv_file.flush()
            
#             # --- [고정] 모델 저장 (절대 변경 없음) ---
#             if episode_num % 500 == 0:
#                 save_path = os.path.join(log_dir, f"{model_name}_ep{episode_num}.pth")
#                 torch.save(q_net.state_dict(), save_path)
#                 print(f"💾 체크포인트 저장: {save_path}")

#             # 변수 초기화
#             state = env.reset()
#             episode_reward = 0
#             loss_list = []

#     # 학습 종료
#     csv_file.close()
#     final_path = os.path.join(log_dir, f"{model_name}_final.pth")
#     torch.save(q_net.state_dict(), final_path)
#     print(f"✅ 학습 완료! 최종 모델 저장: {final_path}")
#     writer.close()

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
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
import csv
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

# --- 커스텀 모듈 임포트 ---
from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGamePlayerCNN import PlayerCnnNet

# --- 기본 설정 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 학습 장치: {device}")

# 난이도 설정 (0.15는 적당하지만, Frame Skip을 쓰면 체감 속도가 빨라지므로 AI가 더 잘 잡습니다)
difficulty = 0.15

# --- 하이퍼파라미터 설정 ---
def get_hyperparameters(mode):
    common_params = {
        'GAMMA': 0.99,
        'MAX_EPISODES': 20000,
        'PRINT_INTERVAL': 20,
        'BUFFER_LIMIT': 50000,
        'FRAME_SKIP': 4,  # [핵심 추가] 액션 반복 횟수 (이동 거리 확보)
    }
    
    if mode == 'mlp':
        specific_params = {
            'BATCH_SIZE': 128,
            'LR': 0.0005,
            'TARGET_UPDATE': 20,
            'EPS_DECAY': 0.995,
        }
    else: # cnn
        specific_params = {
            'BATCH_SIZE': 64,
            'LR': 0.000025,
            'TARGET_UPDATE': 500,
            'EPS_DECAY': 0.9995,
        }
    
    return {**common_params, **specific_params}

# --- Replay Buffer ---
class ReplayBuffer:
    def __init__(self, buffer_limit):
        self.buffer = collections.deque(maxlen=buffer_limit)
    
    def put(self, transition):
        self.buffer.append(transition)
    
    def sample(self, n):
        mini_batch = random.sample(self.buffer, n)
        
        s_lst = np.array([x[0] for x in mini_batch])
        a_lst = np.array([x[1] for x in mini_batch])
        r_lst = np.array([x[2] for x in mini_batch])
        ns_lst = np.array([x[3] for x in mini_batch])
        d_lst = np.array([x[4] for x in mini_batch])
        
        return (torch.tensor(s_lst, dtype=torch.float).to(device),
                torch.tensor(a_lst, dtype=torch.int64).unsqueeze(1).to(device),
                torch.tensor(r_lst, dtype=torch.float).unsqueeze(1).to(device),
                torch.tensor(ns_lst, dtype=torch.float).to(device),
                torch.tensor(d_lst, dtype=torch.float).unsqueeze(1).to(device))
    
    def size(self):
        return len(self.buffer)

# --- 학습 함수 ---
def train_step(q_net, target_net, optimizer, memory, hp):
    if memory.size() < 2000: return 0.0
    
    gamma = hp['GAMMA']
    batch_size = hp['BATCH_SIZE']
    
    s, a, r, ns, d = memory.sample(batch_size)
    q_out = q_net(s)
    q_val = q_out.gather(1, a)
    
    with torch.no_grad():
        max_next_q = target_net(ns).max(1)[0].unsqueeze(1)
        target = r + (gamma * max_next_q * (1 - d))
    
    loss = nn.functional.smooth_l1_loss(q_val, target)
    
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
    optimizer.step()
    
    return loss.item()

# --- 메인 실행 로직 ---
def main(args):
    mode = args.mode
    hp = get_hyperparameters(mode)
    model_name = f"dqn_player_{mode}"
    
    # 경로 설정
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.join(current_file_dir, f"logs_{mode}")
    if not os.path.exists(base_dir): os.makedirs(base_dir)
    
    run_id = 0
    while os.path.exists(os.path.join(base_dir, f"{model_name}_{run_id}")):
        run_id += 1
    
    log_dir = os.path.join(base_dir, f"{model_name}_{run_id}")
    os.makedirs(log_dir)
    
    # CSV 설정
    csv_path = os.path.join(log_dir, "training_log.csv")
    csv_file = open(csv_path, 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['Episode', 'Score', 'Avg_Loss', 'Epsilon', 'Time_Elapsed']) # 헤더
    print(f"📝 CSV 로그 저장 경로: {csv_path}")

    writer = SummaryWriter(log_dir=log_dir)
    print(f"🚀 [{mode.upper()}] 모드로 학습을 시작합니다.")
    print(f"⚙️ 적용된 하이퍼파라미터: {hp}")
    
    # 환경 및 모델 초기화
    if mode == 'mlp':
        env = CoinGameEnv(use_image=False, headless=True) 
        q_net = PlayerQNet(device)
        target_net = PlayerQNet(device)
    elif mode == 'cnn':
        env = CoinGameEnv(use_image=True, headless=False) # 필요 시 headless=True로 변경
        q_net = PlayerCnnNet(device)
        target_net = PlayerCnnNet(device)
        
    env.set_difficulty(difficulty)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = optim.Adam(q_net.parameters(), lr=hp['LR'])
    memory = ReplayBuffer(hp['BUFFER_LIMIT'])
    
    # 데이터 기록용
    history_epi = []
    history_score = []
    history_loss = []
    history_eps = []
    
    epsilon = 1.0
    score_sum = 0.0     # PRINT_INTERVAL 동안의 점수 합계
    loss_sum = 0.0      # PRINT_INTERVAL 동안의 손실 합계
    start_time = time.time()
    
    for n_epi in range(hp['MAX_EPISODES']):
        state = env.reset()

        done = False
        step_count = 0
        episode_score = 0.0 
        episode_loss = 0.0  
        train_count = 0     
        
        while not done:
            step_count += 1

            action = q_net.sample_action(state, epsilon)
            
            # --- [핵심 수정] Frame Skip 적용 ---
            # 한 번 선택한 행동을 FRAME_SKIP 횟수만큼 반복 실행하여 이동 거리 확보
            total_step_reward = 0.0
            for _ in range(hp['FRAME_SKIP']):
                next_state, r, done, info = env.step(action)
                total_step_reward += r
                if done: # 중간에 죽거나 끝나면 반복 중단
                    break
            
            # 버퍼에는 "4프레임 동안의 총 보상"과 "4프레임 뒤의 상태"를 저장
            memory.put((state, action, total_step_reward, next_state, done))
            state = next_state
            
            score_sum += total_step_reward
            episode_score += total_step_reward 
            
            if len(memory.buffer) > hp["BATCH_SIZE"] and step_count % 4 == 0:
                loss = train_step(q_net, target_net, optimizer, memory, hp)
                loss_sum += loss
                episode_loss += loss
                train_count += 1

        # 설정된 EPS_DECAY 적용
        epsilon = max(0.01, epsilon * hp['EPS_DECAY'])
        
        # 타겟 네트워크 업데이트
        if n_epi % hp['TARGET_UPDATE'] == 0:
            target_net.load_state_dict(q_net.state_dict())

        # CSV 로그 저장 (매 에피소드 마다 저장)
        avg_ep_loss = episode_loss / train_count if train_count > 0 else 0.0
        elapsed_now = time.time() - start_time
        csv_writer.writerow([n_epi, episode_score, avg_ep_loss, epsilon, elapsed_now])
        
        if n_epi % 10 == 0: 
            csv_file.flush()
            
        # 콘솔 출력 및 텐서보드 기록 (PRINT_INTERVAL 주기)
        if n_epi % hp['PRINT_INTERVAL'] == 0 and n_epi != 0:
            avg_score = score_sum / hp['PRINT_INTERVAL']
            avg_loss = loss_sum / hp['PRINT_INTERVAL'] 
            
            print(f"Epi: {n_epi}, Score: {avg_score:.1f}, Loss: {avg_loss:.4f}, Eps: {epsilon:.2f}, Time: {elapsed_now:.1f}s")
            
            writer.add_scalar("Train/Score", avg_score, n_epi)
            writer.add_scalar("Train/Loss", avg_loss, n_epi)
            writer.add_scalar("Train/Epsilon", epsilon, n_epi)
            
            history_epi.append(n_epi)
            history_score.append(avg_score)
            history_loss.append(avg_loss)
            history_eps.append(epsilon)
            
            score_sum = 0.0
            loss_sum = 0.0
            
        # 모델 저장 (500 에피소드마다, 기존 방식 유지)
        if n_epi % 500 == 0:
            save_path = os.path.join(log_dir, f"{model_name}_ep{n_epi}.pth")
            torch.save(q_net.state_dict(), save_path)
            print(f"💾 체크포인트 저장: {save_path}")

    # CSV 파일 닫기
    csv_file.close()

    final_path = os.path.join(log_dir, f"{model_name}_final.pth")
    torch.save(q_net.state_dict(), final_path)
    print(f"✅ 모델 저장 완료: {final_path}")
    writer.close()
    
    # --- [필수] 결과 그래프 생성 및 저장 ---
    print("📊 결과 그래프 생성 중...")
    plt.figure(figsize=(10, 12))
    
    plt.subplot(3, 1, 1)
    plt.plot(history_epi, history_score, label='Average Reward', color='blue')
    plt.xlabel('Episodes')
    plt.ylabel('Average Reward')
    plt.title('Training Reward Trend')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(3, 1, 2)
    plt.plot(history_epi, history_loss, label='Average Loss', color='red')
    plt.xlabel('Episodes')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(3, 1, 3)
    plt.plot(history_epi, history_eps, label='Epsilon', color='green')
    plt.xlabel('Episodes')
    plt.ylabel('Epsilon')
    plt.title('Exploration Rate')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    graph_path = os.path.join(log_dir, "training_result.png")
    plt.tight_layout()
    plt.savefig(graph_path)
    print(f"📈 그래프 저장 완료: {graph_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
    args = parser.parse_args()
    main(args)