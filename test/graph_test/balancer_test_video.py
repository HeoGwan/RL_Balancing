# # import torch
# # import numpy as np
# # import argparse
# # import os
# # import matplotlib.pyplot as plt
# # import seaborn as sns
# # import sys
# # import cv2  # [추가] 영상 저장을 위한 OpenCV

# # # 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가
# # current_dir = os.path.dirname(os.path.abspath(__file__))
# # parent_dir = os.path.dirname(current_dir)
# # sys.path.append(parent_dir)

# # from CoinGameEnv import CoinGameEnv
# # from CoinGamePlayer import PlayerQNet
# # from CoinGamePlayerCNN import PlayerCnnNet
# # from CoinGameBalancer import BalancerQNet, BalancerPPO

# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # def get_log_dir_and_id(algorithm):
# #     current_file_dir = os.path.dirname(os.path.abspath(__file__))
# #     base_dir = os.path.join(current_file_dir, "result_logs")
    
# #     if not os.path.exists(base_dir): os.makedirs(base_dir)
    
# #     run_id = 0
# #     while os.path.exists(os.path.join(base_dir, f"{algorithm}_test_{run_id}")):
# #         run_id += 1
    
# #     log_dir = os.path.join(base_dir, f"{algorithm}_test_{run_id}")
# #     os.makedirs(log_dir)
# #     return log_dir, run_id

# # # [추가] 관측 데이터(Obs)를 이미지 프레임으로 변환하는 함수
# # def obs_to_frame(obs, upscale_factor=4):
# #     """
# #     obs: (C, H, W) 형태의 Tensor 또는 Numpy Array
# #     반환: (H*scale, W*scale, 3) 형태의 BGR 이미지 (OpenCV용)
# #     """
# #     # 1. Tensor라면 Numpy로 변환
# #     if isinstance(obs, torch.Tensor):
# #         img = obs.cpu().detach().numpy()
# #     else:
# #         img = obs

# #     # 2. 차원 정리 (C, H, W) -> (H, W, C)
# #     # 만약 배치가 포함되어 있다면 (1, C, H, W) -> (C, H, W)
# #     if len(img.shape) == 4: 
# #         img = img[0]
        
# #     # (C, H, W) -> (H, W, C) 로 변경
# #     if img.shape[0] in [1, 3]: 
# #         img = np.transpose(img, (1, 2, 0))

# #     # 3. 정규화 해제 (0~1 -> 0~255)
# #     img = (img * 255).astype(np.uint8)

# #     # 4. 채널 처리 (Grayscale -> RGB -> BGR)
# #     if img.shape[2] == 1:
# #         img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
# #     else:
# #         # RGB라면 BGR로 변환 (OpenCV는 BGR 사용)
# #         img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# #     # 5. 보기 좋게 확대 (Upscale)
# #     h, w, c = img.shape
# #     img = cv2.resize(img, (w * upscale_factor, h * upscale_factor), interpolation=cv2.INTER_NEAREST)
    
# #     return img

# # def main():
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# #     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
# #     parser.add_argument('--player_path', type=str, required=True)
# #     parser.add_argument('--balancer_path', type=str, required=True)
# #     parser.add_argument('--episodes', type=int, default=100, help="테스트할 스테이지 수")
# #     args = parser.parse_args()

# #     # 1. 저장 경로 생성
# #     log_dir, run_id = get_log_dir_and_id(args.algorithm)
# #     print(f"📂 결과 저장 경로: {log_dir}")

# #     # 2. 모델 로드
# #     if args.mode == 'mlp':
# #         env = CoinGameEnv(use_image=False, headless=True)
# #         player = PlayerQNet(device)
# #     else:
# #         env = CoinGameEnv(use_image=True, headless=True)
# #         player = PlayerCnnNet(device)
        
# #     if os.path.exists(args.player_path):
# #         player.load_state_dict(torch.load(args.player_path, map_location=device))
# #         player.eval()
# #     else:
# #         print(f"❌ 플레이어 모델 없음: {args.player_path}")
# #         return

# #     if args.algorithm in ['dqn', 'oarl']:
# #         balancer = BalancerQNet(device)
# #     else:
# #         balancer = BalancerPPO(device)
        
# #     if os.path.exists(args.balancer_path):
# #         balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
# #         balancer.eval()
# #     else:
# #         print(f"❌ 밸런서 모델 없음: {args.balancer_path}")
# #         return

# #     # 3. 고속 시뮬레이션
# #     print(f"🚀 고속 테스트 시작 ({args.episodes} Stages)...")
    
# #     GRAVITY_MIN = 0.05
# #     GRAVITY_MAX = 5.0
    
# #     if args.algorithm == 'ppo':
# #         MAX_GRAVITY_CHANGE = 0.2
# #     else:
# #         MAX_GRAVITY_CHANGE = 0.01 
    
# #     current_gravity = 0.5 
# #     recent_win_rate = 0.5 
    
# #     hist_win_rate = []
# #     hist_gravity = []
# #     hist_delta = []

# #     # [영상 녹화 설정] 마지막 스테이지 번호
# #     record_target_stage = args.episodes - 1
# #     video_writer = None
    
# #     for stage in range(args.episodes):
# #         # --- 밸런서 로직 (생략 없이 유지) ---
# #         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
# #         bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
# #         delta_gravity = 0.0
# #         if args.algorithm in ['dqn', 'oarl']:
# #             action_idx = balancer.get_action(bal_obs)
# #             if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
# #             elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
# #         else: # PPO
# #             action_val = balancer.get_action_deterministic(bal_obs)
# #             action_val = np.clip(action_val, -1.0, 1.0)
# #             delta_gravity = action_val * MAX_GRAVITY_CHANGE

# #         current_gravity += delta_gravity
# #         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
# #         env.set_difficulty(current_gravity)
# #         # -------------------------------
        
# #         # 플레이어 테스트
# #         coins_tested = 0
# #         coins_caught = 0
        
# #         obs = env.reset()
        
# #         # [영상 녹화] 마지막 스테이지라면 VideoWriter 초기화
# #         is_recording = (stage == record_target_stage) and (args.mode == 'cnn')
# #         if is_recording:
# #             print("🎥 마지막 스테이지 녹화를 시작합니다...")
# #             video_path = os.path.join(log_dir, f"replay_stage_{stage}.mp4")
# #             # 프레임 크기 확인을 위해 일단 변환 한번 수행
# #             dummy_frame = obs_to_frame(obs)
# #             h, w, c = dummy_frame.shape
# #             fourcc = cv2.VideoWriter_fourcc(*'mp4v')
# #             video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (w, h))

# #         while coins_tested < 100:
# #             p_action = player.get_action(obs)
# #             next_obs, _, _, info = env.step(p_action)
            
# #             # [영상 녹화] 프레임 저장
# #             if is_recording and video_writer is not None:
# #                 frame = obs_to_frame(obs)
# #                 video_writer.write(frame)

# #             obs = next_obs
            
# #             if info['caught']:
# #                 coins_caught += 1
# #                 coins_tested += 1
# #             elif info['missed']:
# #                 coins_tested += 1
        
# #         # [영상 녹화] 종료
# #         if is_recording and video_writer is not None:
# #             video_writer.release()
# #             print(f"💾 플레이 영상 저장 완료: {video_path}")
        
# #         recent_win_rate = coins_caught / 100
        
# #         hist_win_rate.append(recent_win_rate)
# #         hist_gravity.append(current_gravity)
# #         hist_delta.append(delta_gravity)
        
# #         if (stage+1) % 10 == 0:
# #             print(f"Stage {stage+1}/{args.episodes} | Gravity: {current_gravity:.2f} | Delta: {delta_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

# #     # 4. 그래프 저장 (기존 코드 유지)
# #     print("📊 그래프 생성 중...")
# #     sns.set_theme(style="whitegrid")
# #     plt.figure(figsize=(10, 12)) 
    
# #     plt.subplot(3, 1, 1)
# #     plt.plot(hist_win_rate, color='red', marker='o', markersize=3, label='Win Rate')
# #     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
# #     plt.ylabel('Win Rate')
# #     plt.legend()
# #     plt.title(f'Balancer Performance ({args.algorithm.upper()})')
    
# #     plt.subplot(3, 1, 2)
# #     plt.plot(hist_gravity, color='blue', label='Gravity (Absolute)')
# #     plt.ylabel('Gravity')
# #     plt.legend()

# #     plt.subplot(3, 1, 3)
# #     plt.plot(hist_delta, color='purple', marker='.', linestyle='-', label='Gravity Change (Delta)')
# #     plt.axhline(0, color='gray', linestyle='--', linewidth=1)
# #     plt.ylabel('Delta (Adjustment)')
# #     plt.xlabel('Stage')
# #     plt.legend()
    
# #     plt.tight_layout()
# #     filename = f"test_result_{args.algorithm}_{run_id}.png"
# #     save_path = os.path.join(log_dir, filename)
# #     plt.savefig(save_path)
# #     print(f"✅ 테스트 완료! 그래프 저장됨: {save_path}")

# # if __name__ == "__main__":
# #     main()

# import torch
# import numpy as np
# import argparse
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns
# import sys
# import cv2  # OpenCV

# # 경로 설정
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)

# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# def get_log_dir_and_id(algorithm):
#     current_file_dir = os.path.dirname(os.path.abspath(__file__))
#     base_dir = os.path.join(current_file_dir, "result_logs")
#     if not os.path.exists(base_dir): os.makedirs(base_dir)
#     run_id = 0
#     while os.path.exists(os.path.join(base_dir, f"{algorithm}_test_{run_id}")):
#         run_id += 1
#     log_dir = os.path.join(base_dir, f"{algorithm}_test_{run_id}")
#     os.makedirs(log_dir)
#     return log_dir, run_id

# # ------------------------------------------------------------------
# # [핵심] MLP(수치 데이터)를 그림으로 그려주는 함수
# # ------------------------------------------------------------------
# def draw_mlp_frame(obs, width=400, height=400):
#     """
#     obs: MLP 입력 벡터 (예: [플레이어X, 코인X, 코인Y, ...])
#     이 함수는 수치 데이터를 받아 시각적인 게임 화면을 '그려서' 반환합니다.
#     """
#     # 1. 검은색 배경 생성 (0으로 채워진 배열)
#     canvas = np.zeros((height, width, 3), dtype=np.uint8)

#     # 2. 데이터 추출 (※ 중요: 본인의 obs 구조에 맞게 인덱스 수정 필요)
#     # 가정: obs 값은 -1~1 또는 0~1 사이로 정규화되어 있다고 가정
#     # 만약 obs가 [PlayerX, CoinX, CoinY, ...] 순서라면:
    
#     # 텐서라면 numpy로 변환
#     if isinstance(obs, torch.Tensor):
#         data = obs.cpu().detach().numpy()
#     else:
#         data = obs
        
#     if len(data.shape) > 1: data = data[0] # 배차 차원 제거

#     # --- [데이터 매핑 구간] ---
#     # 예시: 0번이 플레이어 X, 2번이 코인 X, 3번이 코인 Y라고 가정해봅니다.
#     # 실제 환경의 get_state() 함수를 보고 이 인덱스를 맞춰야 합니다.
#     # 여기서는 가장 흔한 패턴으로 작성합니다.
    
#     # 값의 범위가 -1~1이라면 0~1로 변환 (필요시)
#     def normalize(val):
#         return (val + 1) / 2 if -1 <= val <= 1 else val

#     try:
#         # 플레이어 (바닥에 있는 바)
#         player_x_ratio = normalize(data[0]) # 0번 인덱스 사용
#         px = int(player_x_ratio * width)
#         py = height - 30 # 바닥에서 약간 위
        
#         # 코인 (떨어지는 점)
#         # obs에 코인 좌표가 있다면 사용, 없으면(Raycast 등) 그리기 어려움
#         # 여기서는 obs[len-2]가 코인X, obs[len-1]가 코인Y라고 가정하거나
#         # 혹은 단순히 플레이어만 그립니다.
        
#         # (간단한 시각화를 위해 플레이어만 그려도 움직임 확인 가능)
#         cv2.rectangle(canvas, (px - 20, py - 10), (px + 20, py + 10), (0, 255, 0), -1) # 초록색 플레이어

#         # 만약 코인 좌표를 안다면 주석 해제:
#         if len(data) >= 3:
#              coin_x_ratio = normalize(data[1]) 
#              coin_y_ratio = normalize(data[2])
#              cx = int(coin_x_ratio * width)
#              cy = int((1-coin_y_ratio) * height) # Y축 뒤집힘 주의
#              cv2.circle(canvas, (cx, cy), 10, (0, 0, 255), -1) # 빨간색 코인

#     except Exception as e:
#         pass # 인덱스 에러 나도 멈추지 않음

#     return canvas

# # CNN용 프레임 변환 (기존 유지)
# def obs_to_frame_cnn(obs, upscale_factor=4):
#     if isinstance(obs, torch.Tensor): img = obs.cpu().detach().numpy()
#     else: img = obs
#     if len(img.shape) == 4: img = img[0]
#     if img.shape[0] in [1, 3]: img = np.transpose(img, (1, 2, 0))
#     img = (img * 255).astype(np.uint8)
#     if img.shape[2] == 1: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#     else: img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
#     h, w, c = img.shape
#     img = cv2.resize(img, (w * upscale_factor, h * upscale_factor), interpolation=cv2.INTER_NEAREST)
#     return img

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     parser.add_argument('--player_path', type=str, required=True)
#     parser.add_argument('--balancer_path', type=str, required=True)
#     parser.add_argument('--episodes', type=int, default=100)
#     args = parser.parse_args()

#     log_dir, run_id = get_log_dir_and_id(args.algorithm)
#     print(f"📂 결과 저장 경로: {log_dir}")

#     # 모델 초기화
#     if args.mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=True)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=True)
#         player = PlayerCnnNet(device)
        
#     if os.path.exists(args.player_path):
#         player.load_state_dict(torch.load(args.player_path, map_location=device))
#         player.eval()
    
#     if args.algorithm in ['dqn', 'oarl']: balancer = BalancerQNet(device)
#     else: balancer = BalancerPPO(device)
        
#     if os.path.exists(args.balancer_path):
#         balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
#         balancer.eval()

#     print(f"🚀 테스트 시작 ({args.episodes} Stages)...")
    
#     GRAVITY_MIN, GRAVITY_MAX = 0.05, 5.0
#     MAX_GRAVITY_CHANGE = 0.2 if args.algorithm == 'ppo' else 0.01
    
#     current_gravity = 0.5 
#     recent_win_rate = 0.5 
    
#     hist_win_rate, hist_gravity, hist_delta = [], [], []

#     # [녹화 설정]
#     record_target_stage = args.episodes - 1
#     video_writer = None
    
#     for stage in range(args.episodes):
#         # --- 밸런서 로직 ---
#         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
#         if args.algorithm in ['dqn', 'oarl']:
#             action_idx = balancer.get_action(bal_obs)
#             if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
#             elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
#             else: delta_gravity = 0.0
#         else: 
#             action_val = balancer.get_action_deterministic(bal_obs)
#             delta_gravity = np.clip(action_val, -1.0, 1.0) * MAX_GRAVITY_CHANGE

#         current_gravity = np.clip(current_gravity + delta_gravity, GRAVITY_MIN, GRAVITY_MAX)
#         env.set_difficulty(current_gravity)
        
#         # --- 플레이어 로직 ---
#         coins_tested, coins_caught = 0, 0
#         obs = env.reset()
        
#         # 녹화 시작 (CNN, MLP 모두 지원)
#         is_recording = (stage == record_target_stage)
#         if is_recording:
#             print("🎥 마지막 스테이지 녹화 중...")
#             video_path = os.path.join(log_dir, f"replay_{args.mode}_stage_{stage}.mp4")
            
#             # 초기 프레임으로 크기 결정
#             if args.mode == 'cnn':
#                 dummy = obs_to_frame_cnn(obs)
#             else:
#                 dummy = draw_mlp_frame(obs) # MLP용 그리기 함수 호출
                
#             h, w, c = dummy.shape
#             fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#             video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (w, h))

#         while coins_tested < 100:
#             p_action = player.get_action(obs)
#             next_obs, _, _, info = env.step(p_action)
            
#             if is_recording and video_writer is not None:
#                 if args.mode == 'cnn':
#                     frame = obs_to_frame_cnn(obs)
#                 else:
#                     frame = draw_mlp_frame(obs) # MLP용 그리기
#                 video_writer.write(frame)

#             obs = next_obs
            
#             if info['caught']:
#                 coins_caught += 1
#                 coins_tested += 1
#             elif info['missed']:
#                 coins_tested += 1
        
#         if is_recording and video_writer is not None:
#             video_writer.release()
#             print(f"💾 영상 저장 완료: {video_path}")
        
#         recent_win_rate = coins_caught / 100
#         hist_win_rate.append(recent_win_rate)
#         hist_gravity.append(current_gravity)
#         hist_delta.append(delta_gravity)
        
#         if (stage+1) % 10 == 0:
#             print(f"Stage {stage+1} | WinRate: {recent_win_rate:.2f}")

#     # 4. 그래프 저장 (기존 코드 유지)
#     print("📊 그래프 생성 중...")
#     sns.set_theme(style="whitegrid")
#     plt.figure(figsize=(10, 12)) 
    
#     plt.subplot(3, 1, 1)
#     plt.plot(hist_win_rate, color='red', marker='o', markersize=3, label='Win Rate')
#     plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
#     plt.ylabel('Win Rate')
#     plt.legend()
#     plt.title(f'Balancer Performance ({args.algorithm.upper()})')
    
#     plt.subplot(3, 1, 2)
#     plt.plot(hist_gravity, color='blue', label='Gravity (Absolute)')
#     plt.ylabel('Gravity')
#     plt.legend()

#     plt.subplot(3, 1, 3)
#     plt.plot(hist_delta, color='purple', marker='.', linestyle='-', label='Gravity Change (Delta)')
#     plt.axhline(0, color='gray', linestyle='--', linewidth=1)
#     plt.ylabel('Delta (Adjustment)')
#     plt.xlabel('Stage')
#     plt.legend()
    
#     plt.tight_layout()
#     filename = f"test_result_{args.algorithm}_{run_id}.png"
#     save_path = os.path.join(log_dir, filename)
#     plt.savefig(save_path)
#     print(f"✅ 테스트 완료! 그래프 저장됨: {save_path}")

# if __name__ == "__main__":
#     main()

import torch
import numpy as np
import argparse
import os
import sys
import cv2
import mss
import pygetwindow as gw  # 윈도우 창 찾기용
import time

# 경로 설정
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGameBalancer import BalancerQNet, BalancerPPO

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    parser = argparse.ArgumentParser()
    # MLP 모드만 사용하므로 기본값 고정
    parser.add_argument('--mode', type=str, default='mlp') 
    parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
    parser.add_argument('--player_path', type=str, required=True)
    parser.add_argument('--balancer_path', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=100)
    args = parser.parse_args()

    # --- 저장 경로 설정 ---
    log_dir = os.path.join(current_dir, "result_logs", f"{args.algorithm}_capture_test")
    if not os.path.exists(log_dir): os.makedirs(log_dir)
    print(f"📂 저장 경로: {log_dir}")

    # --- 모델 로드 ---
    # [핵심] headless=False로 설정하여 창을 띄웁니다.
    env = CoinGameEnv(use_image=False, headless=False) 
    
    player = PlayerQNet(device)
    player.load_state_dict(torch.load(args.player_path, map_location=device))
    player.eval()

    if args.algorithm in ['dqn', 'oarl']: balancer = BalancerQNet(device)
    else: balancer = BalancerPPO(device)
    balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
    balancer.eval()

    # --- 녹화 준비 ---
    print("⏳ 게임 창을 찾는 중...")
    env.reset() # 창을 띄우기 위해 한 번 리셋
    time.sleep(1) # 창이 뜰 때까지 잠시 대기

    # [중요] Unity 게임 창의 제목을 정확히 찾아야 합니다.
    # 보통 "CoinGame" 또는 Unity 프로젝트 이름입니다.
    # 찾지 못하면 전체 화면을 녹화하도록 설정합니다.
    target_window = None
    try:
        # 모든 창 제목 출력 (디버깅용, 만약 창을 못 찾으면 이 목록을 확인하세요)
        # print(gw.getAllTitles()) 
        
        # 'Coin'이나 'Unity'가 들어간 창 찾기
        windows = gw.getWindowsWithTitle('CoinGame') 
        if not windows:
            windows = gw.getWindowsWithTitle('Unity')
        
        if windows:
            target_window = windows[0]
            target_window.activate() # 창을 맨 앞으로 가져옴
            print(f"🎥 찾은 게임 창: {target_window.title}")
        else:
            print("⚠️ 게임 창을 찾지 못했습니다. 전체 화면 좌측 상단을 녹화합니다.")
    except:
        print("⚠️ 윈도우 검색 실패. 기본 영역을 녹화합니다.")

    # 캡처 영역 설정
    if target_window:
        monitor = {"top": target_window.top, "left": target_window.left, "width": target_window.width, "height": target_window.height}
    else:
        monitor = {"top": 100, "left": 100, "width": 800, "height": 600}

    # 녹화 설정
    video_path = os.path.join(log_dir, f"capture_{args.algorithm}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 20.0 # 스크린 캡처는 느릴 수 있어서 FPS를 조금 낮춤
    out = cv2.VideoWriter(video_path, fourcc, fps, (monitor["width"], monitor["height"]))

    # --- 캡처 도구 초기화 ---
    sct = mss.mss()

    print(f"🚀 테스트 및 녹화 시작 ({args.episodes} Stages)...")
    
    # 변수 초기화
    GRAVITY_MIN, GRAVITY_MAX = 0.05, 5.0
    current_gravity = 0.5
    recent_win_rate = 0.5
    
    # 마지막 스테이지인지 확인하기 위한 변수
    record_target_stage = args.episodes - 1

    for stage in range(args.episodes):
        # 밸런서 동작
        norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
        if args.algorithm == 'ppo':
            action = balancer.get_action_deterministic(bal_obs)
            delta = np.clip(action, -1.0, 1.0) * 0.2
        else:
            action = balancer.get_action(bal_obs)
            delta = 0.01 if action == 2 else -0.01 if action == 0 else 0
            
        current_gravity = np.clip(current_gravity + delta, GRAVITY_MIN, GRAVITY_MAX)
        env.set_difficulty(current_gravity)

        # 플레이어 동작
        obs = env.reset()
        done = False
        coins_tested = 0
        coins_caught = 0
        
        # [녹화 조건] 마지막 스테이지일 때만 녹화
        is_recording = (stage == record_target_stage)
        if is_recording:
            print("🎥 화면 녹화 중...")

        while coins_tested < 100:
            p_action = player.get_action(obs)
            obs, _, _, info = env.step(p_action)
            
            # --- [핵심] 화면 캡처 및 저장 ---
            if is_recording:
                # 1. 화면 캡처 (Grab)
                img = np.array(sct.grab(monitor))
                # 2. 색상 변환 (BGRA -> BGR)
                frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                # 3. 비디오 쓰기
                out.write(frame)

            if info['caught']:
                coins_caught += 1
                coins_tested += 1
            elif info['missed']:
                coins_tested += 1

        recent_win_rate = coins_caught / 100
        if (stage+1) % 10 == 0:
            print(f"Stage {stage+1} | WinRate: {recent_win_rate:.2f}")

    out.release()
    print(f"💾 녹화 완료: {video_path}")

if __name__ == "__main__":
    main()