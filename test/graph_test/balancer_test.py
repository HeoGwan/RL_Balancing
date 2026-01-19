import torch
import numpy as np
import argparse
import os
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가하여 모듈 임포트 가능하게 설정
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGamePlayerCNN import PlayerCnnNet
from CoinGameBalancer import BalancerQNet, BalancerPPO

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_log_dir_and_id(algorithm):
    """
    저장 경로와 현재 실행 ID를 생성하는 함수
    경로 예시: .../COINGAME/test/result_logs/{algorithm}_test_{id}
    """
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.join(current_file_dir, "result_logs")
    
    if not os.path.exists(base_dir): os.makedirs(base_dir)
    
    run_id = 0
    # 폴더명이 {알고리즘}_test_{숫자} 인지 체크
    while os.path.exists(os.path.join(base_dir, f"{algorithm}_test_{run_id}")):
        run_id += 1
    
    log_dir = os.path.join(base_dir, f"{algorithm}_test_{run_id}")
    os.makedirs(log_dir)
    return log_dir, run_id

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
    parser.add_argument('--player_path', type=str, required=True)
    parser.add_argument('--balancer_path', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=100, help="테스트할 스테이지 수")
    args = parser.parse_args()

    # 1. 저장 경로 생성
    log_dir, run_id = get_log_dir_and_id(args.algorithm)
    print(f"📂 결과 저장 경로: {log_dir}")

    # 2. 모델 로드
    if args.mode == 'mlp':
        env = CoinGameEnv(use_image=False, headless=True)
        player = PlayerQNet(device)
    else:
        env = CoinGameEnv(use_image=True, headless=True)
        player = PlayerCnnNet(device)
    
    env.set_difficulty(0.27)
    if os.path.exists(args.player_path):
        player.load_state_dict(torch.load(args.player_path, map_location=device))
        player.eval()
    else:
        print(f"❌ 플레이어 모델 없음: {args.player_path}")
        return

    if args.algorithm in ['dqn', 'oarl']:
        balancer = BalancerQNet(device)
    else:
        balancer = BalancerPPO(device)
        
    if os.path.exists(args.balancer_path):
        balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
        balancer.eval()
    else:
        print(f"❌ 밸런서 모델 없음: {args.balancer_path}")
        return

    # 3. 고속 시뮬레이션
    print(f"🚀 고속 테스트 시작 ({args.episodes} Stages)...")
    
    GRAVITY_MIN = 0.05
    GRAVITY_MAX = 5.0
    
    # Step Size 설정 (학습 코드와 동일하게)
    if args.algorithm == 'ppo':
        MAX_GRAVITY_CHANGE = 0.2
    else:
        MAX_GRAVITY_CHANGE = 0.01 
    
    current_gravity = 0.5 
    recent_win_rate = 0.5 
    
    hist_win_rate = []
    hist_gravity = []
    hist_delta = [] # [추가] 변화량 기록용 리스트
    
    for stage in range(args.episodes):
        # 밸런서 관측값 생성
        norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
        delta_gravity = 0.0 # 이번 턴의 변화량 초기화

        # 밸런서 행동 결정
        if args.algorithm in ['dqn', 'oarl']:
            action_idx = balancer.get_action(bal_obs)
            if action_idx == 0: 
                delta_gravity = -MAX_GRAVITY_CHANGE # 감소
            elif action_idx == 2: 
                delta_gravity = MAX_GRAVITY_CHANGE  # 증가
            # action_idx == 1 (유지)일 때는 delta_gravity = 0.0
            
        else: # PPO
            action_val = balancer.get_action_deterministic(bal_obs)
            action_val = np.clip(action_val, -1.0, 1.0)
            delta_gravity = action_val * MAX_GRAVITY_CHANGE

        # 중력 적용
        current_gravity += delta_gravity
        current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        env.set_difficulty(current_gravity)
        
        # 플레이어 테스트
        coins_tested = 0
        coins_caught = 0
        
        obs = env.reset()
        while coins_tested < 100:
            p_action = player.get_action(obs)
            next_obs, _, _, info = env.step(p_action)
            obs = next_obs
            
            if info['caught']:
                coins_caught += 1
                coins_tested += 1
            elif info['missed']:
                coins_tested += 1
        
        recent_win_rate = coins_caught / 100
        
        # 기록 저장
        hist_win_rate.append(recent_win_rate)
        hist_gravity.append(current_gravity)
        hist_delta.append(delta_gravity) # 변화량 저장
        
        if (stage+1) % 10 == 0:
            print(f"Stage {stage+1}/{args.episodes} | Gravity: {current_gravity:.2f} | Delta: {delta_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

    # 4. 그래프 저장 (3단 구성으로 변경)
    print("📊 그래프 생성 중...")
    sns.set_theme(style="whitegrid")
    
    # 세로 길이 늘림 (8 -> 12)
    plt.figure(figsize=(10, 12)) 
    
    # 1. 승률 그래프
    plt.subplot(3, 1, 1)
    plt.plot(hist_win_rate, color='red', marker='o', markersize=3, label='Win Rate')
    plt.axhline(0.5, color='green', linestyle='--', label='Target (0.5)')
    plt.ylabel('Win Rate')
    plt.legend()
    plt.title(f'Balancer Performance ({args.algorithm.upper()})')
    
    # 2. 중력 그래프 (절대값)
    plt.subplot(3, 1, 2)
    plt.plot(hist_gravity, color='blue', label='Gravity (Absolute)')
    plt.ylabel('Gravity')
    plt.legend()

    # 3. [추가] 중력 변화량 그래프 (Delta)
    plt.subplot(3, 1, 3)
    plt.plot(hist_delta, color='purple', marker='.', linestyle='-', label='Gravity Change (Delta)')
    plt.axhline(0, color='gray', linestyle='--', linewidth=1) # 0 기준선
    plt.ylabel('Delta (Adjustment)')
    plt.xlabel('Stage')
    plt.legend()
    
    plt.tight_layout()
    filename = f"test_result_{args.algorithm}_{run_id}.png"
    save_path = os.path.join(log_dir, filename)
    plt.savefig(save_path)
    print(f"✅ 테스트 완료! 그래프 저장됨: {save_path}")

if __name__ == "__main__":
    main()