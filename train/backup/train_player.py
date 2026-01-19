import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import collections
import os
import argparse
import time
import csv  # [추가] CSV 저장을 위한 모듈
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

# --- 커스텀 모듈 임포트 ---
from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGamePlayerCNN import PlayerCnnNet

# --- 기본 설정 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 학습 장치: {device}")

difficulty = 0.15

# --- [핵심] 하이퍼파라미터 설정 함수 ---
def get_hyperparameters(mode):
    common_params = {
        'GAMMA': 0.99,
        'MAX_EPISODES': 20000,
        'PRINT_INTERVAL': 20,
        'BUFFER_LIMIT': 50000,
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
    
    # [추가] CSV 파일 생성 및 헤더 작성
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
        env = CoinGameEnv(use_image=True, headless=False) 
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

        # # [진단 코드] 첫 번째 상태를 이미지로 저장해보기
        # if mode == 'cnn':
        #     import cv2
        #     # state가 (Channel, Height, Width) 형태라고 가정 (PyTorch)
        #     # 텐서라면 numpy로 변환 필요
        #     check_img = state[0] # 첫 번째 프레임만 확인
        #     if isinstance(check_img, torch.Tensor):
        #         check_img = check_img.cpu().numpy()

        #     # 0~1 사이 값이라면 255를 곱해줌
        #     if check_img.max() <= 1.0:
        #         check_img = (check_img * 255).astype(np.uint8)

        #     cv2.imwrite("debug_agent_view.png", check_img)
        #     print("📸 [진단] 에이전트가 보는 화면을 'debug_agent_view.png'로 저장했습니다. 확인해보세요!")

        done = False
        step_count = 0
        episode_score = 0.0 # [추가] 단일 에피소드 점수 기록용
        episode_loss = 0.0  # [추가] 단일 에피소드 로스 기록용 (평균 계산용)
        train_count = 0     # [추가] 한 에피소드 내 학습 횟수
        
        while not done:
            step_count += 1

            action = q_net.sample_action(state, epsilon)
            next_state, reward, done, info = env.step(action)
            memory.put((state, action, reward, next_state, done))
            state = next_state
            
            score_sum += reward
            episode_score += reward # [추가] 현재 에피소드 점수 누적
            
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

        # [추가] CSV 로그 저장 (매 에피소드 마다 저장)
        # 에피소드 내 평균 Loss 계산 (학습이 한 번도 안 일어났으면 0)
        avg_ep_loss = episode_loss / train_count if train_count > 0 else 0.0
        elapsed_now = time.time() - start_time
        csv_writer.writerow([n_epi, episode_score, avg_ep_loss, epsilon, elapsed_now])
        # 파일 버퍼 비우기 (중간에 꺼져도 데이터 보존)
        if n_epi % 10 == 0: 
            csv_file.flush()
            
        # 콘솔 출력 및 텐서보드 기록 (PRINT_INTERVAL 주기)
        if n_epi % hp['PRINT_INTERVAL'] == 0 and n_epi != 0:
            avg_score = score_sum / hp['PRINT_INTERVAL']
            avg_loss = loss_sum / hp['PRINT_INTERVAL'] # 주의: 누적된 loss의 단순 평균
            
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
    
    # 3단 결과 그래프 생성 (라벨 수정됨)
    print("📊 결과 그래프 생성 중...")
    plt.figure(figsize=(10, 12))
    
    plt.subplot(3, 1, 1)
    plt.plot(history_epi, history_score, label='Average Reward', color='blue') # 라벨 수정
    plt.xlabel('Episodes')
    plt.ylabel('Average Reward') # Y축 라벨 수정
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