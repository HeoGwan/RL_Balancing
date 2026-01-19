# # # # # import torch
# # # # # import pygame
# # # # # import numpy as np
# # # # # import argparse
# # # # # import os

# # # # # import sys
# # # # # # 현재 파일(B.py)의 디렉토리 경로에서 부모 디렉토리(Project/)의 경로를 구함
# # # # # current_dir = os.path.dirname(os.path.abspath(__file__))
# # # # # parent_dir = os.path.dirname(current_dir)

# # # # # # 부모 디렉토리를 시스템 경로(sys.path)에 추가
# # # # # sys.path.append(parent_dir)

# # # # # from CoinGameEnv import CoinGameEnv
# # # # # from CoinGamePlayer import PlayerQNet
# # # # # from CoinGamePlayerCNN import PlayerCnnNet
# # # # # from CoinGameBalancer import BalancerQNet, BalancerPPO

# # # # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # # # # def main():
# # # # #     parser = argparse.ArgumentParser()
# # # # #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# # # # #     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
# # # # #     parser.add_argument('--player_path', type=str, required=True)
# # # # #     parser.add_argument('--balancer_path', type=str, required=True)
# # # # #     args = parser.parse_args()

# # # # #     # 1. 모델 로드
# # # # #     if args.mode == 'mlp':
# # # # #         env = CoinGameEnv(use_image=False)
# # # # #         player = PlayerQNet(device)
# # # # #     else:
# # # # #         env = CoinGameEnv(use_image=True)
# # # # #         player = PlayerCnnNet(device)
# # # # #     player.load_state_dict(torch.load(args.player_path, map_location=device))
# # # # #     player.eval()

# # # # #     if args.algorithm in ['dqn', 'oarl']:
# # # # #         balancer = BalancerQNet(device)
# # # # #     else:
# # # # #         balancer = BalancerPPO(device)
# # # # #     balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
# # # # #     balancer.eval()

# # # # #     # 2. Pygame 설정
# # # # #     env.screen = pygame.display.set_mode((env.WIDTH, env.HEIGHT))
# # # # #     pygame.display.set_caption(f"Balancer Test ({args.algorithm.upper()})")
# # # # #     font = pygame.font.SysFont(None, 30)
    
# # # # #     current_gravity = 0.15
# # # # #     recent_win_rate = 0.0
    
# # # # #     print("🚀 밸런서 시각화 테스트 시작")
    
# # # # #     running = True
# # # # #     stage = 1
    
# # # # #     while running:
# # # # #         # --- 밸런서 행동 결정 ---
# # # # #         bal_obs = np.array([recent_win_rate, current_gravity], dtype=np.float32)
        
# # # # #         if args.algorithm in ['dqn', 'oarl']:
# # # # #             action_idx = balancer.get_action(bal_obs)
# # # # #             if action_idx == 0: current_gravity -= 0.05
# # # # #             elif action_idx == 2: current_gravity += 0.05
# # # # #         else: # PPO
# # # # #             action_val = balancer.get_action_deterministic(bal_obs)
# # # # #             current_gravity += (action_val * 0.5) # Scale 0.5 적용

# # # # #         current_gravity = np.clip(current_gravity, 0.05, 5.0)
# # # # #         env.set_difficulty(current_gravity)
        
# # # # #         # --- 시뮬레이션 (화면 보여주며 진행) ---
# # # # #         coins_tested = 0
# # # # #         coins_caught = 0
        
# # # # #         # 한 스테이지(30코인) 진행
# # # # #         while coins_tested < 30 and running:
# # # # #             for event in pygame.event.get():
# # # # #                 if event.type == pygame.QUIT: running = False
            
# # # # #             # 플레이어 행동
# # # # #             obs = env.get_state() if not env.use_image else env.state_stack
# # # # #             p_action = player.get_action(obs)
# # # # #             _, _, _, info = env.step(p_action)
            
# # # # #             if info['caught']:
# # # # #                 coins_caught += 1
# # # # #                 coins_tested += 1
# # # # #             elif info['missed']:
# # # # #                 coins_tested += 1
            
# # # # #             # 그리기
# # # # #             env.screen.fill((30, 30, 30))
# # # # #             pygame.draw.rect(env.screen, (255, 255, 255), (env.player_pos.x-30, env.player_pos.y-60, 60, 60))
# # # # #             pygame.draw.rect(env.screen, (255, 255, 0), (env.coin_pos.x-20, env.coin_pos.y-20, 40, 40))
            
# # # # #             # 정보 표시
# # # # #             info_str1 = f"Stage: {stage} | Gravity: {current_gravity:.2f}"
# # # # #             info_str2 = f"Prev WR: {recent_win_rate*100:.1f}%"
# # # # #             info_str3 = f"Current: {coins_caught}/{coins_tested}"
            
# # # # #             env.screen.blit(font.render(info_str1, True, (255, 255, 255)), (10, 10))
# # # # #             env.screen.blit(font.render(info_str2, True, (100, 255, 100)), (10, 40))
# # # # #             env.screen.blit(font.render(info_str3, True, (200, 200, 200)), (10, 70))
            
# # # # #             pygame.display.flip()
# # # # #             env.clock.tick(60) # 60 FPS
            
# # # # #         recent_win_rate = coins_caught / 30 if coins_tested > 0 else 0
# # # # #         stage += 1

# # # # #     pygame.quit()

# # # # # if __name__ == "__main__":
# # # # #     main()

# # # # import torch
# # # # import numpy as np
# # # # import argparse
# # # # import os
# # # # import sys
# # # # import pygame  # [추가] 화면 출력을 위한 Pygame

# # # # # 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가하여 모듈 임포트 가능하게 설정
# # # # current_dir = os.path.dirname(os.path.abspath(__file__))
# # # # parent_dir = os.path.dirname(current_dir)
# # # # sys.path.append(parent_dir)

# # # # from CoinGameEnv import CoinGameEnv
# # # # from CoinGamePlayer import PlayerQNet
# # # # from CoinGamePlayerCNN import PlayerCnnNet
# # # # from CoinGameBalancer import BalancerQNet, BalancerPPO

# # # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # # # def main():
# # # #     parser = argparse.ArgumentParser()
# # # #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# # # #     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
# # # #     parser.add_argument('--player_path', type=str, required=True)
# # # #     parser.add_argument('--balancer_path', type=str, required=True)
# # # #     parser.add_argument('--episodes', type=int, default=10, help="테스트할 스테이지 수") # 기본값 10으로 줄임 (시각화는 오래 걸리므로)
# # # #     args = parser.parse_args()

# # # #     # 1. 모델 로드
# # # #     # [설명] 우리가 직접 화면을 그릴 것이므로 Env는 headless=True로 유지해도 됩니다.
# # # #     if args.mode == 'mlp':
# # # #         env = CoinGameEnv(use_image=False, headless=True)
# # # #         player = PlayerQNet(device)
# # # #     else:
# # # #         env = CoinGameEnv(use_image=True, headless=True)
# # # #         player = PlayerCnnNet(device)
    
# # # #     if os.path.exists(args.player_path):
# # # #         player.load_state_dict(torch.load(args.player_path, map_location=device))
# # # #         player.eval()
# # # #     else:
# # # #         print(f"❌ 플레이어 모델 없음: {args.player_path}")
# # # #         return

# # # #     if args.algorithm in ['dqn', 'oarl']:
# # # #         balancer = BalancerQNet(device)
# # # #     else:
# # # #         balancer = BalancerPPO(device)
        
# # # #     if os.path.exists(args.balancer_path):
# # # #         balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
# # # #         balancer.eval()
# # # #     else:
# # # #         print(f"❌ 밸런서 모델 없음: {args.balancer_path}")
# # # #         return

# # # #     # 2. [추가] Pygame 초기화 (화면 설정)
# # # #     pygame.init()
    
# # # #     # 환경 크기 가져오기 (없으면 기본값 400x600)
# # # #     W = getattr(env, 'WIDTH', 400)
# # # #     H = getattr(env, 'HEIGHT', 600)
    
# # # #     screen = pygame.display.set_mode((W, H))
# # # #     pygame.display.set_caption(f"Visual Test - {args.algorithm.upper()}")
    
# # # #     font = pygame.font.SysFont("Arial", 20)
# # # #     clock = pygame.time.Clock() # 프레임 조절용

# # # #     # 3. 시뮬레이션 시작
# # # #     print(f"🚀 Visual 테스트 시작 ({args.episodes} Stages)...")
    
# # # #     GRAVITY_MIN = 0.05
# # # #     GRAVITY_MAX = 5.0
    
# # # #     if args.algorithm == 'ppo':
# # # #         MAX_GRAVITY_CHANGE = 0.2
# # # #     else:
# # # #         MAX_GRAVITY_CHANGE = 0.01 
    
# # # #     current_gravity = 0.5 
# # # #     recent_win_rate = 0.5 
    
# # # #     running = True # 게임 루프 제어 변수

# # # #     for stage in range(args.episodes):
# # # #         if not running: break

# # # #         # 밸런서 관측값 생성
# # # #         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
# # # #         bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
# # # #         delta_gravity = 0.0 

# # # #         # 밸런서 행동 결정
# # # #         if args.algorithm in ['dqn', 'oarl']:
# # # #             action_idx = balancer.get_action(bal_obs)
# # # #             if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
# # # #             elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
# # # #         else: # PPO
# # # #             action_val = balancer.get_action_deterministic(bal_obs)
# # # #             action_val = np.clip(action_val, -1.0, 1.0)
# # # #             delta_gravity = action_val * MAX_GRAVITY_CHANGE

# # # #         # 중력 적용
# # # #         current_gravity += delta_gravity
# # # #         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
# # # #         env.set_difficulty(current_gravity)
        
# # # #         # 플레이어 테스트
# # # #         coins_tested = 0
# # # #         coins_caught = 0
        
# # # #         obs = env.reset() # 초기 상태

# # # #         # 한 스테이지 (100 코인)
# # # #         while coins_tested < 100 and running:
# # # #             # [추가] Pygame 이벤트 처리 (창 닫기 버튼 감지)
# # # #             for event in pygame.event.get():
# # # #                 if event.type == pygame.QUIT:
# # # #                     running = False

# # # #             p_action = player.get_action(obs)
# # # #             next_obs, _, _, info = env.step(p_action)
# # # #             obs = next_obs
            
# # # #             if info['caught']:
# # # #                 coins_caught += 1
# # # #                 coins_tested += 1
# # # #             elif info['missed']:
# # # #                 coins_tested += 1
            
# # # #             # [추가] 화면 그리기 (Rendering)
# # # #             screen.fill((30, 30, 30)) # 배경색

# # # #             try:
# # # #                 # Env 내부 좌표 가져오기 (변수명 확인 필요: 보통 env.player_pos, env.coin_pos 사용)
# # # #                 # 안전하게 좌표 추출
# # # #                 if hasattr(env, 'player_pos'):
# # # #                     px = int(env.player_pos.x) if hasattr(env.player_pos, 'x') else int(env.player_pos[0])
# # # #                     py = int(env.player_pos.y) if hasattr(env.player_pos, 'y') else int(env.player_pos[1])
# # # #                     cx = int(env.coin_pos.x) if hasattr(env.coin_pos, 'x') else int(env.coin_pos[0])
# # # #                     cy = int(env.coin_pos.y) if hasattr(env.coin_pos, 'y') else int(env.coin_pos[1])
# # # #                 else:
# # # #                     # 좌표를 못 찾으면 중앙에 표시 (디버깅용)
# # # #                     px, py, cx, cy = W//2, H-50, W//2, 50
                
# # # #                 # 플레이어와 코인 그리기
# # # #                 pygame.draw.rect(screen, (200, 200, 255), (px - 25, py - 10, 50, 20)) # 플레이어 바
# # # #                 pygame.draw.circle(screen, (255, 255, 0), (cx, cy), 10) # 코인

# # # #             except Exception:
# # # #                 pass # 그리기 오류 시 무시

# # # #             # 텍스트 정보 표시
# # # #             info_texts = [
# # # #                 f"Stage: {stage + 1}/{args.episodes}",
# # # #                 f"Gravity: {current_gravity:.2f}",
# # # #                 f"Win Rate: {recent_win_rate:.2f}",
# # # #                 f"Progress: {coins_tested}/100"
# # # #             ]
# # # #             for i, text in enumerate(info_texts):
# # # #                 msg = font.render(text, True, (255, 255, 255))
# # # #                 screen.blit(msg, (10, 10 + i * 25))

# # # #             pygame.display.flip() # 화면 업데이트
# # # #             clock.tick(60) # [중요] 60 FPS로 속도 제한 (이게 없으면 너무 빨라서 안 보임)
        
# # # #         recent_win_rate = coins_caught / 100
        
# # # #         print(f"Stage {stage+1} End | Gravity: {current_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

# # # #     # [수정] 그래프 저장 부분 삭제 및 Pygame 종료
# # # #     pygame.quit()
# # # #     print("✅ Visual Test 종료")

# # # # if __name__ == "__main__":
# # # #     main()

# # # import torch
# # # import numpy as np
# # # import argparse
# # # import os
# # # import sys
# # # import pygame  # 화면 출력을 위한 Pygame

# # # # 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가하여 모듈 임포트 가능하게 설정
# # # current_dir = os.path.dirname(os.path.abspath(__file__))
# # # parent_dir = os.path.dirname(current_dir)
# # # sys.path.append(parent_dir)

# # # from CoinGameEnv import CoinGameEnv
# # # from CoinGamePlayer import PlayerQNet
# # # from CoinGamePlayerCNN import PlayerCnnNet
# # # from CoinGameBalancer import BalancerQNet, BalancerPPO

# # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # # def main():
# # #     parser = argparse.ArgumentParser()
# # #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# # #     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
# # #     parser.add_argument('--player_path', type=str, required=True)
# # #     parser.add_argument('--balancer_path', type=str, required=True)
# # #     parser.add_argument('--episodes', type=int, default=10, help="테스트할 스테이지 수") 
# # #     args = parser.parse_args()

# # #     # 1. 모델 로드
# # #     # [설명] 화면은 Pygame으로 직접 그릴 것이므로 Env는 headless=True로 둡니다.
# # #     if args.mode == 'mlp':
# # #         env = CoinGameEnv(use_image=False, headless=True)
# # #         player = PlayerQNet(device)
# # #     else:
# # #         env = CoinGameEnv(use_image=True, headless=True)
# # #         player = PlayerCnnNet(device)
    
# # #     if os.path.exists(args.player_path):
# # #         player.load_state_dict(torch.load(args.player_path, map_location=device))
# # #         player.eval()
# # #     else:
# # #         print(f"❌ 플레이어 모델 없음: {args.player_path}")
# # #         return

# # #     if args.algorithm in ['dqn', 'oarl']:
# # #         balancer = BalancerQNet(device)
# # #     else:
# # #         balancer = BalancerPPO(device)
        
# # #     if os.path.exists(args.balancer_path):
# # #         balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
# # #         balancer.eval()
# # #     else:
# # #         print(f"❌ 밸런서 모델 없음: {args.balancer_path}")
# # #         return

# # #     # 2. Pygame 초기화 (화면 설정)
# # #     pygame.init()
    
# # #     # 환경 크기 가져오기 (없으면 기본값 400x600)
# # #     W = getattr(env, 'WIDTH', 400)
# # #     H = getattr(env, 'HEIGHT', 600)
    
# # #     screen = pygame.display.set_mode((W, H))
# # #     pygame.display.set_caption(f"Visual Test - {args.algorithm.upper()}")
    
# # #     font = pygame.font.SysFont("Arial", 20)
# # #     clock = pygame.time.Clock() # 프레임 조절용

# # #     # 3. 시뮬레이션 시작
# # #     print(f"🚀 Visual 테스트 시작 ({args.episodes} Stages)...")
    
# # #     GRAVITY_MIN = 0.05
# # #     GRAVITY_MAX = 5.0
    
# # #     if args.algorithm == 'ppo':
# # #         MAX_GRAVITY_CHANGE = 0.2
# # #     else:
# # #         MAX_GRAVITY_CHANGE = 0.01 
    
# # #     current_gravity = 0.5 
# # #     recent_win_rate = 0.5 
    
# # #     running = True # 게임 루프 제어 변수

# # #     for stage in range(args.episodes):
# # #         if not running: break

# # #         # 밸런서 관측값 생성
# # #         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
# # #         bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
# # #         delta_gravity = 0.0 

# # #         # 밸런서 행동 결정
# # #         if args.algorithm in ['dqn', 'oarl']:
# # #             action_idx = balancer.get_action(bal_obs)
# # #             if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
# # #             elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
# # #         else: # PPO
# # #             action_val = balancer.get_action_deterministic(bal_obs)
# # #             action_val = np.clip(action_val, -1.0, 1.0)
# # #             delta_gravity = action_val * MAX_GRAVITY_CHANGE

# # #         # 중력 적용
# # #         current_gravity += delta_gravity
# # #         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
# # #         env.set_difficulty(current_gravity)
        
# # #         # 플레이어 테스트
# # #         coins_tested = 0
# # #         coins_caught = 0
        
# # #         obs = env.reset() # 초기 상태

# # #         # 한 스테이지 (100 코인)
# # #         while coins_tested < 100 and running:
# # #             # Pygame 이벤트 처리 (창 닫기 버튼 감지)
# # #             for event in pygame.event.get():
# # #                 if event.type == pygame.QUIT:
# # #                     running = False

# # #             p_action = player.get_action(obs)
# # #             next_obs, _, _, info = env.step(p_action)
# # #             obs = next_obs
            
# # #             if info['caught']:
# # #                 coins_caught += 1
# # #                 coins_tested += 1
# # #             elif info['missed']:
# # #                 coins_tested += 1
            
# # #             # ------------------------------------------------------------------
# # #             # [핵심] 화면 그리기 (Rendering)
# # #             # ------------------------------------------------------------------
# # #             screen.fill((30, 30, 30)) # 배경색

# # #             try:
# # #                 # Env 내부 좌표 가져오기 (변수명 호환성 처리)
# # #                 # env.player_pos가 Vector2 객체이거나 리스트일 수 있음
# # #                 if hasattr(env, 'player_pos'):
# # #                     # 플레이어 좌표 추출
# # #                     if hasattr(env.player_pos, 'x'): 
# # #                         px, py = int(env.player_pos.x), int(env.player_pos.y)
# # #                     else: 
# # #                         px, py = int(env.player_pos[0]), int(env.player_pos[1])
                    
# # #                     # 코인 좌표 추출
# # #                     if hasattr(env.coin_pos, 'x'):
# # #                         cx, cy = int(env.coin_pos.x), int(env.coin_pos.y)
# # #                     else:
# # #                         cx, cy = int(env.coin_pos[0]), int(env.coin_pos[1])
# # #                 else:
# # #                     # 좌표를 못 찾으면 중앙에 표시 (디버깅용 안전장치)
# # #                     px, py, cx, cy = W//2, H-50, W//2, 50
                
# # #                 # 플레이어와 코인 그리기
# # #                 pygame.draw.rect(screen, (200, 200, 255), (px - 25, py - 10, 50, 20)) # 플레이어 바
# # #                 pygame.draw.circle(screen, (255, 255, 0), (cx, cy), 10) # 코인

# # #             except Exception:
# # #                 pass # 그리기 오류 시 무시하고 계속 진행

# # #             # 텍스트 정보 표시
# # #             info_texts = [
# # #                 f"Stage: {stage + 1}/{args.episodes}",
# # #                 f"Gravity: {current_gravity:.2f}",
# # #                 f"Win Rate: {recent_win_rate:.2f}",
# # #                 f"Progress: {coins_tested}/100"
# # #             ]
# # #             for i, text in enumerate(info_texts):
# # #                 msg = font.render(text, True, (255, 255, 255))
# # #                 screen.blit(msg, (10, 10 + i * 25))

# # #             pygame.display.flip() # 화면 업데이트
# # #             clock.tick(60) # [중요] 60 FPS로 속도 제한
        
# # #         recent_win_rate = coins_caught / 100
        
# # #         print(f"Stage {stage+1} End | Gravity: {current_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

# # #     # Pygame 종료
# # #     pygame.quit()
# # #     print("✅ Visual Test 종료")

# # # if __name__ == "__main__":
# # #     main()

# # import torch
# # import numpy as np
# # import argparse
# # import os
# # import sys
# # # pygame 임포트 삭제 (Env 내부에서 처리함)

# # # 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가
# # current_dir = os.path.dirname(os.path.abspath(__file__))
# # parent_dir = os.path.dirname(current_dir)
# # sys.path.append(parent_dir)

# # from CoinGameEnv import CoinGameEnv
# # from CoinGamePlayer import PlayerQNet
# # from CoinGamePlayerCNN import PlayerCnnNet
# # from CoinGameBalancer import BalancerQNet, BalancerPPO

# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # def main():
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
# #     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
# #     parser.add_argument('--player_path', type=str, required=True)
# #     parser.add_argument('--balancer_path', type=str, required=True)
# #     parser.add_argument('--episodes', type=int, default=10, help="테스트할 스테이지 수")
# #     args = parser.parse_args()

# #     # 1. 모델 로드
# #     # [핵심 수정] headless=False로 설정하여 Env가 직접 창을 띄우고 그리게 함
# #     if args.mode == 'mlp':
# #         env = CoinGameEnv(use_image=False, headless=False)
# #         player = PlayerQNet(device)
# #     else:
# #         env = CoinGameEnv(use_image=True, headless=False)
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

# #     # 2. 시뮬레이션 시작
# #     print(f"🚀 Visual 테스트 시작 ({args.episodes} Stages)...")
    
# #     GRAVITY_MIN = 0.05
# #     GRAVITY_MAX = 5.0
    
# #     if args.algorithm == 'ppo':
# #         MAX_GRAVITY_CHANGE = 0.2
# #     else:
# #         MAX_GRAVITY_CHANGE = 0.01 
    
# #     current_gravity = 0.5 
# #     recent_win_rate = 0.5 
    
# #     # 3. 게임 루프
# #     for stage in range(args.episodes):
# #         # 밸런서 관측값 생성
# #         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
# #         bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
# #         delta_gravity = 0.0 

# #         # 밸런서 행동 결정
# #         if args.algorithm in ['dqn', 'oarl']:
# #             action_idx = balancer.get_action(bal_obs)
# #             if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
# #             elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
# #         else: # PPO
# #             action_val = balancer.get_action_deterministic(bal_obs)
# #             action_val = np.clip(action_val, -1.0, 1.0)
# #             delta_gravity = action_val * MAX_GRAVITY_CHANGE

# #         # 중력 적용
# #         current_gravity += delta_gravity
# #         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
# #         env.set_difficulty(current_gravity)
        
# #         # 플레이어 테스트 초기화
# #         coins_tested = 0
# #         coins_caught = 0
        
# #         obs = env.reset() # Env 내부에서 화면 초기화 됨

# #         # 한 스테이지 진행 (100 코인)
# #         # headless=False이므로 env.step() 내부에서 60FPS 조절 및 렌더링이 자동으로 수행됨
# #         while coins_tested < 100:
            
# #             p_action = player.get_action(obs)
            
# #             # [핵심] 여기서 env.step을 호출하면 Env 내부 코드에 의해 화면이 그려짐
# #             next_obs, _, _, info = env.step(p_action)
# #             obs = next_obs
            
# #             if info['caught']:
# #                 coins_caught += 1
# #                 coins_tested += 1
# #             elif info['missed']:
# #                 coins_tested += 1
        
# #         recent_win_rate = coins_caught / 100
# #         print(f"Stage {stage+1} End | Gravity: {current_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

# #     print("✅ Visual Test 종료")

# # if __name__ == "__main__":
# #     main()

# import torch
# import numpy as np
# import argparse
# import os
# import sys
# import pygame  # [필수] 이벤트를 받기 위해 필요

# # 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)

# from CoinGameEnv import CoinGameEnv
# from CoinGamePlayer import PlayerQNet
# from CoinGamePlayerCNN import PlayerCnnNet
# from CoinGameBalancer import BalancerQNet, BalancerPPO

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
#     parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
#     parser.add_argument('--player_path', type=str, required=True)
#     parser.add_argument('--balancer_path', type=str, required=True)
#     parser.add_argument('--episodes', type=int, default=10)
#     args = parser.parse_args()

#     # 1. 모델 로드 (headless=False로 설정하여 Env가 Pygame 창을 만들게 함)
#     if args.mode == 'mlp':
#         env = CoinGameEnv(use_image=False, headless=False)
#         player = PlayerQNet(device)
#     else:
#         env = CoinGameEnv(use_image=True, headless=False)
#         player = PlayerCnnNet(device)
    
#     if os.path.exists(args.player_path):
#         player.load_state_dict(torch.load(args.player_path, map_location=device))
#         player.eval()
#     else:
#         print(f"❌ 플레이어 모델 없음: {args.player_path}")
#         return

#     if args.algorithm in ['dqn', 'oarl']:
#         balancer = BalancerQNet(device)
#     else:
#         balancer = BalancerPPO(device)
        
#     if os.path.exists(args.balancer_path):
#         balancer.load_state_dict(torch.load(args.balancer_path, map_location=device))
#         balancer.eval()
#     else:
#         print(f"❌ 밸런서 모델 없음: {args.balancer_path}")
#         return

#     # 2. Pygame 설정 (Env가 만든 화면 객체를 가져옴)
#     # Env 내부에서 이미 pygame.init()과 set_mode()가 실행되었으므로 가져다 씁니다.
#     screen = env.screen 
#     clock = pygame.time.Clock()
#     font = pygame.font.SysFont("Arial", 20)

#     print(f"🚀 Visual 테스트 시작 ({args.episodes} Stages)...")
    
#     GRAVITY_MIN = 0.05
#     GRAVITY_MAX = 5.0
    
#     if args.algorithm == 'ppo':
#         MAX_GRAVITY_CHANGE = 0.2
#     else:
#         MAX_GRAVITY_CHANGE = 0.01 
    
#     current_gravity = 0.5 
#     recent_win_rate = 0.5 
    
#     running = True

#     for stage in range(args.episodes):
#         if not running: break

#         # 밸런서 로직
#         norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
#         bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
#         delta_gravity = 0.0 
#         if args.algorithm in ['dqn', 'oarl']:
#             action_idx = balancer.get_action(bal_obs)
#             if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
#             elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
#         else: # PPO
#             action_val = balancer.get_action_deterministic(bal_obs)
#             action_val = np.clip(action_val, -1.0, 1.0)
#             delta_gravity = action_val * MAX_GRAVITY_CHANGE

#         current_gravity += delta_gravity
#         current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
#         env.set_difficulty(current_gravity)
        
#         # 플레이어 테스트 초기화
#         coins_tested = 0
#         coins_caught = 0
        
#         obs = env.reset()

#         while coins_tested < 100 and running:
#             # ---------------------------------------------------------
#             # [핵심 해결책] 여기서 이벤트를 처리해야 "응답 없음"이 안 뜹니다.
#             # ---------------------------------------------------------
#             for event in pygame.event.get():
#                 if event.type == pygame.QUIT:
#                     running = False

#             # 플레이어 행동
#             p_action = player.get_action(obs)
#             next_obs, _, _, info = env.step(p_action)
#             obs = next_obs
            
#             if info['caught']:
#                 coins_caught += 1
#                 coins_tested += 1
#             elif info['missed']:
#                 coins_tested += 1
            
#             # ---------------------------------------------------------
#             # [핵심 해결책] Env가 headless=False여도 step() 안에서 
#             # 그림을 안 그려줄 수 있으므로, 여기서 강제로 그립니다.
#             # ---------------------------------------------------------
#             screen.fill((30, 30, 30)) # 배경 지우기

#             # Env의 좌표 데이터 가져오기 (호환성 처리)
#             try:
#                 if hasattr(env, 'player_pos'):
#                     # Vector2 객체거나 튜플일 수 있음
#                     px = int(env.player_pos.x) if hasattr(env.player_pos, 'x') else int(env.player_pos[0])
#                     py = int(env.player_pos.y) if hasattr(env.player_pos, 'y') else int(env.player_pos[1])
#                     cx = int(env.coin_pos.x) if hasattr(env.coin_pos, 'x') else int(env.coin_pos[0])
#                     cy = int(env.coin_pos.y) if hasattr(env.coin_pos, 'y') else int(env.coin_pos[1])
                    
#                     # 그리기
#                     pygame.draw.rect(screen, (200, 200, 255), (px - 25, py - 10, 50, 20)) 
#                     pygame.draw.circle(screen, (255, 255, 0), (cx, cy), 10)
#             except:
#                 pass 

#             # 정보 텍스트
#             info_texts = [
#                 f"Stage: {stage + 1}/{args.episodes}",
#                 f"Gravity: {current_gravity:.2f}",
#                 f"Win Rate: {recent_win_rate:.2f}",
#                 f"Count: {coins_tested}/100"
#             ]
#             for i, text in enumerate(info_texts):
#                 msg = font.render(text, True, (255, 255, 255))
#                 screen.blit(msg, (10, 10 + i * 25))

#             # 화면 갱신 및 프레임 제한 (이게 없으면 멈춘 것처럼 보임)
#             pygame.display.flip()
#             clock.tick(60) 
        
#         recent_win_rate = coins_caught / 100
#         print(f"Stage {stage+1} End | Gravity: {current_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

#     pygame.quit()
#     print("✅ Visual Test 종료")

# if __name__ == "__main__":
#     main()

import torch
import numpy as np
import argparse
import os
import sys
import pygame  # 화면 출력을 위한 Pygame

# 현재 파일의 부모 디렉토리(Root)를 sys.path에 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGamePlayerCNN import PlayerCnnNet
from CoinGameBalancer import BalancerQNet, BalancerPPO

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

difficulty = 0.15

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--algorithm', type=str, default='dqn', choices=['dqn', 'ppo', 'oarl'])
    parser.add_argument('--player_path', type=str, required=True)
    parser.add_argument('--balancer_path', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=10)
    args = parser.parse_args()

    # 1. 모델 로드
    # Env가 창을 띄우게 하려면 headless=False여야 하지만, 
    # 테스트 코드에서 직접 제어권을 갖기 위해 headless=False로 열고
    # 그리기 로직을 테스트 코드에서 수행하여 확실하게 동기화합니다.
    if args.mode == 'mlp':
        env = CoinGameEnv(use_image=False, headless=False)
        player = PlayerQNet(device)
    else:
        env = CoinGameEnv(use_image=True, headless=False)
        player = PlayerCnnNet(device)
    
    env.set_difficulty(difficulty)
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

    # 2. Pygame 설정 (Env의 화면 객체 가져오기)
    screen = env.screen 
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    print(f"🚀 Visual 테스트 시작 ({args.episodes} Stages)...")
    
    GRAVITY_MIN = 0.05
    GRAVITY_MAX = 5.0
    
    if args.algorithm == 'ppo':
        MAX_GRAVITY_CHANGE = 0.2
    else:
        MAX_GRAVITY_CHANGE = 0.01 
    
    current_gravity = difficulty
    recent_win_rate = 0.5 
    
    running = True

    for stage in range(args.episodes):
        if not running: break

        # 밸런서 로직
        norm_gravity = (current_gravity - GRAVITY_MIN) / (GRAVITY_MAX - GRAVITY_MIN)
        bal_obs = np.array([recent_win_rate, norm_gravity], dtype=np.float32)
        
        delta_gravity = 0.0 
        if args.algorithm in ['dqn', 'oarl']:
            action_idx = balancer.get_action(bal_obs)
            if action_idx == 0: delta_gravity = -MAX_GRAVITY_CHANGE
            elif action_idx == 2: delta_gravity = MAX_GRAVITY_CHANGE
        else: # PPO
            action_val = balancer.get_action_deterministic(bal_obs)
            action_val = np.clip(action_val, -1.0, 1.0)
            delta_gravity = action_val * MAX_GRAVITY_CHANGE

        current_gravity += delta_gravity
        current_gravity = np.clip(current_gravity, GRAVITY_MIN, GRAVITY_MAX)
        env.set_difficulty(current_gravity)
        
        coins_tested = 0
        coins_caught = 0
        
        obs = env.reset()

        while coins_tested < 100 and running:
            # 이벤트 처리 (응답 없음 방지)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            # 플레이어 행동
            p_action = player.get_action(obs)
            next_obs, _, _, info = env.step(p_action)
            obs = next_obs
            
            if info['caught']:
                coins_caught += 1
                coins_tested += 1
            elif info['missed']:
                coins_tested += 1
            
            # ---------------------------------------------------------
            # [수정됨] CoinGameEnv 원본과 100% 동일한 그리기 로직
            # ---------------------------------------------------------
            
            # 1. 배경: 완전 검은색
            screen.fill((0, 0, 0)) 

            try:
                # 좌표 추출
                if hasattr(env, 'player_pos'):
                    px = int(env.player_pos.x) if hasattr(env.player_pos, 'x') else int(env.player_pos[0])
                    py = int(env.player_pos.y) if hasattr(env.player_pos, 'y') else int(env.player_pos[1])
                    cx = int(env.coin_pos.x) if hasattr(env.coin_pos, 'x') else int(env.coin_pos[0])
                    cy = int(env.coin_pos.y) if hasattr(env.coin_pos, 'y') else int(env.coin_pos[1])
                    
                    # 2. 플레이어: 흰색 (255, 255, 255), 크기 60x60
                    # 좌표 기준: player_pos는 바닥 중앙 기준이므로 x-30, y-60
                    pygame.draw.rect(screen, (255, 255, 255), (px - 30, py - 60, 60, 60))
                    
                    # 3. 코인: 노란색 (255, 255, 0), 크기 40x40
                    # 좌표 기준: coin_pos는 중앙 기준이므로 x-20, y-20
                    pygame.draw.rect(screen, (255, 255, 0), (cx - 20, cy - 20, 40, 40))

            except:
                pass 

            # 정보 텍스트 (화면 상단에 작게 표시)
            info_texts = [
                f"Stage: {stage + 1}/{args.episodes}",
                f"Gravity: {current_gravity:.2f}",
                f"Win Rate: {recent_win_rate:.2f}",
                f"Count: {coins_tested}/100"
            ]
            for i, text in enumerate(info_texts):
                # 텍스트는 잘 보이게 흰색으로 유지
                msg = font.render(text, True, (255, 255, 255))
                screen.blit(msg, (10, 10 + i * 25))

            # 화면 갱신 및 60 FPS 유지
            pygame.display.flip()
            clock.tick(60) 
        
        recent_win_rate = coins_caught / 100
        print(f"Stage {stage+1} End | Gravity: {current_gravity:.2f} | WinRate: {recent_win_rate:.2f}")

    pygame.quit()
    print("✅ Visual Test 종료")

if __name__ == "__main__":
    main()