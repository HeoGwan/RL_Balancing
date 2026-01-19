import torch
import pygame
import argparse
import os

from CoinGameEnv import CoinGameEnv
from CoinGamePlayer import PlayerQNet
from CoinGamePlayerCNN import PlayerCnnNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--model_path', type=str, required=True, help="플레이어 모델 경로 (.pth)")
    args = parser.parse_args()

    # 1. 모델 및 환경 로드
    if args.mode == 'mlp':
        env = CoinGameEnv(use_image=False)
        player = PlayerQNet(device)
    else:
        env = CoinGameEnv(use_image=True)
        player = PlayerCnnNet(device)

    if os.path.exists(args.model_path):
        player.load_state_dict(torch.load(args.model_path, map_location=device))
        player.eval()
        print(f"✅ 모델 로드 성공: {args.model_path}")
    else:
        print(f"❌ 모델 파일 없음: {args.model_path}")
        return

    # 화면 설정
    env.screen = pygame.display.set_mode((env.WIDTH, env.HEIGHT))
    font = pygame.font.SysFont(None, 40)
    
    obs = env.reset()
    running = True
    
    print("👀 플레이어 모델 테스트 시작...")
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            
        # AI 행동 결정
        action = player.get_action(obs)
        
        # 게임 진행
        next_obs, reward, done, info = env.step(action)
        obs = next_obs
        
        # 렌더링
        env.screen.fill((0, 0, 0))
        pygame.draw.rect(env.screen, (255, 255, 255), (env.player_pos.x - 30, env.player_pos.y - 60, 60, 60))
        pygame.draw.rect(env.screen, (255, 255, 0), (env.coin_pos.x - 20, env.coin_pos.y - 20, 40, 40))
        
        score_txt = font.render(f"Score: {env.score}", True, (255, 255, 255))
        env.screen.blit(score_txt, (20, 20))
        
        pygame.display.flip()
        env.clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()