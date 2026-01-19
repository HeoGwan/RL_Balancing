import pygame
import argparse
import os

# import sys
# # 현재 파일(B.py)의 디렉토리 경로에서 부모 디렉토리(Project/)의 경로를 구함
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)

# # 부모 디렉토리를 시스템 경로(sys.path)에 추가
# sys.path.append(parent_dir)

from CoinGameEnv import CoinGameEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='mlp', choices=['mlp', 'cnn'])
    args = parser.parse_args()

    # 1. 환경 초기화
    use_image = (args.mode == 'cnn')
    env = CoinGameEnv(use_image=use_image)
    
    # 화면 강제 활성화 (Env에서 dummy로 잡혔을 수도 있으므로)
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        del os.environ["SDL_VIDEODRIVER"]
    env.screen = pygame.display.set_mode((env.WIDTH, env.HEIGHT))
    
    print(f"🎮 수동 테스트 시작 ({args.mode.upper()} 모드)")
    print("👉 조작: [LEFT] 왼쪽, [RIGHT] 오른쪽")

    obs = env.reset()
    font = pygame.font.SysFont(None, 40)
    
    running = True
    while running:
        # 이벤트 처리
        action = 0
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]: action = 1
        if keys[pygame.K_RIGHT]: action = 2
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # 환경 진행
        next_obs, reward, done, info = env.step(action)
        
        # 화면 그리기 (Env 내부에 그리기 로직이 없으므로 여기서 그림)
        # 단, CNN 모드일 경우 Env가 내부적으로 그림을 그렸을 수 있음
        env.screen.fill((0, 0, 0))
        pygame.draw.rect(env.screen, (255, 255, 255), (env.player_pos.x - 30, env.player_pos.y - 60, 60, 60))
        pygame.draw.rect(env.screen, (255, 255, 0), (env.coin_pos.x - 20, env.coin_pos.y - 20, 40, 40))
        
        # UI 표시
        score_text = font.render(f"Score: {env.score}", True, (255, 255, 255))
        grav_text = font.render(f"Gravity: {env.current_gravity:.2f}", True, (100, 255, 100))
        env.screen.blit(score_text, (20, 20))
        env.screen.blit(grav_text, (20, 60))
        
        pygame.display.flip()
        env.clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()