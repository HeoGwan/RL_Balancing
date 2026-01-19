import pygame
import random
import numpy as np
import cv2  
import os

class CoinGameEnv:
    def __init__(self, width=840, height=840, use_image=False, headless=False):
        # [설정] headless=True면 창을 띄우지 않음 (학습용)
        self.headless = headless
        if self.headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        
        self.use_image = use_image
        
        pygame.init()
        self.vec = pygame.math.Vector2
        self.WIDTH = width
        self.HEIGHT = height
        
        self.current_gravity = 0.15 
        self.gravity_min = 0.01
        self.gravity_max = 10.0
        
        # [추가] 한 에피소드의 최대 길이 설정 (이게 없으면 무한 루프)
        self.max_steps = 1000 
        
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        self.clock = pygame.time.Clock()
        
        self.reset()

    def set_difficulty(self, gravity):
        self.current_gravity = np.clip(gravity, self.gravity_min, self.gravity_max)

    def reset(self):
        self.player_pos = self.vec(self.WIDTH/2, self.HEIGHT - 40)
        self.player_vel = self.vec(0, 0)
        self.player_acc = self.vec(0, 0)
        self.spawn_coin()
        
        self.score = 0
        self.steps = 0 # 스텝 초기화
        
        if self.use_image:
            img = self.get_processed_screen()
            self.state_stack = np.stack([img, img, img, img], axis=0)
            return self.state_stack
        else:
            return self.get_state_vector()

    def spawn_coin(self):
        spawn_width = self.WIDTH * 0.5
        margin = (self.WIDTH - spawn_width) / 2
        min_x = int(margin)
        max_x = int(self.WIDTH - margin)
        x = random.randint(min_x, max_x)
        self.coin_pos = self.vec(x, 0)
        self.coin_vel = self.vec(0, 0)

    def get_state_vector(self):
        state = [
            self.player_pos.x / self.WIDTH,
            self.player_vel.x / 10.0,
            (self.coin_pos.x - self.player_pos.x) / self.WIDTH, 
            (self.coin_pos.y - self.player_pos.y) / self.HEIGHT
        ]
        return np.array(state, dtype=np.float32)

    def get_processed_screen(self):
        self.screen.fill((0, 0, 0))
        pygame.draw.rect(self.screen, (255, 255, 255), (self.player_pos.x - 30, self.player_pos.y - 60, 60, 60))
        pygame.draw.rect(self.screen, (255, 255, 0), (self.coin_pos.x - 20, self.coin_pos.y - 20, 40, 40))
        
        view = pygame.surfarray.array3d(self.screen)
        view = view.transpose([1, 0, 2]) 
        
        img = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
        img = cv2.resize(img, (84, 84))
        
        return img.astype(np.float32) / 255.0

    def step(self, action):
        self.player_acc = self.vec(0, 0)
        if action == 1: self.player_acc.x = -0.8
        elif action == 2: self.player_acc.x = 0.8

        self.player_acc.x += self.player_vel.x * -0.15
        self.player_vel += self.player_acc
        self.player_pos += self.player_vel + 0.5 * self.player_acc
        self.player_pos.y = self.HEIGHT - 40 

        if self.player_pos.x > self.WIDTH - 40: self.player_pos.x = self.WIDTH - 40
        if self.player_pos.x < 20: self.player_pos.x = 20
        
        self.coin_vel.y += self.current_gravity 
        self.coin_pos += self.coin_vel
        
        caught = False 
        missed = False 
        reward = 0

        dist = self.player_pos.distance_to(self.coin_pos)
        if dist < 40:
            caught = True
            reward = 1.0
            self.score += 1
            self.spawn_coin()
        elif self.coin_pos.y > self.HEIGHT:
            missed = True
            reward = -1.0
            self.spawn_coin()
            
        self.steps += 1
        
        # [수정] 최대 스텝을 넘어가면 강제 종료 (done = True)
        done = False
        if self.steps >= self.max_steps:
            done = True
        
        info = {'caught': caught, 'missed': missed, 'gravity': self.current_gravity}
        
        if self.use_image:
            current_img = self.get_processed_screen()
            self.state_stack = np.append(self.state_stack[1:], np.expand_dims(current_img, 0), axis=0)
            return self.state_stack, reward, done, info
        else:
            return self.get_state_vector(), reward, done, info