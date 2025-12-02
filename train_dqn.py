import numpy as np
import random
import time
from collections import deque
import pandas as pd
import matplotlib.pyplot as plt
import os

# rl_traffic_env.py から環境クラスをインポート
# 同じディレクトリにrl_traffic_env.pyがあることを前提とします
from rl_traffic_env import TrafficSignalEnv, TRAFFIC_LIGHT_IDS

# *************************************************************
# 💡 ハイパーパラメータ設定 (ユーザー指定値を使用)
# *************************************************************

# 学習パラメータ
GAMMA = 0.99              # 割引率
LEARNING_RATE = 0.0005    # 学習率 (今回は線形モデルなので、これは更新速度に影響)

# 探索戦略 (Epsilon-Greedy)
EPSILON_START = 1.0       # 探索開始値
EPSILON_END = 0.01        # 探索終了値
EPSILON_DECAY_STEPS = 100000 # 減衰ステップ数 (総ステップ数)

# リプレイバッファ (経験再生)
BUFFER_SIZE = 500000      # バッファサイズ
BATCH_SIZE = 64           # バッチサイズ (ユーザー指定値 32, 64から64を選択)

# 訓練設定
NUM_EPISODES = 50         # 訓練エピソード数 (まずは短く設定)
MAX_STEPS_PER_EPISODE = 3600 # 1エピソードの最大ステップ数 (ユーザー指定)
UPDATE_TARGET_FREQ = 1000 # ターゲットネットワーク更新頻度 (ステップ)
LOG_INTERVAL = 100        # ログ表示間隔 (ステップ)

# -----------------
# 1. 経験再生バッファ
# -----------------
class ReplayBuffer:
    """経験 (状態, 行動, 報酬, 次の状態, 終了フラグ) を保持するバッファ"""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        # 状態はリストで渡されるため、NumPy配列に変換
        state = np.array(state, dtype=np.float32)
        next_state = np.array(next_state, dtype=np.float32)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        
        # バッチサイズ分の経験をランダムにサンプリング
        batch = random.sample(self.buffer, batch_size)
        
        # 各要素をNumPy配列に変換して返す
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states), 
            np.array(actions, dtype=np.int32), 
            np.array(rewards, dtype=np.float32), 
            np.array(next_states), 
            np.array(dones, dtype=np.bool_)
        )

    def __len__(self):
        return len(self.buffer)

# -----------------
# 2. DQN エージェント (今回は簡易線形モデルを使用)
# -----------------
class DQNAgent:
    """単一の交差点に対するDQNエージェント"""
    def __init__(self, state_size, action_size, agent_id):
        self.agent_id = agent_id
        self.state_size = state_size
        self.action_size = action_size # 2 (0: NS Green, 1: EW Green)

        # 価値関数: Qネットワーク (線形モデル)
        # 状態サイズ x 行動サイズ の重み行列として表現
        # 状態が単一の「合計待ち時間」であるため、重みWは (1, 2) の行列
        self.q_network = np.random.randn(state_size, action_size) * 0.01 
        self.target_network = self.q_network.copy() # ターゲットネットワーク
        
    def get_q_values(self, state):
        """現在のQ値を計算 (線形モデル: Q = State * W)"""
        # 状態(1, 1) * 重み(1, 2) = Q値(1, 2)
        return state @ self.q_network
    
    def select_action(self, state, epsilon):
        """ε-greedy戦略に基づいて行動を選択"""
        if random.random() < epsilon:
            # 探索: ランダムに行動を選択
            return random.randrange(self.action_size)
        else:
            # 活用: Q値が最大の行動を選択
            q_values = self.get_q_values(state)
            return np.argmax(q_values)

    def train(self, experiences):
        """
        DQNの学習ステップ
        Experiences: (states, actions, rewards, next_states, dones)
        """
        states, actions, rewards, next_states, dones = experiences
        
        # ターゲットQ値の計算
        # Q_target = reward + gamma * max(Q_target(next_state, a'))
        
        # ターゲットネットワークから次の状態のQ値を計算
        # next_states (Batch, StateSize) @ target_network (StateSize, ActionSize)
        next_q_values = next_states @ self.target_network
        
        # 次の状態の最大Q値 (max_a' Q(s', a'))
        max_next_q = np.max(next_q_values, axis=1)
        
        # 終了フラグ(dones)がTrueの場所はQ_targetを報酬のみにする
        target_q_values = rewards + GAMMA * max_next_q * (1 - dones.astype(np.int32))
        
        # ---------------------------------------------
        # 勾配降下法 (今回は線形モデルの手動更新)
        # ---------------------------------------------
        
        # Qネットワークの現在のQ値をコピー
        current_q_values = states @ self.q_network
        
        # 予測誤差 (TD Error) を計算
        # current_q_values のうち、実際に行動したアクションのQ値だけを更新する
        
        # 誤差を格納する行列 (BatchSize, ActionSize)
        errors = np.zeros_like(current_q_values)
        
        # 実際に行動したアクションのインデックスにTD Targetを代入
        for i in range(len(states)):
            # 予測 Q(s, a)
            predicted_q = current_q_values[i, actions[i]]
            # ターゲット Q_target
            target_q = target_q_values[i]
            # 誤差
            errors[i, actions[i]] = target_q - predicted_q

        # 線形モデルの重み更新 (W = W + LR * State.T @ Error)
        # States: (BatchSize, StateSize)
        # Errors: (BatchSize, ActionSize)
        # Gradient: States.T @ Errors = (StateSize, ActionSize)
        gradient = states.T @ errors
        self.q_network += LEARNING_RATE * gradient
        
        # 平均誤差 (デバッグ用)
        return np.mean(np.abs(errors))
        
    def update_target_network(self):
        """ターゲットネットワークをQネットワークの重みで更新"""
        self.target_network = self.q_network.copy()
        
    def save_model(self, path):
        """モデルの重みを保存"""
        np.save(path, self.q_network)
        
    def load_model(self, path):
        """モデルの重みを読み込み"""
        self.q_network = np.load(path)
        self.target_network = self.q_network.copy()

# -----------------
# 3. 訓練ループ
# -----------------
def train_dqn_agents(env, num_episodes, max_steps):
    """
    マルチエージェントDQNの訓練を実行
    """
    # 状態サイズ (グローバル待ち時間なので1) と行動サイズ (2)
    state_size = 1 
    action_size = 2
    
    # 4つのエージェントとリプレイバッファを初期化
    agents = {
        tl_id: DQNAgent(state_size, action_size, tl_id) for tl_id in TRAFFIC_LIGHT_IDS
    }
    # すべてのエージェントが同じ経験を共有する (Global Experience Replay)
    replay_buffer = ReplayBuffer(BUFFER_SIZE)
    
    # 訓練結果のログ
    episode_rewards = []
    total_steps = 0

    print("--- 訓練開始 (I-DQN/Global Reward) ---")

    for episode in range(1, num_episodes + 1):
        # 環境をリセットし、初期状態を取得
        current_state_dict = env.reset()
        episode_reward = 0
        
        # エピソード開始時の探索率
        epsilon = max(EPSILON_END, EPSILON_START - (total_steps / EPSILON_DECAY_STEPS))
        print(f"エピソード {episode}/{num_episodes} (ε: {epsilon:.4f})")
        
        # 1エピソードの実行
        for step in range(max_steps):
            total_steps += 1
            
            # ---------------------
            # 行動選択
            # ---------------------
            actions = {}
            # 全てのエージェントの状態は同じ (グローバル待ち時間)
            global_state = list(current_state_dict.values())[0] 
            
            for tl_id, agent in agents.items():
                actions[tl_id] = agent.select_action(global_state, epsilon)
            
            # ---------------------
            # 環境実行
            # ---------------------
            next_state_dict, reward_dict, done = env.step(actions)

            # グローバル報酬を取得 (すべてのエージェントで同じ値)
            global_reward = list(reward_dict.values())[0]
            episode_reward += global_reward

            # 次の状態もすべて同じ
            next_global_state = list(next_state_dict.values())[0]

            # ---------------------
            # 経験の保存
            # ---------------------
            # すべてのエージェントは同じ経験をリプレイバッファに保存
            # 状態: グローバル待ち時間, 行動: 各エージェントの行動, 報酬: グローバル報酬
            for tl_id, agent in agents.items():
                replay_buffer.push(global_state, actions[tl_id], global_reward, next_global_state, done)
            
            current_state_dict = next_state_dict
            global_state = next_global_state

            # ---------------------
            # 学習ステップ
            # ---------------------
            if len(replay_buffer) > BATCH_SIZE:
                # バッファから経験をサンプリング
                experiences = replay_buffer.sample(BATCH_SIZE)
                if experiences is not None:
                    # すべてのエージェントを訓練 (I-DQN)
                    for agent in agents.values():
                        agent.train(experiences)

            # ---------------------
            # ターゲットネットワークの更新と探索率の減衰
            # ---------------------
            if total_steps % UPDATE_TARGET_FREQ == 0:
                for agent in agents.values():
                    agent.update_target_network()
            
            # 探索率の減衰
            if total_steps < EPSILON_DECAY_STEPS:
                epsilon = max(EPSILON_END, EPSILON_START - (total_steps / EPSILON_DECAY_STEPS))

            if done:
                break
        
        # エピソード結果の記録と表示
        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-10:])
        print(f"  -> 終了。合計ステップ: {step+1} | 累積報酬: {episode_reward:.2f} | 10エピソード平均報酬: {avg_reward:.2f}")

    env.close()
    print("--- 訓練終了 ---")
    
    # モデルの保存 (例としてC1のみ)
    agents["C1"].save_model("dqn_c1_weights.npy")
    print("\n訓練されたモデルの重みを dqn_c1_weights.npy に保存しました。")
    
    return episode_rewards

# -----------------
# メイン実行ブロック
# -----------------
if __name__ == "__main__":
    
    # 既存のSUMO設定ファイルを使用
    sumo_cfg_path = "4cross.sumocfg" 
    
    # 環境の初期化
    env = TrafficSignalEnv(sumo_cfg_path)
    
    # 訓練の実行
    reward_history = train_dqn_agents(env, NUM_EPISODES, MAX_STEPS_PER_EPISODE)
    
    # 訓練結果のグラフ化
    plt.figure(figsize=(10, 6))
    plt.plot(reward_history, label='Total Episode Reward')
    plt.title('DQN Training Progress (Global Negative Waiting Time)')
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Global Reward (Negative Waiting Time)')
    plt.grid(True)
    plt.legend()
    plt.show()
    print("訓練報酬のグラフが表示されました。")