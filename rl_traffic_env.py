import os
import sys
import numpy as np
import traci

# *************************************************************
# 💡 環境設定 (SUMOパスはあなたの環境に合わせてください)
# *************************************************************
sumo_home = "C:\\Program Files (x86)\\Eclipse\\Sumo" 
try:
    if 'SUMO_HOME' in os.environ:
        sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
    else:
        # ユーザー設定のパスを優先
        sys.path.append(os.path.join(sumo_home, 'tools'))
    import traci
except ImportError:
    sys.exit("SUMO tools path is not set correctly.")

# -----------------
# パラメータ設定
# -----------------
TRAFFIC_LIGHT_IDS = ["C1", "C2", "C3", "C4"] 
YELLOW_DURATION = 3     # 黄信号の持続時間
MIN_GREEN_DURATION = 5  # 最小青信号持続時間 (ユーザー指定)


class TrafficSignalEnv:
    """
    Traciを使用してSUMOと通信するマルチエージェント強化学習環境の基本クラス。
    各交差点（エージェント）に共通の状態取得、行動適用、報酬計算ロジックを提供します。
    """
    
    def __init__(self, sumo_cfg_file, start_step=0):
        self.sumo_cfg_file = sumo_cfg_file
        self.start_step = start_step
        self.episode_step = 0
        self.is_running = False
        
        # 信号機の現在のフェーズと、直前の切り替え時間
        # (phase_index, last_change_step) を格納
        self.traffic_lights_state = {
            # 初期フェーズ (0: EW Green / NS Red)
            tl_id: (0, 0) for tl_id in TRAFFIC_LIGHT_IDS 
        }

    def _get_tl_lanes(self, tl_id):
        """指定された信号機IDに接続されているすべての進入レーンを取得する"""
        # この設定は4交差点マップの標準的な接続に基づいています。
        if tl_id == "C1":
            # E->C1, W->C1, N->C1, S->C1
            return {
                'EW': ["C2_to_C1_0", "C2_to_C1_1", "W1_to_C1_0", "W1_to_C1_1"],
                'NS': ["N1_to_C3_0", "N1_to_C3_1", "S1_to_C1_0", "S1_to_C1_1"] # N1_to_C3_0/1 はC3へのエッジだが、ここではC1に流れ込むすべてのレーンを抽象的に扱う
            }
        # 他の交差点も同様に定義が必要です。ここではC1を例として示します。
        return {'EW': [], 'NS': []} # 簡略化のためC1以外は空とする

    def get_state(self):
        """
        すべてのエージェントの状態（合計待ち時間）を取得する。
        グローバルな待ち時間をローカルな状態として使用する。
        """
        global_waiting_time = 0.0
        
        # ネットワーク内の全車両の待ち時間を合計
        for veh_id in traci.vehicle.getIDList():
            global_waiting_time += traci.vehicle.getWaitingTime(veh_id)
            
        # ユーザー指定: 4方向の合計待ち時間（グローバル待ち時間）を状態とする
        # マルチエージェント学習では、通常は各交差点のローカルな流入量（キュー長など）を状態としますが、
        # ここではユーザーの指定通り、グローバルな待ち時間をすべてのエージェントの状態とします。
        
        state = {
            tl_id: [global_waiting_time] for tl_id in TRAFFIC_LIGHT_IDS
        }
        return state

    def get_reward(self):
        """
        システム全体の合計待ち時間の負の値（グローバル報酬）を取得する。
        """
        # Traciの機能を使って、このステップでのシステム全体の待ち時間を取得
        # SUMOでは、traci.getWaitingTime()は前回のステップからの累積値ではなく、
        # 直前のステップで車両が停止していた時間（つまり待ち時間）を返すため、
        # すべての車両の待ち時間を合計することで、このステップのシステム合計待ち時間となる。
        global_waiting_time = 0.0
        for veh_id in traci.vehicle.getIDList():
            global_waiting_time += traci.vehicle.getWaitingTime(veh_id)
            
        # ユーザー指定: システム全体の待ち時間の総和に基づいた負の報酬
        reward = -global_waiting_time
        
        # 全エージェントに同じグローバル報酬を返す
        return {tl_id: reward for tl_id in TRAFFIC_LIGHT_IDS}

    def apply_action(self, tl_id, action):
        """
        指定された信号機にアクション（0:NS Green, 1:EW Green）を適用する。
        最小青時間と黄信号のロジックを含む。
        """
        current_phase, last_change_step = self.traffic_lights_state[tl_id]
        
        # 最小青時間チェック: 移行期間中はアクションを無視
        if self.episode_step < last_change_step + MIN_GREEN_DURATION + YELLOW_DURATION:
            return # 最小青時間と黄信号期間中は無視

        # -------------------------------------------------------------
        # 動作ロジック
        # アクション 0: NS Green / EW Red
        # アクション 1: EW Green / NS Red
        # -------------------------------------------------------------
        
        new_phase_index = -1
        
        # アクションが現在の青信号フェーズと異なる場合のみ切り替え処理を行う
        # フェーズ0: EW Green / NS Red
        # フェーズ2: NS Green / EW Red
        
        # 現在EW Green (フェーズ0) で、アクションがNS Green (0) の場合
        if current_phase == 0 and action == 0: # EW -> NS に切り替えたい
            # 黄信号フェーズ (フェーズ1) へ移行
            new_phase_index = 1 
            
        # 現在NS Green (フェーズ2) で、アクションがEW Green (1) の場合
        elif current_phase == 2 and action == 1: # NS -> EW に切り替えたい
            # 黄信号フェーズ (フェーズ3) へ移行
            new_phase_index = 3 
            
        # -------------------------------------------------------------
        
        if new_phase_index != -1:
            # 黄信号フェーズへ移行
            traci.trafficlight.setPhase(tl_id, new_phase_index)
            traci.trafficlight.setPhaseDuration(tl_id, YELLOW_DURATION)
            
            # 黄信号の持続時間を超えた後、新しい青信号フェーズへ自動的に移行するロジックを次のステップで実行する
            self.traffic_lights_state[tl_id] = (new_phase_index, self.episode_step)
        
    def step(self, actions):
        """
        シミュレーションを1ステップ進める。
        actions: {tl_id: action_index (0 or 1)} の辞書
        """
        # 1. すべての交差点でアクションを適用
        for tl_id, action in actions.items():
            self.apply_action(tl_id, action)

        # 2. 信号が黄信号フェーズにある場合、青信号フェーズに移行させる
        for tl_id, (current_phase, last_change_step) in list(self.traffic_lights_state.items()):
            # 黄信号フェーズ1 (EW Yellow) が終了したか
            if current_phase == 1 and self.episode_step >= last_change_step + YELLOW_DURATION:
                # NS Green (フェーズ2) に移行
                traci.trafficlight.setPhase(tl_id, 2)
                self.traffic_lights_state[tl_id] = (2, self.episode_step)
                
            # 黄信号フェーズ3 (NS Yellow) が終了したか
            elif current_phase == 3 and self.episode_step >= last_change_step + YELLOW_DURATION:
                # EW Green (フェーズ0) に移行
                traci.trafficlight.setPhase(tl_id, 0)
                self.traffic_lights_state[tl_id] = (0, self.episode_step)

        # 3. シミュレーションを1ステップ進める
        traci.simulationStep()
        self.episode_step += 1
        
        # 4. 状態、報酬を取得
        state = self.get_state()
        reward = self.get_reward()
        
        # 5. 終了判定 (3600ステップで強制終了)
        done = self.episode_step >= 3600
        
        # 6. 結果を返す
        return state, reward, done

    def reset(self):
        """
        SUMOシミュレーションをリセットし、初期状態を返す。
        """
        if self.is_running:
            traci.close()
            
        # SUMO起動 (SUMOバイナリと設定ファイルを指定)
        sumo_binary_path = os.path.join(sumo_home, 'bin', 'sumo.exe')
        traci.start([sumo_binary_path, "-c", self.sumo_cfg_file, "--step-length", "1.0", "--quit-on-end"])
        self.is_running = True
        self.episode_step = self.start_step
        
        # 信号機の初期状態をリセット (EW Green, step 0)
        for tl_id in TRAFFIC_LIGHT_IDS:
            traci.trafficlight.setPhase(tl_id, 0) # フェーズ0: EW Green / NS Red
            self.traffic_lights_state[tl_id] = (0, 0)
            
        # 初期状態を取得
        initial_state = self.get_state()
        
        return initial_state

    def close(self):
        """
        Traci接続を閉じる。
        """
        if self.is_running:
            traci.close()
            self.is_running = False

# テスト用の実行ブロック（このファイルを実行すると単体テストができます）
if __name__ == "__main__":
    
    # 既存のSUMO設定ファイルを使用
    sumo_cfg_path = "4cross.sumocfg" 
    
    env = TrafficSignalEnv(sumo_cfg_path)
    initial_state = env.reset()
    print("環境リセット完了。初期状態 (グローバル待ち時間):", initial_state)
    
    # 簡単なテスト走行 (100ステップ)
    print("\nテスト走行開始 (100ステップ)...")
    
    for i in range(100):
        # 4つのエージェントすべてが 'EW Green' (アクション1) を継続する例
        actions = {"C1": 1, "C2": 1, "C3": 1, "C4": 1} 
        
        # 1ステップ実行
        state, reward, done = env.step(actions)
        
        if i % 20 == 0:
            total_wait_s = list(state.values())[0][0] # グローバル待ち時間
            total_reward = list(reward.values())[0]  # グローバル報酬
            print(f"Step {i} | Wait: {total_wait_s:.2f} s | Reward: {total_reward:.2f}")
            
        if done:
            break
            
    env.close()
    print("テストシミュレーション終了。")