import traci
import time

# -----------------
# パラメータ設定
# -----------------
# 信号機ID
TRAFFIC_LIGHT_IDS = ["C1", "C2", "C3", "C4"] 

# 要求された固定時間制御のパラメータ
EW_GREEN_DURATION = 30  # 東西方向の青信号持続時間（秒）
NS_GREEN_DURATION = 30  # 南北方向の青信号持続時間（秒）
YELLOW_DURATION = 3     # 黄信号の持続時間（秒）

# サイクルタイム (EW青 + 黄 + NS青 + 黄)
cycle_time = EW_GREEN_DURATION + YELLOW_DURATION + NS_GREEN_DURATION + YELLOW_DURATION
print(f"信号サイクルタイム: {cycle_time}秒")

# -----------------
# 信号制御のメイン関数
# -----------------
def run_fixed_time_control():
    """SUMOシミュレーションを実行し、固定時間制御（30秒/30秒）を適用する"""
    
    
    # ここはご自身の環境に合わせて修正してください (sumo-gui か sumo)
    # Traciを起動するために、.sumocfgファイルが必要です
    traci.start(["sumo", "-c", "4cross.sumocfg"])

    step = 0
    
    try:
        # シミュレーション実行 (3600秒間、または車両がいなくなるまで)
        while traci.simulation.getMinExpectedNumber() > 0 or step < 3600:
            
            current_cycle_step = step % cycle_time

            # -----------------
            # 💡 信号フェーズの切り替えロジック (30秒/30秒)
            # -----------------

            # 1. フェーズ 0: 東西青信号 (0秒 ～ 30秒)
            if 0 <= current_cycle_step < EW_GREEN_DURATION:
                # 信号フェーズインデックス 0 を設定
                phase_index = 0
            
            # 2. フェーズ 1: 黄信号 (30秒 ～ 33秒)
            elif EW_GREEN_DURATION <= current_cycle_step < EW_GREEN_DURATION + YELLOW_DURATION:
                # 信号フェーズインデックス 1 を設定 (東西から南北への移行)
                phase_index = 1

            # 3. フェーズ 2: 南北青信号 (33秒 ～ 63秒)
            elif (EW_GREEN_DURATION + YELLOW_DURATION) <= current_cycle_step < (EW_GREEN_DURATION + YELLOW_DURATION + NS_GREEN_DURATION):
                # 信号フェーズインデックス 2 を設定
                phase_index = 2

            # 4. フェーズ 3: 黄信号 (63秒 ～ 66秒)
            else: # サイクル終了まで (63秒 ～ 66秒)
                # 信号フェーズインデックス 3 を設定 (南北から東西への移行)
                phase_index = 3

            # すべての信号機に対して同じフェーズを設定
            for light_id in TRAFFIC_LIGHT_IDS:
                traci.trafficlight.setPhase(light_id, phase_index)
                
            # シミュレーションを1ステップ進める
            traci.simulationStep()
            step += 1
            
    except traci.exceptions.TraCIException as e:
        print(f"Traci Error: {e}")
        
    finally:
        traci.close()
        print("Simulation ended.")

if __name__ == "__main__":
    # このスクリプトを実行する前に:
    # 1. 4cross.net.xml の tlLogic typeを "actuated" に、programIDを "custom" に変更
    # 2. .sumocfg ファイルが正しく設定されていることを確認
    run_fixed_time_control()