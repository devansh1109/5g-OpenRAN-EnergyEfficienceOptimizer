import pandas as pd
import numpy as np
from optimize import RanOptimizer

def run_demo_scenarios():
    print("--- 5G NETWORK SCENARIO DEMO ---")
    optimizer = RanOptimizer()
    
    # 1. Get a "Template" User (Just pick row 0)
    # We will modify this user to create our scenarios
    template_user = optimizer.df.iloc[[0]].copy()
    
    # --- SCENARIO 1: THE "SPEED DEMON" (Perfect Conditions) ---
    # Low Congestion (0) + Strong Signal (-65 dBm)
    # logic: Low load = Low Power Cost. Strong Signal = Low Risk.
    # Expectation: Band 5 (Max Speed)
    print("\n\n📍 SCENARIO 1: Perfect Conditions (Low Load, Strong Signal)")
    user_speed = template_user.copy()
    user_speed['Signal Strength (dBm)'] = -65.0
    user_speed['Network Congestion Level'] = 0  # Low Load
    user_speed['Band'] = 0 # Currently on slow band
    
    # We cheat the class to pass our fake user
    run_custom_optimization(optimizer, user_speed, "User_Speed_Demon")

    # --- SCENARIO 2: THE "RURAL EDGE" (Coverage Rescue) ---
    # Medium Congestion + Weak Signal (-112 dBm)
    # logic: Band 5/4/3 will fail "Safety". Band 0/1 should win.
    # Expectation: Band 0 or 1 (Safety First)
    print("\n\n📍 SCENARIO 2: Rural Edge (Weak Signal)")
    user_edge = template_user.copy()
    user_edge['Signal Strength (dBm)'] = -112.0
    user_edge['Network Congestion Level'] = 1
    user_edge['Band'] = 3 # Currently on risky band
    
    run_custom_optimization(optimizer, user_edge, "User_Rural_Edge")

    # --- SCENARIO 3: THE "GREEN SAVER" (High Congestion) ---
    # High Congestion (2) + Decent Signal (-85 dBm)
    # logic: High Load = Expensive Power. Band 5 cost spikes to max.
    # Expectation: Band 3 or 2 (Balance of Speed vs Cost)
    print("\n\n📍 SCENARIO 3: City Center (High Congestion)")
    user_city = template_user.copy()
    user_city['Signal Strength (dBm)'] = -85.0
    user_city['Network Congestion Level'] = 2 # High Load (Expensive!)
    user_city['Band'] = 5 # Currently on expensive band
    
    run_custom_optimization(optimizer, user_city, "User_City_Crowd")

def run_custom_optimization(optimizer, state_df, user_name):
    # This acts like 'optimize_user' but takes a DataFrame directly
    current_speed, current_risk = optimizer.predict_outcome(state_df)
    
    # 1. Calc Current State
    congestion_map = {0: 0.3, 1: 0.6, 2: 1.0}
    current_cong = state_df['Network Congestion Level'].values[0]
    load_factor = congestion_map.get(current_cong, 0.5)
    
    max_power_specs = {0: 600, 1: 800, 2: 1000, 3: 1200, 4: 1800, 5: 2500}
    idle_ratio = 0.4
    current_band = int(state_df['Band'].values[0])
    max_watts = max_power_specs.get(current_band, 1000)
    current_power = max_watts * (idle_ratio + (1 - idle_ratio) * load_factor)
    
    print(f"--- Optimizing {user_name} ---")
    print(f"Current: Band {current_band} | Signal {state_df['Signal Strength (dBm)'].values[0]} dBm | Load {load_factor*100:.0f}% | Power {current_power:.0f} W")
    
    best_band = current_band
    best_score = -9999
    
    for band in range(6):
        sim_state = state_df.copy()
        sim_state['Band'] = band
        
        # Physics: Signal Penalty
        if band > 3: sim_state['Signal Strength (dBm)'] -= 5 
        else: sim_state['Signal Strength (dBm)'] += 2 
        
        pred_speed, pred_risk = optimizer.predict_outcome(sim_state)
        
        # Sim Load (Assume same as current environment)
        sim_max_watts = max_power_specs[band]
        pred_power = sim_max_watts * (idle_ratio + (1 - idle_ratio) * load_factor)

        # Efficiency Score
        score = (pred_speed / pred_power) * 100
        
        # Safety
        if pred_risk > 0.40: score = 0
        else: score = score * (1 - pred_risk)
        
        print(f"  > Band {band}: Speed={pred_speed:.0f} | Power={pred_power:.0f} W | Eff={score:.2f}")
        
        if score > best_score:
            best_score = score
            best_band = band
            
    print("-" * 30)
    if best_band != current_band:
        print(f"✅ RECOMMENDATION: HANDOVER to Band {best_band}")
    else:
        print(f"✅ RECOMMENDATION: STAY on Band {best_band}")

if __name__ == "__main__":
    run_demo_scenarios()