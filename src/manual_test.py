import pandas as pd
import numpy as np
import sys
import os

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.optimize import RanOptimizer

def run_manual_test():
    print("--- ⏳ Loading AI Models... ---")
    optimizer = RanOptimizer()
    print("\n" + "="*50)
    print(" 📡  5G AI HANDOVER SIMULATOR (Interactive Mode)")
    print("="*50)
    print("Type values to test the AI's decision logic.")
    print("Press Ctrl+C to exit at any time.\n")

    while True:
        try:
            print("\n--- NEW SCENARIO ---")
            
            # 1. Get User Inputs
            try:
                band_input = input("1. Current Band (0-5) [default: 0]: ")
                band = int(band_input) if band_input else 0
                
                sig_input = input("2. Signal Strength (e.g. -80, -110) [default: -90]: ")
                signal = float(sig_input) if sig_input else -90.0
                
                cong_input = input("3. Congestion Level (0=Low, 1=Med, 2=High) [default: 0]: ")
                congestion = int(cong_input) if cong_input else 0
                
                dem_input = input("4. User Demand Cap (Mbps) [Enter for Unlimited]: ")
                demand = float(dem_input) if dem_input else None
                
            except ValueError:
                print("❌ Invalid input! Please enter numbers only.")
                continue

            # 2. Setup the State
            dummy_state = pd.DataFrame([{
                'Signal Strength (dBm)': signal,
                'Latency (ms)': 12.0,       # Average
                'Jitter (ms)': 3.0,         # Average
                'Band': band,
                'Network Congestion Level': congestion,
                'Network Type': 0,          
                'Carrier': 0,               
                'Device Model': 0,          
                # --- FIXED: Added Download Speed Placeholder ---
                'Download Speed (Mbps)': 100.0, # Dummy value to satisfy the Scaler
                'Upload Speed (Mbps)': 40.0,
                'Battery Level (%)': 80,
                'Temperature (°C)': 32.0,
                'Connected Duration (min)': 15,
                'Handover Count': 1,
                'Data Usage (MB)': 100.0,
                'Video Streaming Quality': 3,
                'VoNR Enabled': 1,
                'Ping to Google (ms)': 25.0,
                'Dropped Connection': 0 # Placeholder if needed
            }])
            
            # 3. Calculate Logic
            print(f"\n📊 ANALYSIS: Band {band} | Signal {signal} dBm | Congestion {congestion}")
            print("-" * 65)
            print(f"{'OPTION':<10} | {'SPEED (Pred)':<12} | {'RISK':<8} | {'POWER':<8} | {'SCORE':<8}")
            print("-" * 65)

            # Hardware Specs
            max_power_specs = {0: 600, 1: 800, 2: 1000, 3: 1200, 4: 1800, 5: 2500}
            congestion_map = {0: 0.3, 1: 0.6, 2: 1.0}
            load_factor = congestion_map.get(congestion, 0.5)
            idle_ratio = 0.4

            best_band = band
            best_score = -9999
            
            # 4. Simulate All Bands
            for test_band in range(6):
                sim_state = dummy_state.copy()
                sim_state['Band'] = test_band
                
                # Physics: Signal Penalty logic
                sim_signal = signal
                if test_band > 3 and band <= 3: sim_signal -= 5 
                elif test_band <= 3 and band > 3: sim_signal += 2
                sim_state['Signal Strength (dBm)'] = sim_signal
                
                # Predict Outcome (Speed & Risk)
                pred_speed, pred_risk = optimizer.predict_outcome(sim_state)
                
                # Apply Demand Cap
                useful_speed = pred_speed
                if demand:
                    useful_speed = min(pred_speed, demand)

                # Power Calc
                sim_max_watts = max_power_specs[test_band]
                pred_power = sim_max_watts * (idle_ratio + (1 - idle_ratio) * 0.6)

                # Score Calculation
                score = (useful_speed / pred_power) * 100
                
                # Safety Veto
                note = ""
                if pred_risk > 0.40: 
                    score = 0.0
                    note = "⛔ UNSAFE"
                else: 
                    score = score * (1 - pred_risk)
                    if test_band == band: note = "⬅ CURRENT"
                
                print(f"Band {test_band:<5} | {pred_speed:>4.0f} Mbps    | {pred_risk:>4.0%}   | {pred_power:>4.0f} W  | {score:>6.2f} {note}")
                
                if score > best_score:
                    best_score = score
                    best_band = test_band

            print("-" * 65)
            if best_band != band:
                print(f"✅ RECOMMENDATION: HANDOVER to Band {best_band}")
            else:
                print(f"✅ RECOMMENDATION: STAY on Band {best_band}")
            print("=" * 65)

        except KeyboardInterrupt:
            print("\n\nExiting Simulation. Goodbye!")
            break

if __name__ == "__main__":
    run_manual_test()