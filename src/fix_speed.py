import pandas as pd
import numpy as np
import os

def inject_speed_physics():
    data_path = os.path.join('data', 'processed_network_data.csv')
    if not os.path.exists(data_path):
        print("Error: processed_network_data.csv not found!")
        return
        
    df = pd.read_csv(data_path)
    print(f"Original Data Loaded. Shape: {df.shape}")
    
    # --- LOGIC: Calculate Realistic Speed ---
    # Base Speed depends on the Band (0-5)
    # Higher Band ID (e.g. 5) = Higher Frequency = Faster Base Speed
    # We'll map Bands 0-5 to a range of 100 Mbps to 800 Mbps
    base_speed = 100 + (df['Band'] * 120) 
    
    # Factor 1: Signal Strength Penalty
    # Signal usually ranges -60 (Good) to -120 (Bad).
    # We calculate how far the signal is from "Perfect" (-60)
    # Example: If signal is -100, gap is 40. We lose 5 Mbps per dB.
    signal_penalty = (df['Signal Strength (dBm)'] + 60).abs() * 5
    signal_penalty = signal_penalty.clip(lower=0) # No negative penalty
    
    # Factor 2: Congestion Penalty
    # Congestion 0 (Low) -> 1.0x speed
    # Congestion 1 (Med) -> 0.7x speed
    # Congestion 2 (High) -> 0.4x speed
    congestion_factor = 1.0 - (df['Network Congestion Level'] * 0.3)
    
    # Factor 3: Random Noise (Variance)
    # Real networks aren't perfect equations. Add +/- 10% randomness.
    noise = np.random.normal(1.0, 0.1, size=len(df))
    
    # --- FINAL FORMULA ---
    # Speed = (Base - Penalty) * Congestion * Noise
    calculated_speed = (base_speed - signal_penalty) * congestion_factor * noise
    
    # Clip speeds so they don't go below 10 Mbps or above 2000 Mbps
    calculated_speed = calculated_speed.clip(lower=10, upper=2000)
    
    df['Download Speed (Mbps)'] = calculated_speed
    
    # Save
    df.to_csv(data_path, index=False)
    print("SUCCESS: Data overwritten with realistic SPEED physics.")
    print(df[['Band', 'Signal Strength (dBm)', 'Network Congestion Level', 'Download Speed (Mbps)']].head())

if __name__ == "__main__":
    inject_speed_physics()