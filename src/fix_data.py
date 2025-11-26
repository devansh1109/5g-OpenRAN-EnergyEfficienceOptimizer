import pandas as pd
import numpy as np
import os

def inject_physics_logic():
    # 1. Load the existing processed data
    data_path = os.path.join('data', 'processed_network_data.csv')
    if not os.path.exists(data_path):
        print("Error: processed_network_data.csv not found!")
        return
        
    df = pd.read_csv(data_path)
    print(f"Original Data Loaded. Shape: {df.shape}")
    
    # 2. Define 'Physics' Logic
    # We want Drops to happen when the network is BAD.
    
    # Condition A: Signal is too weak (e.g., worse than -110 dBm)
    # Note: In your preprocessed data, check if Signal is scaled. 
    # If it's raw (e.g., -108.6), we use raw thresholds.
    weak_signal = df['Signal Strength (dBm)'] < -105
    
    # Condition B: High Latency/Jitter (Lag)
    bad_latency = df['Latency (ms)'] > 60
    bad_jitter = df['Jitter (ms)'] > 10
    
    # Condition C: Congestion is High (Mapped to '2')
    high_congestion = df['Network Congestion Level'] == 2

    # 3. Apply Logic to create the Ground Truth
    # A connection drops if: (Weak Signal) OR (Bad Jitter AND High Congestion)
    # We also add 5% randomness so it's not "too" perfect (AI needs a challenge)
    
    realistic_drops = weak_signal | (bad_latency & high_congestion) | bad_jitter
    
    # Convert boolean to 0 or 1
    df['Dropped Connection'] = realistic_drops.astype(int)
    
    # 4. Flip a few bits randomly (Noise) to simulate real-world chaos
    # We select 5% of rows and flip their Drop status
    noise_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
    df.loc[noise_indices, 'Dropped Connection'] = 1 - df.loc[noise_indices, 'Dropped Connection']

    # 5. Check the new balance
    num_drops = df['Dropped Connection'].sum()
    print(f"New 'Physics-Based' Data Balance:")
    print(f"Stable: {len(df) - num_drops}")
    print(f"Drops:  {num_drops}")
    print(f"Drop Rate: {num_drops / len(df) * 100:.1f}%")

    # 6. Save
    df.to_csv(data_path, index=False)
    print("SUCCESS: Data overwritten with realistic physics logic.")

if __name__ == "__main__":
    inject_physics_logic()