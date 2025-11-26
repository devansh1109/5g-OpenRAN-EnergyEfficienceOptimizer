import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import joblib # Added to load saved scalers
from sklearn.preprocessing import StandardScaler

# --- 1. Define Model Architectures (Must match training exactly) ---

class PredictiveNetwork(nn.Module): # The Planning Model (Speed)
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out

class AnomalyDetector(nn.Module): # The Health Model (Drops)
    def __init__(self, input_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.layer2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)
        self.layer3 = nn.Linear(128, 1) 
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout1(out)
        out = self.layer2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout2(out)
        out = self.layer3(out)
        return out

# --- 2. The Optimizer Engine ---

class RanOptimizer:
    def __init__(self):
        print("Initializing 5G RAN Optimizer...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_resources()
        
    def load_resources(self):
        # A. Load Data
        data_path = os.path.join('data', 'processed_network_data.csv')
        self.df = pd.read_csv(data_path)
        
        # B. Load Scalers
        # We load the exact scalers saved during training to ensure consistency
        try:
            self.scaler_plan_X = joblib.load('models/scaler_X_planning.pkl')
            self.scaler_plan_y = joblib.load('models/scaler_y_planning.pkl')
            self.scaler_anomaly = joblib.load('models/scaler_anomaly.pkl')
        except FileNotFoundError:
            print("WARNING: Saved scalers not found. Fitting new ones (might reduce accuracy).")
            # Fallback logic if files are missing
            self.feature_cols_plan = [c for c in self.df.columns if c not in ['Download Speed (Mbps)', 'Dropped Connection']]
            self.feature_cols_anomaly = [c for c in self.df.columns if c != 'Dropped Connection']
            
            self.scaler_plan_X = StandardScaler()
            self.scaler_plan_X.fit(self.df[self.feature_cols_plan])
            
            self.scaler_plan_y = StandardScaler() # Placeholder
            
            self.scaler_anomaly = StandardScaler()
            self.scaler_anomaly.fit(self.df[self.feature_cols_anomaly])

        # Define columns again to be safe
        self.feature_cols_plan = [c for c in self.df.columns if c not in ['Download Speed (Mbps)', 'Dropped Connection']]
        self.feature_cols_anomaly = [c for c in self.df.columns if c != 'Dropped Connection']

        # C. Load Models
        # FIX: Updated hidden_size to 128 to match training
        self.model_plan = PredictiveNetwork(len(self.feature_cols_plan), 128, 1).to(self.device)
        self.model_plan.load_state_dict(torch.load('models/network_planning_model.pth', map_location=self.device))
        self.model_plan.eval()
        
        self.model_anomaly = AnomalyDetector(len(self.feature_cols_anomaly)).to(self.device)
        self.model_anomaly.load_state_dict(torch.load('models/anomaly_detector_model.pth', map_location=self.device))
        self.model_anomaly.eval()
        
        print("Models and Scalers Loaded Successfully.")

    def predict_outcome(self, state_df):
        # 1. Predict Speed
        # CHANGE THIS LINE: Add .values
        x_plan = self.scaler_plan_X.transform(state_df[self.feature_cols_plan].values) 
        
        x_plan_t = torch.tensor(x_plan, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            pred_scaled = self.model_plan(x_plan_t).cpu().numpy()
            pred_speed = self.scaler_plan_y.inverse_transform(pred_scaled)[0][0]
            
        # 2. Predict Drop Probability
        # CHANGE THIS LINE: Add .values
        x_anom = self.scaler_anomaly.transform(state_df[self.feature_cols_anomaly].values)
        
        x_anom_t = torch.tensor(x_anom, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model_anomaly(x_anom_t)
            prob_drop = torch.sigmoid(logits).item()
            
        return pred_speed, prob_drop

    def optimize_user(self, user_idx):
        current_state = self.df.iloc[[user_idx]].copy()
        
        print(f"\n--- Optimizing User {user_idx} (Green 5G Dynamic Model) ---")
        current_speed, current_risk = self.predict_outcome(current_state)
        
        # --- NEW LOGIC: DYNAMIC LOAD CALCULATION ---
        # 1. Get Congestion (Load) from Data
        # Map: 0 (Low) -> 30% Load, 1 (Med) -> 60% Load, 2 (High) -> 100% Load
        congestion_map = {0: 0.3, 1: 0.6, 2: 1.0}
        current_cong = current_state['Network Congestion Level'].values[0]
        load_factor = congestion_map.get(current_cong, 0.5)

        # 2. Define Hardware Max Capacity (Scales with Band complexity)
        # Low bands (passive antennas) have lower max power than Massive MIMO (active antennas)
        # Values estimated relative to Figure 24 in White Paper
        max_power_specs = {
            0: 600,   # n28 (Low Capacity)
            1: 800,
            2: 1000,
            3: 1200,  # n78 (Mid Capacity)
            4: 1800,
            5: 2500   # n261 (High Capacity Massive MIMO)
        }
        
        # 3. Apply Huawei "Linear Power" Formula 
        # "Power consumption changes nearly in direct proportion with load levels"
        # "Deep dormancy reduces power by 60% at light load"  -> Idle Base = 0.4
        idle_ratio = 0.4
        current_band = current_state['Band'].values[0]
        max_watts = max_power_specs.get(current_band, 1000)
        
        current_power = max_watts * (idle_ratio + (1 - idle_ratio) * load_factor)
        
        print(f"Current State: Band={current_band} | Load={load_factor*100}% | Power={current_power:.1f} W")
        
        available_bands = range(6) 
        best_band = current_band
        best_score = -9999
        
        print("Simulating Handover Options:")
        
        for band in available_bands:
            sim_state = current_state.copy()
            sim_state['Band'] = band
            
            # Physics: Signal Penalty
            if band > 3: sim_state['Signal Strength (dBm)'] -= 5 
            else: sim_state['Signal Strength (dBm)'] += 2 
            
            # Predict Performance
            pred_speed, pred_risk = self.predict_outcome(sim_state)
            
            # --- ENERGY CALCULATION ---
            # We assume moving a user to a band adds a tiny bit of load, 
            # but generally, the band's power depends on its EXISTING congestion.
            # For simulation, we assume the destination band has 'Medium' load (0.6) average
            sim_load = 0.6 
            
            sim_max_watts = max_power_specs[band]
            pred_power = sim_max_watts * (idle_ratio + (1 - idle_ratio) * sim_load)

            # Efficiency Score (Mbps per Watt)
            # We multiply by 100 for readability
            score = (pred_speed / pred_power) * 100
            
            # Apply Safety Penalty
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
    optimizer = RanOptimizer()
    for _ in range(3):
        random_user = np.random.randint(0, 1000)
        optimizer.optimize_user(random_user)