import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib  # To save the scaler
import os

# --- 1. The Model Architecture ---
class PredictiveNetwork(nn.Module):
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

# --- 2. Custom Dataset ---
class NetworkDataset(Dataset):
    def __init__(self, X, y):
        self.inputs = torch.tensor(X, dtype=torch.float32)
        self.targets = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

# --- 3. Main Training Pipeline ---
def train_model():
    print("--- Starting Optimised Network Planning Training ---")
    
    data_path = os.path.join('data', 'processed_network_data.csv')
    if not os.path.exists(data_path):
        print("Error: processed_network_data.csv not found.")
        return

    df = pd.read_csv(data_path)

    # A. Setup Targets and Features
    target_col = 'Download Speed (Mbps)'
    drop_cols = [target_col, 'Dropped Connection']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols].values
    y = df[target_col].values.reshape(-1, 1) # Reshape for scaler

    print(f"Features: {len(feature_cols)} | Target: {target_col}")

    # B. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # C. Scale BOTH Features AND Target (The Fix!)
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    # Save scalers for the Optimizer later
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler_X, 'models/scaler_X_planning.pkl')
    joblib.dump(scaler_y, 'models/scaler_y_planning.pkl')

    # D. Data Loaders
    train_loader = DataLoader(NetworkDataset(X_train_scaled, y_train_scaled), batch_size=32, shuffle=True)
    test_loader = DataLoader(NetworkDataset(X_test_scaled, y_test_scaled), batch_size=32, shuffle=False)

    # E. Initialize Model (Increased Hidden Size)
    input_size = X_train.shape[1]
    hidden_size = 128 
    model = PredictiveNetwork(input_size, hidden_size, 1)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # F. Training
    epochs = 30
    print(f"\nTraining for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Validation with Real-World Metrics
        model.eval()
        val_loss = 0.0
        total_mae = 0.0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                # Calculate "Real World" Error (MAE in Mbps)
                # We un-scale the predictions to get actual Mbps
                real_preds = scaler_y.inverse_transform(outputs.numpy())
                real_targets = scaler_y.inverse_transform(targets.numpy())
                mae = np.mean(np.abs(real_preds - real_targets))
                total_mae += mae

        avg_val_mae = total_mae / len(test_loader)
        
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Scaled Loss: {running_loss/len(train_loader):.4f} | Real Error (MAE): {avg_val_mae:.2f} Mbps")

    # G. Save Model
    torch.save(model.state_dict(), 'models/network_planning_model.pth')
    print("\nSUCCESS: Optimized Model saved.")

if __name__ == "__main__":
    train_model()