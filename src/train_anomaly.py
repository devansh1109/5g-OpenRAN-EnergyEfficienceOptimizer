import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os

# --- 1. The "Reference" Architecture (Ported to PyTorch) ---
# We use the structure from the 'model.py' file you shared:
# Dense(256) -> Dropout(0.5) -> Dense(128) -> Dropout(0.3) -> Output
class AnomalyDetector(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 256)
        self.bn1 = nn.BatchNorm1d(256) # Added Batch Norm for speed
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5) # High dropout like in reference
        
        self.layer2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)
        
        self.layer3 = nn.Linear(128, 1) 
        # Note: We output raw scores (logits) for stability
        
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

# --- 2. Dataset Class ---
class NetworkDataset(Dataset):
    def __init__(self, X, y):
        self.inputs = torch.tensor(X, dtype=torch.float32)
        self.targets = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

# --- 3. Training Function ---
def train_anomaly_model():
    print("--- Starting Architecture-Improved Anomaly Training ---")
    
    # A. Load Data
    data_path = os.path.join('data', 'processed_network_data.csv')
    df = pd.read_csv(data_path)

    # B. Features & Target
    target_col = 'Dropped Connection'
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].values
    y = df[target_col].values

    # C. Handle Imbalance (Crucial Step)
    num_drops = np.sum(y == 1)
    num_stable = np.sum(y == 0)
    pos_weight_val = num_stable / num_drops if num_drops > 0 else 1.0
    print(f"Class Balance: {num_stable} Stable / {num_drops} Drops (Weight: {pos_weight_val:.2f})")

    # D. Split & Scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler for later use in optimization
    import joblib
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler_anomaly.pkl')

    # E. Loaders
    train_loader = DataLoader(NetworkDataset(X_train_scaled, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(NetworkDataset(X_test_scaled, y_test), batch_size=64, shuffle=False)

    # F. Model Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnomalyDetector(input_size=X_train.shape[1]).to(device)
    
    # We use BCEWithLogitsLoss because it is mathematically more stable than Sigmoid + BCELoss
    pos_weight_tensor = torch.tensor([pos_weight_val]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # G. Training Loop
    epochs = 20
    print(f"\nTraining for {epochs} epochs on {device}...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        # Metrics
        acc = accuracy_score(all_targets, all_preds)
        rec = recall_score(all_targets, all_preds, zero_division=0)
        prec = precision_score(all_targets, all_preds, zero_division=0)
        
        if (epoch+1) % 2 == 0:
            print(f"Epoch {epoch+1:02d} | Loss: {train_loss/len(train_loader):.4f} | Acc: {acc:.2f} | Recall: {rec:.2f} | Precision: {prec:.2f}")

    # H. Final Report
    print("\n--- Final Results ---")
    cm = confusion_matrix(all_targets, all_preds)
    print("Confusion Matrix:")
    print(cm)
    print(f"Type I Errors (False Alarms): {cm[0][1]}")
    print(f"Type II Errors (Missed Drops): {cm[1][0]}")

    torch.save(model.state_dict(), 'models/anomaly_detector_model.pth')
    print("Model saved to models/anomaly_detector_model.pth")

if __name__ == "__main__":
    train_anomaly_model()