import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

# 1. Setup Paths
# We use os.path to make sure this works on both Windows and Mac
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'network_logs.csv')
OUTPUT_PATH = os.path.join(BASE_DIR, 'data', 'processed_network_data.csv')

def load_and_clean_data():
    print(f"Loading data from: {DATA_PATH}")
    
    # Check if file exists
    if not os.path.exists(DATA_PATH):
        print("ERROR: network_logs.csv not found! Please make sure it is in the 'data' folder.")
        return

    df = pd.read_csv(DATA_PATH)
    
    # 2. Drop columns we likely don't need for the AI prediction
    # 'Timestamp' is tricky, let's drop it for now to keep it simple. 
    # 'Location' is usually too specific for a general model unless we have GPS coords.
    cols_to_drop = ['Timestamp', 'Location', 'Device Model'] 
    df = df.drop(columns=cols_to_drop)

    # 3. Manual Mapping (Ordinal Data)
    # We map these manually because the order matters (High > Medium > Low)
    congestion_map = {'Low': 0, 'Medium': 1, 'High': 2}
    df['Network Congestion Level'] = df['Network Congestion Level'].map(congestion_map)

    # Map Booleans to 0 and 1
    # VoNR Enabled and Dropped Connection are True/False
    df['VoNR Enabled'] = df['VoNR Enabled'].astype(int)
    df['Dropped Connection'] = df['Dropped Connection'].astype(int)

    # 4. Label Encoding (Categorical Data)
    # For things like 'Carrier' or 'Band', the order doesn't matter, but we need numbers.
    le = LabelEncoder()
    
    categorical_cols = ['Network Type', 'Carrier', 'Band']
    
    for col in categorical_cols:
        # We handle "unknown" or missing values just in case
        df[col] = df[col].astype(str) 
        df[col] = le.fit_transform(df[col])
        print(f"Encoded {col}...")

    # 5. Handle Missing Data
    # If any row has empty numbers, we fill them with the column mean (average)
    df = df.fillna(df.mean())

    # 6. Save Processed Data
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"SUCCESS: Processed data saved to {OUTPUT_PATH}")
    print(f"Data Shape: {df.shape}")
    print(df.head())

if __name__ == "__main__":
    load_and_clean_data()