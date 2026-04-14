from src.data_loader import load_data
from src.preprocess import preprocess
from src.model import get_model
from src.train import train_model
from src.predict import make_prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Step 1: Create dataset (simulation)
def create_dataset():
    print("📡 Creating simulated IoT dataset...")

    np.random.seed(42)

    data = pd.DataFrame({
        "temperature": np.random.normal(70, 10, 1000),
        "vibration": np.random.normal(3, 1, 1000),
        "current": np.random.normal(10, 2, 1000),
    })

    data["failure"] = (
        (data["temperature"] > 85) |
        (data["vibration"] > 5) |
        (data["current"] > 15)
    ).astype(int)

    os.makedirs("data", exist_ok=True)
    data.to_csv("data/sensor_data.csv", index=False)

    print("✅ Dataset created!\n")

create_dataset()

# Step 2: Load Data
df = load_data("data/sensor_data.csv")

# Step 3: Preprocess
df = preprocess(df)

# Step 4: Model
model = get_model()

# Step 5: Train
model, X_test, y_test, y_pred = train_model(df, model)

# Step 6: Prediction
sample_input = [90, 6, 16]
make_prediction(sample_input)

# Step 7: Visualization
print("\n📈 Generating graphs...")

os.makedirs("images", exist_ok=True)

plt.figure(figsize=(10,5))
plt.plot(df['temperature'], label='Temperature')
plt.plot(df['vibration'], label='Vibration')
plt.plot(df['current'], label='Current')

plt.title("IoT Sensor Data Trends")
plt.xlabel("Samples")
plt.ylabel("Values")
plt.legend()
plt.grid()

plt.savefig("images/sensor_graph.png")
plt.show()

print("📸 Graph saved in images/")