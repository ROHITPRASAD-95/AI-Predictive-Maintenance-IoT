from sklearn.ensemble import RandomForestClassifier

def get_model():
    print("\n🤖 Initializing Model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    print("✅ Model ready!\n")
    return model