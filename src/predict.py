import joblib

def make_prediction(sample):
    print("\n🔮 Making prediction...")

    model = joblib.load("models/model.pkl")

    prediction = model.predict([sample])

    if prediction[0] == 1:
        print("⚠️ ALERT: Machine Failure Predicted!")
    else:
        print("✅ Machine is Operating Normally")