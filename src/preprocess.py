def preprocess(df):
    print("\n🧹 Preprocessing data...")
    
    # Remove missing values
    df = df.dropna()

    print("✅ Data cleaned successfully!")
    print("Shape after cleaning:", df.shape)

    return df