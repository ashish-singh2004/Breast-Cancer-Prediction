from ml_pipeline import train_and_save_model


if __name__ == "__main__":
    artifacts = train_and_save_model()
    print(f"Dataset rows: {artifacts.rows}")
    print(f"Accuracy: {artifacts.accuracy:.2%}")
    print("Classification report:")
    print(artifacts.report)
    print("Saved model to model.joblib")
