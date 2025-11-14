import pandas as pd
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self, sensitivity=0.05):
        """
        sensitivity: float
            Lower = stricter (fewer anomalies)
            Higher = more sensitive (more anomalies)
            Example: 0.05 = normal, 0.1 = more sensitive
        """
        self.model = None
        self.sensitivity = sensitivity

    def train(self, data_path):
        """Train Isolation Forest model from CSV dataset."""
        df = pd.read_csv(data_path)
        X = df[['available_stock', 'requested_quantity']]

        # Auto contamination adjusts itself based on data distribution
        self.model = IsolationForest(contamination='auto', random_state=42)
        self.model.fit(X)

        print(f"[AI TRAINED] Model trained on {len(df)} samples.")

    def is_anomalous(self, available, requested):
        """Return True if the request is considered anomalous."""
        if not self.model:
            raise ValueError("Model not trained yet.")

        X_new = [[available, requested]]

        # decision_function gives a continuous anomaly score
        score = self.model.decision_function(X_new)[0]  # higher = more normal, lower = more abnormal

        # Flag as anomaly if score below sensitivity threshold
        is_anomaly = score < -self.sensitivity

        print(f"[DEBUG] Available={available}, Requested={requested}, Score={score:.4f}, Anomaly={is_anomaly}")
        return is_anomaly
