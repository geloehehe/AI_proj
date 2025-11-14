"""
Machine Learning-Based Anomaly Detector for Stock Requests
Uses Isolation Forest (unsupervised ML) for real ML anomaly detection.
Loads data from Django database or CSV.
Uses OOP design with classes for data learning and anomaly detection.
"""

import csv
import os
import sys
from typing import List, Dict, Tuple
from dataclasses import dataclass, field
import numpy as np
from sklearn.ensemble import IsolationForest

# Django setup (if running standalone outside Django)
try:
    import django
    from django.conf import settings
except ImportError:
    django = None
    settings = None


@dataclass
class StockRequestData:
    """Represents a single stock request record."""
    item_name: str
    available_stock: int
    requested_quantity: int
    approved: int


class StockRequestAnalyzer:
    """
    Learns from historical stock request data and computes statistics.
    Stores all requests and provides statistical analysis per item.
    """

    def __init__(self):
        self.requests: List[StockRequestData] = []

    def add_request(self, request: StockRequestData) -> None:
        """Add a single request to the learning dataset."""
        self.requests.append(request)

    def load_from_csv(self, csv_path: str) -> None:
        """Load predefined data from CSV file for training."""
        if not os.path.exists(csv_path):
            print(f"⚠️  CSV file not found at {csv_path}")
            return

        try:
            with open(csv_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    request = StockRequestData(
                        item_name=row['item_name'].strip(),
                        available_stock=int(row['available_stock']),
                        requested_quantity=int(row['requested_quantity']),
                        approved=int(row['approved'])
                    )
                    self.add_request(request)
            print(f"✅ Loaded {len(self.requests)} stock requests from CSV.")
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")

    def load_from_queryset(self, iterable, *,
                           item_field: str = 'item_name',
                           available_field: str = 'available_stock',
                           requested_field: str = 'requested_quantity',
                           approved_field: str = 'approved') -> None:
        """
        Load predefined data from an iterable (e.g., Django QuerySet) for training.

        The iterable may yield model instances or dict-like objects. Field names can
        be customized via keyword args. This makes it easy to call with a Django
        queryset like `MyModel.objects.all()`.

        Example (Django):
            from myapp.models import StockRequestModel
            analyzer.load_from_queryset(StockRequestModel.objects.all(),
                                       item_field='item__name',
                                       available_field='available_stock',
                                       requested_field='quantity',
                                       approved_field='approved')
        """
        added = 0
        for obj in iterable:
            try:
                # support dict-like objects
                if isinstance(obj, dict):
                    item_name = obj.get(item_field)
                    available = int(obj.get(available_field))
                    requested = int(obj.get(requested_field))
                    approved = int(obj.get(approved_field))
                else:
                    # support dotted attribute names like 'item__name'
                    def _get_attr(o, field):
                        if '__' in field:
                            parts = field.split('__')
                            val = o
                            for p in parts:
                                val = getattr(val, p)
                            return val
                        return getattr(o, field)

                    item_name = _get_attr(obj, item_field)
                    available = int(_get_attr(obj, available_field))
                    requested = int(_get_attr(obj, requested_field))
                    approved = int(_get_attr(obj, approved_field))

                request = StockRequestData(
                    item_name=str(item_name).strip(),
                    available_stock=available,
                    requested_quantity=requested,
                    approved=approved
                )
                self.add_request(request)
                added += 1
            except Exception:
                # skip malformed rows but continue loading
                continue

        print(f"✅ Loaded {added} stock requests from iterable (queryset/dict list).")

    def load_from_django_db(self, model_class=None, queryset=None) -> None:
        """
        Load stock request data from Django database.
        
        Args:
            model_class: Django model class (e.g., StockRequest from inventory.models)
            queryset: Pre-filtered QuerySet. If None, loads all from model_class.
        
        Example:
            from inventory.models import StockRequest
            analyzer.load_from_django_db(model_class=StockRequest)
            # or with filter:
            analyzer.load_from_django_db(queryset=StockRequest.objects.filter(status="Approved"))
        """
        if queryset is None:
            if model_class is None:
                print("❌ Must provide either model_class or queryset")
                return
            queryset = model_class.objects.all()

        # Convert QuerySet to list of dicts for easier processing
        added = 0
        for obj in queryset:
            try:
                # Map Django model fields
                request = StockRequestData(
                    item_name=str(obj.item_name).strip(),
                    available_stock=int(obj.available_stock),
                    requested_quantity=int(obj.requested_quantity),
                    approved=1 if obj.status == "Approved" else 0
                )
                self.add_request(request)
                added += 1
            except Exception as e:
                # Skip malformed records
                continue

        print(f"✅ Loaded {added} stock requests from Django database.")


class IsolationForestAnomalyDetector:
    """
    Machine Learning-based anomaly detector using Isolation Forest.
    Isolation Forest is an unsupervised ML algorithm that detects anomalies
    by isolating outliers in the feature space.
    
    Features used: [available_stock, requested_quantity, ratio]
    where ratio = requested_quantity / available_stock
    
    This is true ML that learns complex patterns beyond simple statistical rules.
    """

    def __init__(self, contamination: float = 0.1):
        """
        Initialize the ML detector.
        
        Args:
            contamination: Expected proportion of anomalies in the dataset (0.0-1.0).
                          Default 0.1 = expect ~10% anomalies. Adjust based on your data.
        """
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.is_trained = False
        self.feature_scaler_mean = None
        self.feature_scaler_std = None
        self.anomalies: List[Dict] = []

    def _extract_features(self, requests: List[StockRequestData]) -> np.ndarray:
        """
        Extract numerical features from requests for ML model.
        Returns array of shape (n_samples, 3) with features:
        [available_stock, requested_quantity, request_ratio]
        """
        features = []
        for req in requests:
            ratio = req.requested_quantity / max(req.available_stock, 1)  # avoid division by zero
            features.append([
                req.available_stock,
                req.requested_quantity,
                ratio
            ])
        return np.array(features, dtype=float)

    def train(self, requests: List[StockRequestData]) -> None:
        """
        Train the Isolation Forest model on historical request data.
        Must call this before calling detect_anomaly().
        """
        if len(requests) < 2:
            print("⚠️  Need at least 2 samples to train. Skipping ML training.")
            return

        features = self._extract_features(requests)
        self.model.fit(features)
        self.is_trained = True
        print(f"✅ Trained Isolation Forest on {len(requests)} samples.")

    def detect_anomaly(self, request: StockRequestData) -> Dict:
        """
        Detect if a single request is anomalous using the trained ML model.
        Returns dict with anomaly status, score, and explanation.
        
        ML prediction: -1 = anomaly, 1 = normal
        Anomaly score: ranges from ~0 (deep anomaly) to ~1 (normal)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        features = self._extract_features([request]).reshape(1, -1)
        prediction = self.model.predict(features)[0]
        anomaly_score = self.model.score_samples(features)[0]

        # Normalize score to 0-1 range (lower = more anomalous)
        normalized_score = 1.0 / (1.0 + np.exp(-anomaly_score))

        is_anomaly = prediction == -1

        result = {
            'request': request,
            'is_anomaly': is_anomaly,
            'ml_prediction': prediction,
            'anomaly_score': anomaly_score,
            'normalized_score': normalized_score,
            'confidence': 1.0 - normalized_score if is_anomaly else normalized_score,
            'method': 'Isolation Forest (ML)'
        }

        if is_anomaly:
            self.anomalies.append(result)

        return result

    def detect_anomalies_batch(self, requests: List[StockRequestData]) -> List[Dict]:
        """Detect anomalies for a batch of requests."""
        results = []
        for request in requests:
            result = self.detect_anomaly(request)
            results.append(result)
        return results

    def print_anomaly_report(self, results: List[Dict] = None) -> None:
        """Print formatted ML anomaly detection report."""
        if results is None:
            results = self.anomalies

        print("\n" + "=" * 80)
        print("ISOLATION FOREST ML ANOMALY DETECTION REPORT")
        print("=" * 80)

        if not results:
            print("✅ No anomalies detected by ML model!")
            return

        anomaly_count = sum(1 for r in results if r['is_anomaly'])
        print(f"\n🤖 Total Anomalies Found: {anomaly_count} / {len(results)}")

        print("\n" + "-" * 80)
        for idx, result in enumerate(results, 1):
            if result['is_anomaly']:
                req = result['request']
                print(f"\n🤖 ML ANOMALY #{idx}")
                print(f"   Item: {req.item_name}")
                print(f"   Available Stock: {req.available_stock}")
                print(f"   Requested: {req.requested_quantity}")
                print(f"   Request Ratio: {req.requested_quantity / max(req.available_stock, 1):.2f}")
                print(f"   Anomaly Score: {result['anomaly_score']:.3f}")
                print(f"   Confidence: {result['confidence']:.0%}")
                print(f"   Detection Method: {result['method']}")

        print("\n" + "=" * 80)


class PerItemAnomalyDetector:
    """
    Trains a separate Isolation Forest model for EACH product.
    Better for small datasets — each item learns its own normal behavior independently.
    
    Example: 
    - Shampoo requests: 150, 201 → learns normal is ~150-200
    - Soap requests: 480, 600 → learns normal is ~480-600
    - Each model only looks at ONE product's data
    """

    def __init__(self, contamination: float = 0.1):
        """
        Initialize per-item detector.
        
        Args:
            contamination: Expected % of anomalies per item (0.0-1.0)
        """
        self.contamination = contamination
        self.models: Dict[str, IsolationForest] = {}  # one model per item
        self.scalers: Dict[str, object] = {}  # one scaler per item
        self.is_trained = False
        self.anomalies: List[Dict] = []

    def train(self, requests: List[StockRequestData]) -> None:
        """
        Train a separate Isolation Forest for each item.
        """
        # Group requests by item
        items_requests: Dict[str, List[StockRequestData]] = {}
        for req in requests:
            if req.item_name not in items_requests:
                items_requests[req.item_name] = []
            items_requests[req.item_name].append(req)

        # Train one model per item
        for item_name, item_reqs in items_requests.items():
            if len(item_reqs) < 2:
                print(f"⚠️  Item '{item_name}' has < 2 samples. Skipping.")
                continue

            # Extract features for this item only
            features = self._extract_features(item_reqs)

            # Scale features
            try:
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                features = scaler.fit_transform(features)
                self.scalers[item_name] = scaler
            except Exception:
                self.scalers[item_name] = None

            # Train model
            model = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )
            model.fit(features)
            self.models[item_name] = model

        self.is_trained = True
        print(f"✅ Trained per-item Isolation Forest for {len(self.models)} items.")
        for item_name in sorted(self.models.keys()):
            count = len(items_requests[item_name])
            print(f"   • {item_name}: {count} samples")

    def _extract_features(self, requests: List[StockRequestData]) -> np.ndarray:
        """Extract features: [available_stock, requested_quantity, ratio]"""
        features = []
        for req in requests:
            ratio = req.requested_quantity / max(req.available_stock, 1)
            features.append([req.available_stock, req.requested_quantity, ratio])
        return np.array(features, dtype=float)

    def detect_anomaly(self, request: StockRequestData) -> Dict:
        """
        Detect if a request is anomalous using the item-specific model.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        item_name = request.item_name

        # If no model for this item, can't detect
        if item_name not in self.models:
            return {
                'request': request,
                'is_anomaly': False,
                'ml_prediction': 1,
                'anomaly_score': None,
                'normalized_score': None,
                'confidence': 0.0,
                'method': f'Per-item: no model for "{item_name}"'
            }

        model = self.models[item_name]
        scaler = self.scalers.get(item_name)

        # Extract and scale features
        features = self._extract_features([request]).reshape(1, -1)
        if scaler is not None:
            features = scaler.transform(features)

        # Predict
        prediction = model.predict(features)[0]
        anomaly_score = model.score_samples(features)[0]

        # Normalize score
        normalized_score = 1.0 / (1.0 + np.exp(-anomaly_score))
        is_anomaly = prediction == -1

        result = {
            'request': request,
            'is_anomaly': is_anomaly,
            'ml_prediction': prediction,
            'anomaly_score': anomaly_score,
            'normalized_score': normalized_score,
            'confidence': 1.0 - normalized_score if is_anomaly else normalized_score,
            'method': f'Per-item Isolation Forest ({item_name})'
        }

        if is_anomaly:
            self.anomalies.append(result)

        return result

    def detect_anomalies_batch(self, requests: List[StockRequestData]) -> List[Dict]:
        """Detect anomalies for a batch of requests."""
        results = []
        for request in requests:
            result = self.detect_anomaly(request)
            results.append(result)
        return results

    def print_anomaly_report(self, results: List[Dict] = None) -> None:
        """Print formatted per-item ML anomaly detection report."""
        if results is None:
            results = self.anomalies

        print("\n" + "=" * 80)
        print("PER-ITEM ISOLATION FOREST ANOMALY DETECTION REPORT")
        print("=" * 80)

        if not results:
            print("✅ No anomalies detected!")
            return

        anomaly_count = sum(1 for r in results if r['is_anomaly'])
        print(f"\n🤖 Total Anomalies Found: {anomaly_count} / {len(results)}")

        print("\n" + "-" * 80)
        for idx, result in enumerate(results, 1):
            if result['is_anomaly']:
                req = result['request']
                print(f"\n🤖 PER-ITEM ANOMALY #{idx}")
                print(f"   Item: {req.item_name}")
                print(f"   Available Stock: {req.available_stock}")
                print(f"   Requested: {req.requested_quantity}")
                print(f"   Request Ratio: {req.requested_quantity / max(req.available_stock, 1):.2f}")
                if result['anomaly_score'] is not None:
                    print(f"   Anomaly Score: {result['anomaly_score']:.3f}")
                print(f"   Confidence: {result['confidence']:.0%}")
                print(f"   Detection Method: {result['method']}")

        print("\n" + "=" * 80)


# ============================================================================
# DEMO / TESTING
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STOCK REQUEST ANOMALY DETECTOR - LOADING FROM DATABASE")
    print("=" * 80)

    # Setup Django if running as standalone script
    if django is not None:
        import os
        # Add myproject to path so imports work
        base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if base_path not in sys.path:
            sys.path.insert(0, base_path)
        
        os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'myproject.settings')
        
        if not settings.configured:
            django.setup()

    # Import Django model
    try:
        from inventory.models import StockRequest
    except ImportError as e:
        print(f"❌ Could not import StockRequest model: {e}")
        print("   Make sure Django is configured and you're running from the correct directory.")
        sys.exit(1)

    # Initialize analyzer
    analyzer = StockRequestAnalyzer()

    # Load data from database
    print("\n📊 Loading stock requests from database...")
    
    try:
        analyzer.load_from_django_db(model_class=StockRequest)
    except Exception as e:
        print(f"❌ Error loading from database: {e}")
        print("⚠️  Falling back to CSV.")
        csv_path = r"c:\Users\user\OneDrive\Desktop\AIP\myproject\data\stock_requests.csv"
        analyzer.load_from_csv(csv_path)

    if len(analyzer.requests) == 0:
        print("⚠️  No stock requests found. Exiting.")
        sys.exit(1)

    print(f"✅ Loaded {len(analyzer.requests)} total requests to analyze.")

    # ========================================================================
    # PER-ITEM MACHINE LEARNING ANOMALY DETECTION
    # ========================================================================
    print("\n" + "=" * 80)
    print("PER-ITEM MACHINE LEARNING ANOMALY DETECTION")
    print("=" * 80)

    # Create and train per-item ML detector
    ml_detector = PerItemAnomalyDetector(contamination=0.1)
    print("\n🤖 Training per-item Isolation Forest models on historical data...")
    ml_detector.train(analyzer.requests)

    # Detect anomalies using per-item ML
    print("\n🔍 Detecting anomalies using per-item ML models...")
    ml_results = ml_detector.detect_anomalies_batch(analyzer.requests)
    ml_detector.print_anomaly_report(ml_results)

    print("\n✅ Analysis complete!")
