from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from .ai_detector import AnomalyDetector
from .models import StockRequest
from .AI.statistical_anomaly_detector import (
    StockRequestAnalyzer,
    PerItemAnomalyDetector,
    StockRequestData
)

# Initialize the anomaly detector (once)
detector = AnomalyDetector()
detector.train("data/stock_requests.csv")

def request_stock(request):
    if request.method == "POST":
        item_name = request.POST.get("item_name")
        requested_quantity = int(request.POST.get("requested_quantity"))
        available_stock = 200

        is_anomaly = detector.is_anomalous(available_stock, requested_quantity)
        status = "Pending Manager Approval" if is_anomaly else "Approved"

        StockRequest.objects.create(
            item_name=item_name,
            requested_quantity=requested_quantity,
            available_stock=available_stock,
            status=status
        )

        return JsonResponse({"status": status})

    # For GET requests (when you open the page in a browser)
    return render(request, "inventory/request_stock.html")


@require_http_methods(["GET"])
def anomaly_detection_report(request):
    """
    View that displays anomaly detection results.
    Shows all stock requests with anomalies highlighted.
    """
    try:
        # Load data from database
        analyzer = StockRequestAnalyzer()
        analyzer.load_from_django_db(model_class=StockRequest)

        if len(analyzer.requests) == 0:
            context = {
                'total_requests': 0,
                'anomalies': [],
                'error': 'No stock requests found in database'
            }
            return render(request, 'inventory/anomaly_report.html', context)

        # Train per-item ML detector
        ml_detector = PerItemAnomalyDetector(contamination=0.1)
        ml_detector.train(analyzer.requests)

        # Detect anomalies
        results = ml_detector.detect_anomalies_batch(analyzer.requests)

        # Format results for template
        all_requests = []
        anomalies = []

        for idx, result in enumerate(results, 1):
            req = result['request']
            formatted_result = {
                'id': idx,
                'item_name': req.item_name,
                'available_stock': req.available_stock,
                'requested_quantity': req.requested_quantity,
                'ratio': req.requested_quantity / max(req.available_stock, 1),
                'is_anomaly': result['is_anomaly'],
                'confidence': f"{result['confidence']:.0%}",
                'anomaly_score': f"{result['anomaly_score']:.3f}" if result['anomaly_score'] is not None else 'N/A',
                'method': result['method']
            }
            all_requests.append(formatted_result)

            if result['is_anomaly']:
                anomalies.append(formatted_result)

        # Calculate stats
        stats = {
            'total_requests': len(analyzer.requests),
            'total_anomalies': len(anomalies),
            'anomaly_percentage': f"{(len(anomalies) / len(analyzer.requests) * 100):.1f}%",
            'unique_items': len(ml_detector.models),
        }

        context = {
            'stats': stats,
            'anomalies': anomalies,
            'all_requests': all_requests,
            'error': None
        }

        return render(request, 'inventory/anomaly_report.html', context)

    except Exception as e:
        context = {
            'total_requests': 0,
            'anomalies': [],
            'error': f'Error running anomaly detection: {str(e)}'
        }
        return render(request, 'inventory/anomaly_report.html', context)
