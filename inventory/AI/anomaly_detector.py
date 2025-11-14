import random
import time

class StockItem:
    def __init__(self, name):
        # Automatically set available stock (simulate data from inventory)
        self.name = name
        self.available_stock = 200  # Example: random stock between 50–300


class StockRequest:
    def __init__(self, item: StockItem, requested_quantity):
        self.item = item
        self.requested_quantity = requested_quantity
        self.is_anomaly = False


class AnomalyDetector:
    def check(self, request: StockRequest):
        """Check if request exceeds available stock"""
        if request.requested_quantity > request.item.available_stock:
            request.is_anomaly = True
        return request.is_anomaly


class Notifier:
    def notify_manager(self, request: StockRequest):
        print("\n⚠️  Anomaly Detected!")
        print(f"Item: {request.item.name}")
        print(f"Requested Quantity: {request.requested_quantity}")
        print(f"Available Stock: {request.item.available_stock}")
        print("🔔 Waiting for Manager Approval...\n")
        time.sleep(2)
        print("✅ Manager has reviewed the request and approved it manually.\n")


class StockManager:
    def __init__(self):
        self.detector = AnomalyDetector()
        self.notifier = Notifier()

    def handle_request(self, request: StockRequest):
        print(f"\nChecking stock for: {request.item.name}")
        print(f"Available stock (auto): {request.item.available_stock}")
        print(f"Requested: {request.requested_quantity}")

        if self.detector.check(request):
            self.notifier.notify_manager(request)
            return "Pending Manager Approval"
        else:
            print("\n✅ Request is within normal range.")
            return "Approved"


# ---------- MAIN PROGRAM ----------
if __name__ == "__main__":
    print("=== STOCK REQUEST SYSTEM ===")

    item_name = input("Enter item name: ")
    requested_quantity = int(input("Enter requested quantity: "))

    item = StockItem(item_name)  # available stock is auto-set
    stock_request = StockRequest(item, requested_quantity)

    manager = StockManager()
    status = manager.handle_request(stock_request)

    print(f"Final Status: {status}")
