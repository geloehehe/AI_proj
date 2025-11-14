from django.db import models

class StockRequest(models.Model):
    item_name = models.CharField(max_length=100)
    requested_quantity = models.PositiveIntegerField()
    available_stock = models.PositiveIntegerField(default=200)
    status = models.CharField(
        max_length=30,
        choices=[
            ("Approved", "Approved"),
            ("Pending Manager Approval", "Pending Manager Approval"),
            ("Rejected", "Rejected"),
        ],
        default="Pending Manager Approval",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.item_name} - {self.status}"
