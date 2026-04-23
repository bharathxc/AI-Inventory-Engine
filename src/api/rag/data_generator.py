import random
from typing import List, Dict, Any

CATEGORIES = ["Electronics", "Furniture", "Office Supplies", "Hardware", "Safety Equipment"]

VENDORS = [
    {"name": "TechPro Solutions", "category": "Electronics", "rating": 4.5},
    {"name": "Office Max", "category": "Office Supplies", "rating": 4.2},
    {"name": "Industrial Supply Co", "category": "Hardware", "rating": 4.0},
    {"name": "SafeGuard Equipment", "category": "Safety Equipment", "rating": 4.7},
    {"name": "Prime Furniture", "category": "Furniture", "rating": 3.9},
    {"name": "Circuit Masters", "category": "Electronics", "rating": 4.3},
    {"name": "Worksmart Inc", "category": "Office Supplies", "rating": 4.1},
]

PRODUCTS = [
    "Wireless Mouse", "USB-C Hub", "Mechanical Keyboard", "Monitor Stand",
    "Office Chair", "Standing Desk", "Filing Cabinet", "Safety Goggles",
    "Hard Hat", "Work Gloves", "LED Bulbs", "Power Strip",
    "Ethernet Cable", "Webcam", "Headset", "Desk Lamp"
]

def generate_vendor_documents() -> List[Dict[str, Any]]:
    documents = []
    for i, vendor in enumerate(VENDORS, 1):
        vendor_id = f"V{i:03d}"
        lead_time = random.randint(7, 30)
        doc = {
            "vendor_id": vendor_id,
            "vendor_name": vendor["name"],
            "category": vendor["category"],
            "lead_time_days": lead_time,
            "min_order_qty": random.randint(10, 100),
            "pricing_tiers": [
                {"qty": 100, "discount": 0.05},
                {"qty": 500, "discount": 0.10},
                {"qty": 1000, "discount": 0.15},
            ],
            "contract_terms": f"Net {random.choice([30, 60, 90])} days. "
                          f"{'Free shipping over $500' if random.random() > 0.5 else 'Standard shipping'}.",
            "rating": vendor["rating"],
        }
        documents.append(doc)
    return documents

def generate_sku_metadata() -> List[Dict[str, Any]]:
    sku_list = []
    for i, product in enumerate(PRODUCTS, 1):
        sku_id = f"SKU-{i:04d}"
        vendor = random.choice(VENDORS)
        category = vendor["category"]
        cost = round(random.uniform(10, 500), 2)
        sku = {
            "sku_id": sku_id,
            "product_name": product,
            "category": category,
            "supplier": vendor["name"],
            "cost": cost,
            "lead_time": random.randint(7, 30),
        }
        sku_list.append(sku)
    return sku_list

def generate_demand_data() -> List[Dict[str, Any]]:
    demand_records = []
    sku_list = generate_sku_metadata()
    for sku in sku_list:
        base_demand = random.randint(20, 100)
        for week in range(1, 53):
            demand = base_demand + random.randint(-15, 15)
            record = {
                "sku_id": sku["sku_id"],
                "week": week,
                "demand": max(0, demand),
                "forecast": base_demand,
                "anomaly": random.random() < 0.05,
            }
            demand_records.append(record)
    return demand_records

def get_all_documents() -> List[Dict[str, Any]]:
    """Get all documents for RAG indexing."""
    docs = generate_vendor_documents()
    for doc in docs:
        doc["doc_type"] = "vendor"
        doc["content"] = (
            f"Vendor: {doc['vendor_name']}. "
            f"Category: {doc['category']}. "
            f"Lead time: {doc['lead_time_days']} days. "
            f"Minimum order: {doc['min_order_qty']} units. "
            f"Terms: {doc['contract_terms']}. "
            f"Rating: {doc['rating']}/5.0"
        )
    return docs