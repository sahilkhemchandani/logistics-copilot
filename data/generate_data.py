import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random
import os
fake = Faker('en_IN')
random.seed(42)
np.random.seed(42)
# Config
NUM_RECORDS = 10000
CUSTOMERS = [f"CUST_{str(i).zfill(4)}" for i in range(1, 201)] # 200 customers
ORIGINS = ["Ahmedabad", "Mumbai", "Delhi", "Chennai", "Kolkata", "Surat", "Vadodara"]
DESTINATIONS = ["Mundra Port", "JNPT Mumbai", "Chennai Port", "Vizag Port", "Kolkata Port"]
CARRIERS = ["Adani Logistics", "Container Corp", "GATI", "BlueDart Freight", "Allcargo"]
CONTAINER_TYPES = ["20FT", "40FT", "40HC"]
STATUS = ["Delivered", "In Transit", "Delayed", "At Port", "Customs Hold"]
DELAY_REASONS = ["Weather", "Port Congestion", "Customs Delay", "Vehicle Breakdown",
 "Strike", "Documentation Issue", "Capacity Issue", None, None, None]
def random_date(start_year=2024):
    start = datetime(start_year, 1, 1)
    end = datetime(2025, 12, 31)
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))
records = []
for i in range(NUM_RECORDS):
    booking_date = random_date()
    sla_days = random.randint(3, 10)
    sla_date = booking_date + timedelta(days=sla_days)

    actual_days = sla_days + random.randint(-2, 8)
    delivery_date = booking_date + timedelta(days=actual_days)

    sla_breached = delivery_date > sla_date
    delay_days = max(0, (delivery_date - sla_date).days)
    delay_reason = random.choice(DELAY_REASONS) if sla_breached else None

    container_type = random.choice(CONTAINER_TYPES)
    rate_map = {"20FT": 15000, "40FT": 25000, "40HC": 28000}
    base_rate = rate_map[container_type]

    ground_rent = delay_days * random.randint(500, 2000) if delay_days > 0 else 0
    total_charge = base_rate + ground_rent
    billing_error = random.random() < 0.05 # 5% billing errors

    records.append({
        "shipment_id": f"SHP{str(i+1).zfill(6)}",
        "customer_id": random.choice(CUSTOMERS),
        "origin": random.choice(ORIGINS),
        "destination": random.choice(DESTINATIONS),
        "carrier": random.choice(CARRIERS),
        "container_type": container_type,
        "booking_date": booking_date.strftime("%Y-%m-%d"),
        "sla_delivery_date": sla_date.strftime("%Y-%m-%d"),
        "actual_delivery_date": delivery_date.strftime("%Y-%m-%d"),
        "status": random.choice(STATUS) if random.random() > 0.3 else ("Delivered" if delay_days == 0 else "Delayed"),
        "sla_breached": sla_breached,
        "delay_days": delay_days,
        "delay_reason": delay_reason,
        "base_freight_charge": base_rate,
        "ground_rent_charged": ground_rent,
        "total_charge": total_charge,
        "billing_error_flag": billing_error,
        "billing_discrepancy_amount": round(random.uniform(500, 5000), 2) if billing_error else 0,
    })
df = pd.DataFrame(records)
os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/shipments.csv", index=False)
print(f"Generated {len(df)} shipment records")
print(f"SLA breach rate: {df['sla_breached'].mean():.1%}")
print(f"Billing error rate: {df['billing_error_flag'].mean():.1%}")

def rows_to_text_chunks(df, chunk_size=50):
    """Convert DataFrame rows to readable text chunks for RAG ingestion."""
    chunks = []

    # Chunk 1: Individual shipment records as text
    for _, row in df.iterrows():
        text = f"""
Shipment ID: {row['shipment_id']}
Customer: {row['customer_id']}
Route: {row['origin']} to {row['destination']}
Carrier: {row['carrier']}
Container: {row['container_type']}
Booking Date: {row['booking_date']}
SLA Date: {row['sla_delivery_date']}
Actual Delivery: {row['actual_delivery_date']}
Status: {row['status']}
SLA Breached: {'Yes' if row['sla_breached'] else 'No'}
Delay Days: {row['delay_days']}
Delay Reason: {row['delay_reason'] if row['delay_reason'] else 'None'}
Total Charge: INR {row['total_charge']:,.0f}
Ground Rent: INR {row['ground_rent_charged']:,.0f}
Billing Error: {'Yes' if row['billing_error_flag'] else 'No'}
Billing Discrepancy: INR {row['billing_discrepancy_amount']:,.0f}
 """.strip()
        chunks.append({
            "text": text,
            "source": f"shipment_{row['shipment_id']}",
            "type": "shipment_record"
        })

    # Chunk 2: Aggregated summaries (more useful for analytics queries)
    # By customer
    customer_summary = df.groupby('customer_id').agg(
        total_shipments=('shipment_id', 'count'),
        sla_breaches=('sla_breached', 'sum'),
        avg_delay=('delay_days', 'mean'),
        total_revenue=('total_charge', 'sum'),
        billing_errors=('billing_error_flag', 'sum')
    ).reset_index()

    for _, row in customer_summary.iterrows():
        text = f"""
Customer Summary for {row['customer_id']}:
Total Shipments: {row['total_shipments']}
SLA Breaches: {int(row['sla_breaches'])} ({row['sla_breaches']/row['total_shipments']:.1%} breach rate)
Average Delay: {row['avg_delay']:.1f} days
Total Revenue Generated: INR {row['total_revenue']:,.0f}
Billing Errors Found: {int(row['billing_errors'])}
 """.strip()
        chunks.append({
            "text": text,
            "source": f"customer_summary_{row['customer_id']}",
            "type": "customer_summary"
        })

    # By route
    route_summary = df.groupby(['origin', 'destination']).agg(
        total_shipments=('shipment_id', 'count'),
        sla_breaches=('sla_breached', 'sum'),
        avg_delay=('delay_days', 'mean'),
        common_delay_reason=('delay_reason', lambda x: x.mode()[0] if x.notna().any() else 'N/A')
    ).reset_index()

    for _, row in route_summary.iterrows():
        text = f"""
Route Performance: {row['origin']} to {row['destination']}
Total Shipments on Route: {row['total_shipments']}
SLA Breaches: {int(row['sla_breaches'])}
Average Delay: {row['avg_delay']:.1f} days
Most Common Delay Reason: {row['common_delay_reason']}
 """.strip()
        chunks.append({
            "text": text,
            "source": f"route_{row['origin']}_{row['destination']}",
            "type": "route_summary"
        })

    os.makedirs("data/processed", exist_ok=True)
    import json
    with open("data/processed/chunks.json", "w") as f:
        json.dump(chunks, f, indent=2)

    print(f"Generated {len(chunks)} text chunks for RAG ingestion")
    return chunks
chunks = rows_to_text_chunks(df)