"""In-process API smoke test for the ML integration using FastAPI TestClient."""
import sys
sys.path.insert(0, ".")
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

print("=== /api/health ===")
r = client.get("/api/health")
print("status", r.status_code)
h = r.json()
print("ai_status:", h.get("ai_status"))
print("ml_model:", h.get("ml_model"))

print("\n=== /api/ml/status ===")
r = client.get("/api/ml/status")
print("status", r.status_code)
print(r.json())

print("\n=== /api/system-health ===")
r = client.get("/api/system-health")
print("status", r.status_code)
d = r.json().get("data", {})
print("ml_model:", d.get("ml_model"))

print("\n=== /api/conjunctions (limit=3) ===")
r = client.get("/api/conjunctions", params={"limit": 3})
print("status", r.status_code)
data = r.json().get("data", [])
if data:
    ev = data[0]
    print("event keys:", sorted(ev.keys()))
    print("ml_risk_class:", ev.get("ml_risk_class"))
    print("ml_confidence:", ev.get("ml_confidence"))
    print("ml_top_features:", ev.get("ml_top_features"))
    print("ml_model_info:", ev.get("ml_model_info"))
    print("physics_risk:", ev.get("physics_risk"))
    print("probability_of_collision:", ev.get("probability_of_collision"))
else:
    print("NO EVENTS")

print("\nSMOKE TEST DONE")
