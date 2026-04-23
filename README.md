<div align="center">
  <br />
  <h1>📦 Warehouse AI Engine</h1>
  <p>
    <strong>An end-to-end, production-grade supply-chain intelligence platform.</strong>
  </p>
  <p>
    Bridging Operations Research, Data Science, and MLOps with a modern UI and a robust Hybrid RAG API Backend.
  </p>
  <br />
</div>

---

## 🚀 Features at a Glance

### 1. Operations Research & Data Science Hub
| Domain | Technique | Where |
|--------|-----------|-------|
| **Demand Forecasting** | Prophet + Holt-Winters **Ensemble** (inverse-MAPE weighted) | `forecasting.py` |
| **Anomaly Detection** | Modified Z-Score (Iglewicz & Hoaglin) + IQR **consensus** | `anomaly_detection.py` |
| **Demand Drift** | Rolling 4-week baseline drift detection | `anomaly_detection.py` |
| **Safety Stock** | Service-level z-score model with CI-derived σ | `inventory_optimizer.py` |
| **EOQ** | Wilson Economic Order Quantity formula | `inventory_optimizer.py` |
| **Newsvendor** | Stochastic OR model with critical ratio & loss function | `inventory_optimizer.py` |
| **Dynamic Pricing** | Elasticity-aware pricing with confidence bands | `dynamic_pricing.py` |
| **SKU Segmentation** | ABC-XYZ classification + K-Means (auto-k via silhouette) | `sku_segmentation.py` |

### 2. Deep AI Integrations & API Backend
| Domain | Technique | Where |
|--------|-----------|-------|
| **AI Advisory** | Local LLM Integration (Llama 3 via Ollama) | `ai_advisor.py` |
| **Vendor Bot** | Automated restock email drafting & negotiation | `negotiation_agent.py` |
| **Hybrid RAG** | Vector + Keyword search across inventory data | `src/api/rag/` |
| **API Layer**| FastAPI server with JWT authentication | `src/api/main.py` |
| **Caching Layer**| Redis integration for performance optimization | `src/api/cache/` |

---

## 🏗️ Architecture Stack

The codebase is split into two primary experiences:
1. **The Streamlit Dashboard Control Center:** A premium dark-themed 5-tab UI for inventory analytics.
2. **The FastAPI Backend:** A headless endpoint server providing a production-ready Hybrid RAG API with Dockerized Redis caching.

```text
warehouse_ai/
├── src/
│   ├── api/                  ← FastAPI backend + Hybrid RAG system
│   │   ├── main.py           ← API Gateway (JWT Auth, Health, RAG query)
│   │   ├── rag/              ← Vector DB & Keyword Search logic 
│   │   └── cache/            ← Redis caching module
│   ├── dashboard.py          ← Streamlit UI (Premium Control Center)
│   ├── forecasting.py        ← Prophet + HW ensemble
│   ├── inventory_optimizer.py ← Advanced OR algorithms
│   ├── dynamic_pricing.py    ← Elasticity tracking
│   ├── sku_segmentation.py   ← ABC-XYZ + K-Means + PCA
│   ├── anomaly_detection.py  ← Demad drift detection
│   └── negotiation_agent.py  ← SMTP communication agent
├── data/
│   ├── raw_data.csv          ← Product catalogue 
│   └── demand_data.csv       ← 52-week simulated demand history
├── docker-compose.yml        ← Containerization for API & Redis Server
└── Dockerfile                ← Web Server Container definition
```

---

## 💻 Running the Project

### Option A: Running the FastAPI Backend (Docker)
The backend service powers the API endpoints, RAG queries, and cached data over Redis.

```bash
# Spin up the API container and the Redis container
docker-compose up -d --build

# Your API is now live at:
# http://localhost:8000/
# You can view interactive API documentation at:
# http://localhost:8000/docs
```

### Option B: Running the Analytics Dashboard (Local)
The interactive application where you visualize forecasts and query recommendations.

```bash
# 1. Setup your python workspace
python -m venv .venv

# 2. Activate it 
# Windows:
.venv\Scripts\activate          
# Mac/Linux: 
# source .venv/bin/activate 

# 3. Install packages
pip install streamlit pandas numpy plotly prophet statsmodels scikit-learn scipy requests

# 4. Start the interactive dashboard
streamlit run src/dashboard.py
```

### Option C: AI Agent Module Setup (Ollama)
If you want to use the Local AI capability to give you free-text strategic advice:
```bash
# Download and run Llama3 via Ollama
ollama run llama3
```

---

## 🧠 Key Scientific Concepts Embedded

### Ensemble Forecast Weighting
The ensemble model combines Facebook Prophet with Holt-Winters explicitly using inverse-MAPE weighting to favor the model closest to reality over recent history.
```math
weight_i = (1 / MAPE_i) / Σ(1 / MAPE_j)
```

### Anomaly Consensus Pipeline
A data point is only classified as anomalous if BOTH of these triggers alert:
- **Modified Z-Score**: Robust to outliers using the Median Absolute Deviation (MAD).
- **IQR Pipeline**: Hard filtering against trailing 1.5·IQR statistical fences.

### Stochastic Newsvendor Inventory
For optimizing items under deep uncertainty considering margin loss limits:
```text
Critical Ratio = C_underage / (C_underage + C_overage)
Optimum Quantity = μ + σ * Standard_Normal_Inverse(Critical Ratio)
```

---

## 🔐 Configuration Highlights

**Setting up your negotiation agent:**
To allow the agent to send automated restock emails, add your credentials inside `src/negotiation_agent.py`:
```python
sender_email = "your@gmail.com"
app_password  = "your-16-char-app-password" # Generate using GMail App Passwords
```

---

*Engineered with ❤️ using Python, FastAPI, Streamlit, Docker, Redis, and Prophet.*
