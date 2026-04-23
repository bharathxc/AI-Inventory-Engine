from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from forecasting import forecast_demand
from inventory_optimizer import calculate_reorder_and_safety_stock, get_current_stock
from ai_advisor import get_strategic_advice

app = FastAPI(title="Warehouse AI Enterprise API")

# This allows your Frontend to communicate with this Backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/inventory/{book_title}")
async def get_book_analysis(book_title: str):
    # 1. Run your existing Logic
    results = forecast_demand(book_title)
    opt = calculate_reorder_and_safety_stock(results['forecast'])
    stock = get_current_stock(book_title)
    
    # 2. Get the Ollama AI Strategy
    advice = get_strategic_advice(
        book_title, stock, opt['Reorder Point'], results.get('mape', 15), 10
    )

    # 3. Return the data as JSON (The universal language of the web)
    return {
        "item": book_title,
        "metrics": {
            "current_stock": stock,
            "reorder_point": opt['Reorder Point'],
            "safety_stock": opt['Safety Stock']
        },
        "strategy": advice,
        "forecast": results['forecast'].tail(5).to_dict(orient='records')
    }
