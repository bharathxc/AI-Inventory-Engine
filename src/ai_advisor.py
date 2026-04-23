import requests
import json

def get_strategic_advice(item_title, stock, r_point, mape, risk_level):
    """
    Sends inventory metrics to Llama 3 and returns a tactical recommendation.
    """
    url = "http://localhost:11434/api/generate"
    
    status = "CRITICAL" if stock <= r_point else "HEALTHY"
    
    # This prompt 'grounds' the AI in your specific warehouse data
    prompt = f"""
    You are a Senior Supply Chain Consultant. Analyze this SKU:
    - Product: {item_title}
    - Current Stock: {stock}
    - Reorder Point: {r_point}
    - Status: {status}
    - Forecast Accuracy (MAPE): {mape}%
    - Calculated Risk: {risk_level}%

    Task: Provide a 2-sentence tactical recommendation. 
    If status is CRITICAL, suggest aggressive restocking. 
    If MAPE is high (>20%), warn about unpredictable demand.
    Keep it professional and data-driven.
    """

    payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(url, json=payload, timeout=60)
        return response.json().get('response', "AI Advisor is currently offline.")
    except:
        return "⚠️ Strategic Advisor unavailable. Ensure Ollama is running locally."
