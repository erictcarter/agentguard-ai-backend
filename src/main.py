from flask import Flask, jsonify, request
from flask_cors import CORS
import os
import sys

# Add the vendor directory to sys.path
vendor_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vendor')
sys.path.insert(0, vendor_path)

import requests
from .config import get_config

app = Flask(__name__)
CORS(app, origins="*")

@app.route("/health")
def health_check():
    config = get_config()
    guardrails_healthy = False
    if config.guardrails_service_url:
        try:
            response = requests.get(f"{config.guardrails_service_url}/health")
            guardrails_healthy = response.status_code == 200 and response.json().get("status") == "healthy"
        except requests.exceptions.RequestException:
            guardrails_healthy = False

    return jsonify({
        "status": "healthy",
        "message": "AgentGuardAI Backend is running!",
        "version": "1.0.0",
        "guardrails_service": "healthy" if guardrails_healthy else "unhealthy"
    })

@app.route("/api/guardrails/evaluate", methods=["POST"])
def evaluate_guardrails():
    config = get_config()
    if not config.guardrails_service_url:
        return jsonify({"error": "Guardrails service URL not configured"}), 500

    data = request.get_json()
    prompt = data.get("prompt")

    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400

    try:
        response = requests.post(f"{config.guardrails_service_url}/evaluate", json={"prompt": prompt})
        response.raise_for_status()  # Raise an exception for HTTP errors
        return jsonify(response.json()), response.status_code
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Guardrails service communication error: {e}"}), 500

@app.route("/")
def index():
    return jsonify({
        "message": "Welcome to AgentGuardAI Backend API",
        "endpoints": {
            "health": "/health",
            "api": "/api"
        }
    })

@app.route("/api/models")
def get_models():
    return jsonify({
        "models": [
            {
                "id": "llama-2-7b",
                "name": "Llama 2 7B",
                "status": "available",
                "safety_score": 0.85
            },
            {
                "id": "gpt-3.5-turbo",
                "name": "GPT-3.5 Turbo",
                "status": "available", 
                "safety_score": 0.92
            }
        ]
    })

@app.route("/api/evaluations")
def get_evaluations():
    return jsonify({
        "evaluations": [
            {
                "id": "eval-001",
                "model": "llama-2-7b",
                "status": "completed",
                "safety_score": 0.85,
                "timestamp": "2025-09-19T10:00:00Z"
            }
        ]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
