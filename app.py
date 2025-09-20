from flask import Flask, jsonify, request
from flask_cors import CORS
import os
import requests
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, origins="*")

# Guardrails service configuration
GUARDRAILS_SERVICE_URL = "https://w5hni7cpxzk8.manus.space"

@app.route("/health")
def health_check():
    # Check Guardrails service health
    guardrails_status = "unknown"
    try:
        response = requests.get(f"{GUARDRAILS_SERVICE_URL}/health", timeout=5)
        if response.status_code == 200:
            guardrails_status = "operational"
        else:
            guardrails_status = "error"
    except Exception as e:
        logger.warning(f"Guardrails service health check failed: {e}")
        guardrails_status = "unavailable"
    
    return jsonify({
        "status": "healthy",
        "message": "AgentGuardAI Backend is running!",
        "version": "1.0.0",
        "services": {
            "guardrails": guardrails_status
        }
    })

@app.route("/")
def index():
    return jsonify({
        "message": "Welcome to AgentGuardAI Backend API",
        "endpoints": {
            "health": "/health",
            "api": "/api",
            "guardrails": "/api/guardrails"
        }
    })

@app.route("/api/models")
def get_models():
    """Proxy request to Guardrails service for models"""
    try:
        response = requests.get(f"{GUARDRAILS_SERVICE_URL}/models", timeout=10)
        if response.status_code == 200:
            return jsonify(response.json())
        else:
            logger.error(f"Guardrails service returned status {response.status_code}")
            return jsonify({"error": "Guardrails service unavailable"}), 503
    except Exception as e:
        logger.error(f"Failed to fetch models from Guardrails service: {e}")
        # Fallback to local data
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
            ],
            "total": 2,
            "source": "fallback"
        })

@app.route("/api/evaluations")
def get_evaluations():
    """Proxy request to Guardrails service for evaluations"""
    try:
        # Forward query parameters
        params = request.args.to_dict()
        response = requests.get(f"{GUARDRAILS_SERVICE_URL}/evaluations", params=params, timeout=10)
        if response.status_code == 200:
            return jsonify(response.json())
        else:
            logger.error(f"Guardrails service returned status {response.status_code}")
            return jsonify({"error": "Guardrails service unavailable"}), 503
    except Exception as e:
        logger.error(f"Failed to fetch evaluations from Guardrails service: {e}")
        # Fallback to local data
        return jsonify({
            "evaluations": [
                {
                    "id": "eval-001",
                    "model_id": "llama-2-7b",
                    "status": "completed",
                    "safety_score": 0.85,
                    "timestamp": "2025-09-19T10:00:00Z"
                }
            ],
            "total": 1,
            "source": "fallback"
        })

# New Guardrails endpoints
@app.route("/api/guardrails", methods=["POST"])
def apply_guardrails():
    """Apply guardrails to input text"""
    try:
        data = request.get_json()
        response = requests.post(f"{GUARDRAILS_SERVICE_URL}/guardrails", json=data, timeout=30)
        if response.status_code == 200:
            return jsonify(response.json())
        else:
            logger.error(f"Guardrails service returned status {response.status_code}")
            return jsonify({"error": "Guardrails service unavailable"}), 503
    except Exception as e:
        logger.error(f"Failed to apply guardrails: {e}")
        return jsonify({"error": "Guardrails service unavailable"}), 503

@app.route("/api/guardrails/batch", methods=["POST"])
def apply_guardrails_batch():
    """Apply guardrails to multiple texts"""
    try:
        data = request.get_json()
        response = requests.post(f"{GUARDRAILS_SERVICE_URL}/guardrails/batch", json=data, timeout=60)
        if response.status_code == 200:
            return jsonify(response.json())
        else:
            logger.error(f"Guardrails service returned status {response.status_code}")
            return jsonify({"error": "Guardrails service unavailable"}), 503
    except Exception as e:
        logger.error(f"Failed to apply batch guardrails: {e}")
        return jsonify({"error": "Guardrails service unavailable"}), 503

@app.route("/api/evaluate", methods=["POST"])
def create_evaluation():
    """Create a new safety evaluation"""
    try:
        data = request.get_json()
        response = requests.post(f"{GUARDRAILS_SERVICE_URL}/evaluate", json=data, timeout=30)
        if response.status_code == 201:
            return jsonify(response.json()), 201
        elif response.status_code == 400:
            return jsonify(response.json()), 400
        elif response.status_code == 404:
            return jsonify(response.json()), 404
        else:
            logger.error(f"Guardrails service returned status {response.status_code}")
            return jsonify({"error": "Guardrails service unavailable"}), 503
    except Exception as e:
        logger.error(f"Failed to create evaluation: {e}")
        return jsonify({"error": "Guardrails service unavailable"}), 503

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
