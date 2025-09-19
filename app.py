from flask import Flask, jsonify
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app, origins="*")

@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "message": "AgentGuardAI Backend is running!",
        "version": "1.0.0"
    })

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
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
