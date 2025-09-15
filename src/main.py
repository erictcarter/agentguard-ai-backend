from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app, origins="*")

@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "message": "Simplified AgentGuardAI Backend is running!"
    })

@app.route("/")
def index():
    return jsonify({
        "message": "Welcome to the Simplified AgentGuardAI Backend! Access /health for status."
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)


