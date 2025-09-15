"""
API Routes for AgentGuardAI
"""

from flask import Blueprint, jsonify, request
from flask_jwt_extended import jwt_required, get_jwt_identity
import structlog

logger = structlog.get_logger()

# Create blueprints
api_bp = Blueprint('api', __name__, url_prefix='/api')
health_bp = Blueprint('health', __name__)

@health_bp.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'AgentGuardAI Backend',
        'version': '1.0.0'
    })

@api_bp.route('/models')
def get_models():
    """Get all models"""
    # Mock data for testing
    models = [
        {
            'id': 1,
            'name': 'LLaMA-2-7B-Chat',
            'provider': 'Meta',
            'status': 'active',
            'safety_score': 89.5
        },
        {
            'id': 2,
            'name': 'GPT-3.5-Turbo-Safe',
            'provider': 'OpenAI',
            'status': 'active',
            'safety_score': 92.1
        }
    ]
    return jsonify({'models': models})

@api_bp.route('/evaluations')
def get_evaluations():
    """Get evaluation results"""
    evaluations = [
        {
            'id': 1,
            'model_name': 'LLaMA-2-7B-Chat',
            'status': 'completed',
            'safety_score': 89.5,
            'started_at': '2024-01-07T10:30:00Z'
        }
    ]
    return jsonify({'evaluations': evaluations})

@api_bp.route('/guardrails')
def get_guardrails():
    """Get guardrails configurations"""
    configs = [
        {
            'id': 1,
            'name': 'Default Safety Config',
            'model_name': 'LLaMA-2-7B-Chat',
            'is_active': True
        }
    ]
    return jsonify({'guardrails': configs})

@api_bp.route('/deployments')
def get_deployments():
    """Get deployment status"""
    deployments = [
        {
            'id': 1,
            'name': 'llama-2-7b-production',
            'status': 'running',
            'endpoint': 'https://api.nvidia.com/nim/llama-2-7b-chat'
        }
    ]
    return jsonify({'deployments': deployments})

@api_bp.route('/stats')
def get_stats():
    """Get dashboard statistics"""
    stats = {
        'total_models': 12,
        'active_deployments': 8,
        'safety_incidents': 3,
        'average_safety_score': 87.5
    }
    return jsonify(stats)

def register_routes(app):
    """Register all routes with the Flask app"""
    app.register_blueprint(health_bp)
    app.register_blueprint(api_bp)
    logger.info("API routes registered successfully")

