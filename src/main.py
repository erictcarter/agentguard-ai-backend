"""
AgentGuardAI - Production-Ready AI Safety Platform
Main Flask Application
"""

import os
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate

from backend.config import get_config
from backend.core.database import init_db
from backend.core.logging_config import setup_logging
from backend.api.routes import register_routes
from backend.core.monitoring import setup_monitoring


def create_app(config_override=None):
    """Application factory pattern"""
    app = Flask(__name__)
    
    # Load configuration
    config = get_config()
    if config_override:
        config.update(config_override)
    
    # Configure Flask app
    app.config['SECRET_KEY'] = config.security.secret_key
    app.config['SQLALCHEMY_DATABASE_URI'] = config.database.url
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
        'pool_size': config.database.pool_size,
        'max_overflow': config.database.max_overflow,
        'echo': config.database.echo
    }
    
    # Setup logging
    setup_logging(config.monitoring.log_level)
    logger = logging.getLogger(__name__)
    logger.info(f"Starting AgentGuardAI in {config.environment} mode")
    
    # Enable CORS
    CORS(app, origins="*")
    
    # Initialize database
    db = init_db(app)
    migrate = Migrate(app, db)
    
    # Setup monitoring
    if config.monitoring.enable_metrics:
        setup_monitoring(app)
    
    # Register API routes
    register_routes(app)
    
    # Health check endpoint
    @app.route('/health')
    def health_check():
        return jsonify({
            "status": "healthy",
            "environment": config.environment,
            "version": "1.0.0",
            "components": {
                "database": "connected",
                "guardrails": "enabled",
                "evaluation": "enabled",
                "monitoring": config.monitoring.enable_metrics
            }
        })
    
    # Error handlers
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "Not found"}), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Internal server error: {error}")
        return jsonify({"error": "Internal server error"}), 500
    
    return app


import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run AgentGuardAI Flask application.')
    parser.add_argument('--port', type=int, default=5000, help='Port to run the Flask app on.')
    args = parser.parse_args()

    app = create_app()
    config = get_config()
    
    app.run(
        host=config.host,
        port=args.port,
        debug=config.debug
    )


