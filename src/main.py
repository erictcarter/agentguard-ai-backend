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

# Corrected imports for deployment environment
import config
from core.database import init_db
from core.logging_config import setup_logging
from api.routes import register_routes
from core.monitoring import setup_monitoring


def create_app(config_override=None):
    """Application factory pattern"""
    app = Flask(__name__)
    
    # Load configuration
    cfg = config.get_config()
    if config_override:
        cfg.update(config_override)
    
    # Configure Flask app
    app.config["SECRET_KEY"] = cfg.security.secret_key
    app.config["SQLALCHEMY_DATABASE_URI"] = cfg.database.url
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
        "pool_size": cfg.database.pool_size,
        "max_overflow": cfg.database.max_overflow,
        "echo": cfg.database.echo
    }
    
    # Setup logging
    setup_logging(cfg.monitoring.log_level)
    logger = logging.getLogger(__name__)
    logger.info(f"Starting AgentGuardAI in {cfg.environment} mode")
    
    # Enable CORS
    CORS(app, origins="*")
    
    # Initialize database
    db = init_db(app)
    migrate = Migrate(app, db)
    
    # Setup monitoring
    if cfg.monitoring.enable_metrics:
        setup_monitoring(app)
    
    # Register API routes
    register_routes(app)
    
    # Health check endpoint
    @app.route("/health")
    def health_check():
        return jsonify({
            "status": "healthy",
            "environment": cfg.environment,
            "version": "1.0.0",
            "components": {
                "database": "connected",
                "guardrails": "enabled",
                "evaluation": "enabled",
                "monitoring": cfg.monitoring.enable_metrics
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AgentGuardAI Flask application.")
    parser.add_argument("--port", type=int, default=5000, help="Port to run the Flask app on.")
    args = parser.parse_args()

    app = create_app()
    cfg = config.get_config()
    
    app.run(
        host=cfg.host,
        port=args.port,
        debug=cfg.debug
    )


