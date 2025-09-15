"""
Monitoring and metrics for AgentGuardAI
"""

import time
import structlog
from functools import wraps
from flask import request, g

logger = structlog.get_logger()

def setup_monitoring(app):
    """Set up monitoring and metrics collection"""
    
    @app.before_request
    def before_request():
        g.start_time = time.time()
        logger.info(
            "Request started",
            method=request.method,
            path=request.path,
            remote_addr=request.remote_addr
        )
    
    @app.after_request
    def after_request(response):
        duration = time.time() - g.start_time
        logger.info(
            "Request completed",
            method=request.method,
            path=request.path,
            status_code=response.status_code,
            duration=duration
        )
        return response
    
    logger.info("Monitoring setup completed")

def monitor_performance(func):
    """Decorator to monitor function performance"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(
                "Function executed",
                function=func.__name__,
                duration=duration,
                status="success"
            )
            return result
        except Exception as e:
            duration = time.time() - start_time
            logger.error(
                "Function failed",
                function=func.__name__,
                duration=duration,
                error=str(e),
                status="error"
            )
            raise
    return wrapper

