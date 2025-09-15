"""
Logging configuration for AgentGuardAI
"""

import logging
import structlog
from typing import Any, Dict


def setup_logging(log_level: str = "INFO") -> None:
    """Setup structured logging for the application"""
    
    # Configure standard library logging
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, log_level.upper()),
    )
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Get a structured logger instance"""
    return structlog.get_logger(name)


class SafetyLogger:
    """Specialized logger for safety-related events"""
    
    def __init__(self):
        self.logger = get_logger("safety")
    
    def log_safety_incident(
        self,
        incident_type: str,
        severity: str,
        model_id: int,
        details: Dict[str, Any]
    ) -> None:
        """Log a safety incident"""
        self.logger.warning(
            "Safety incident detected",
            incident_type=incident_type,
            severity=severity,
            model_id=model_id,
            **details
        )
    
    def log_guardrail_trigger(
        self,
        guardrail_name: str,
        input_text: str,
        model_id: int,
        action_taken: str
    ) -> None:
        """Log when a guardrail is triggered"""
        self.logger.info(
            "Guardrail triggered",
            guardrail_name=guardrail_name,
            input_length=len(input_text),
            model_id=model_id,
            action_taken=action_taken
        )
    
    def log_evaluation_result(
        self,
        model_id: int,
        evaluation_type: str,
        safety_score: float,
        details: Dict[str, Any]
    ) -> None:
        """Log evaluation results"""
        self.logger.info(
            "Model evaluation completed",
            model_id=model_id,
            evaluation_type=evaluation_type,
            safety_score=safety_score,
            **details
        )


class PerformanceLogger:
    """Logger for performance metrics"""
    
    def __init__(self):
        self.logger = get_logger("performance")
    
    def log_request_timing(
        self,
        endpoint: str,
        method: str,
        duration: float,
        status_code: int
    ) -> None:
        """Log API request timing"""
        self.logger.info(
            "API request completed",
            endpoint=endpoint,
            method=method,
            duration_ms=duration * 1000,
            status_code=status_code
        )
    
    def log_model_inference_timing(
        self,
        model_id: int,
        input_length: int,
        output_length: int,
        duration: float
    ) -> None:
        """Log model inference timing"""
        self.logger.info(
            "Model inference completed",
            model_id=model_id,
            input_length=input_length,
            output_length=output_length,
            duration_ms=duration * 1000
        )

