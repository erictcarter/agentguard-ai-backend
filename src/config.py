"""
AgentGuardAI Configuration Management
"""

import os
from typing import Dict, Any, Optional
from pydantic_settings import BaseSettings
from pydantic import Field
from enum import Enum


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class DatabaseConfig(BaseSettings):
    """Database configuration"""
    url: str = Field(default="sqlite:///agentguard.db", env="DATABASE_URL")
    echo: bool = Field(default=False, env="DATABASE_ECHO")
    pool_size: int = Field(default=10, env="DATABASE_POOL_SIZE")
    max_overflow: int = Field(default=20, env="DATABASE_MAX_OVERFLOW")


class RedisConfig(BaseSettings):
    """Redis configuration for caching and task queue"""
    url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    password: Optional[str] = Field(default=None, env="REDIS_PASSWORD")


class SecurityConfig(BaseSettings):
    """Security and authentication configuration"""
    secret_key: str = Field(default="dev-secret-key", env="SECRET_KEY")
    jwt_secret: str = Field(default="jwt-secret-key", env="JWT_SECRET")
    jwt_expiration: int = Field(default=3600, env="JWT_EXPIRATION")  # 1 hour
    api_key_header: str = Field(default="X-API-Key", env="API_KEY_HEADER")


class ModelConfig(BaseSettings):
    """Model and AI configuration"""
    models_dir: str = Field(default="./models", env="MODELS_DIR")
    cache_dir: str = Field(default="./cache", env="CACHE_DIR")
    max_model_memory: int = Field(default=8192, env="MAX_MODEL_MEMORY")  # MB
    default_model: str = Field(default="microsoft/DialoGPT-medium", env="DEFAULT_MODEL")
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    openai_api_base: Optional[str] = Field(default=None, env="OPENAI_API_BASE")
    
    # Hugging Face Configuration
    hf_token: Optional[str] = Field(default=None, env="HF_TOKEN")


class GuardrailsConfig(BaseSettings):
    """NeMo Guardrails configuration"""
    config_dir: str = Field(default="./configs/guardrails", env="GUARDRAILS_CONFIG_DIR")
    enable_input_rails: bool = Field(default=True, env="ENABLE_INPUT_RAILS")
    enable_output_rails: bool = Field(default=True, env="ENABLE_OUTPUT_RAILS")
    enable_retrieval_rails: bool = Field(default=True, env="ENABLE_RETRIEVAL_RAILS")
    max_response_time: int = Field(default=30, env="MAX_RESPONSE_TIME")  # seconds


class EvaluationConfig(BaseSettings):
    """Model evaluation configuration"""
    garak_config_dir: str = Field(default="./configs/garak", env="GARAK_CONFIG_DIR")
    evaluation_data_dir: str = Field(default="./data/evaluation", env="EVALUATION_DATA_DIR")
    results_dir: str = Field(default="./data/results", env="RESULTS_DIR")
    enable_auto_evaluation: bool = Field(default=True, env="ENABLE_AUTO_EVALUATION")
    evaluation_schedule: str = Field(default="0 2 * * *", env="EVALUATION_SCHEDULE")  # Daily at 2 AM


class MonitoringConfig(BaseSettings):
    """Monitoring and logging configuration"""
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    enable_metrics: bool = Field(default=True, env="ENABLE_METRICS")
    metrics_port: int = Field(default=8000, env="METRICS_PORT")
    enable_tracing: bool = Field(default=False, env="ENABLE_TRACING")


class AppConfig(BaseSettings):
    """Main application configuration"""
    environment: Environment = Field(default=Environment.DEVELOPMENT, env="ENVIRONMENT")
    debug: bool = Field(default=True, env="DEBUG")
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=5000, env="PORT")
    workers: int = Field(default=4, env="WORKERS")
    guardrails_service_url: Optional[str] = Field(default=None, env="GUARDRAILS_SERVICE_URL")
    
    # Component configurations
    database: DatabaseConfig = DatabaseConfig()
    redis: RedisConfig = RedisConfig()
    security: SecurityConfig = SecurityConfig()
    models: ModelConfig = ModelConfig()
    guardrails: GuardrailsConfig = GuardrailsConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global configuration instance
config = AppConfig()


def get_config() -> AppConfig:
    """Get the global configuration instance"""
    return config


def update_config(**kwargs) -> None:
    """Update configuration values"""
    global config
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)


def get_database_url() -> str:
    """Get the database URL for SQLAlchemy"""
    return config.database.url


def get_redis_url() -> str:
    """Get the Redis URL for Celery and caching"""
    return config.redis.url


def is_production() -> bool:
    """Check if running in production environment"""
    return config.environment == Environment.PRODUCTION


def is_development() -> bool:
    """Check if running in development environment"""
    return config.environment == Environment.DEVELOPMENT

