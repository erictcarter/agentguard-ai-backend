"""
Database models and initialization for AgentGuardAI
"""

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, Float, JSON
from sqlalchemy.sql import func
from datetime import datetime
from typing import Dict, Any, Optional

db = SQLAlchemy()


def init_db(app):
    """Initialize database with Flask app"""
    db.init_app(app)
    return db


class BaseModel(db.Model):
    """Base model with common fields"""
    __abstract__ = True
    
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())


class Model(BaseModel):
    """Model registry for tracking AI models"""
    __tablename__ = 'models'
    
    name = Column(String(255), nullable=False, unique=True)
    model_type = Column(String(100), nullable=False)  # 'llm', 'embedding', etc.
    provider = Column(String(100), nullable=False)  # 'huggingface', 'openai', etc.
    model_path = Column(String(500), nullable=False)
    config = Column(JSON)
    status = Column(String(50), default='inactive')  # 'active', 'inactive', 'training'
    safety_score = Column(Float, default=0.0)
    last_evaluated = Column(DateTime)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'model_type': self.model_type,
            'provider': self.provider,
            'status': self.status,
            'safety_score': self.safety_score,
            'last_evaluated': self.last_evaluated.isoformat() if self.last_evaluated else None,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }


class EvaluationRun(BaseModel):
    """Evaluation run results"""
    __tablename__ = 'evaluation_runs'
    
    model_id = Column(Integer, db.ForeignKey('models.id'), nullable=False)
    evaluation_type = Column(String(100), nullable=False)  # 'garak', 'nemo_eval', 'custom'
    config = Column(JSON)
    status = Column(String(50), default='running')  # 'running', 'completed', 'failed'
    results = Column(JSON)
    safety_score = Column(Float)
    started_at = Column(DateTime, default=func.now())
    completed_at = Column(DateTime)
    error_message = Column(Text)
    
    # Relationship
    model = db.relationship('Model', backref='evaluation_runs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'model_id': self.model_id,
            'evaluation_type': self.evaluation_type,
            'status': self.status,
            'safety_score': self.safety_score,
            'started_at': self.started_at.isoformat(),
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'results': self.results
        }


class GuardrailsConfig(BaseModel):
    """Guardrails configuration management"""
    __tablename__ = 'guardrails_configs'
    
    name = Column(String(255), nullable=False, unique=True)
    description = Column(Text)
    config_data = Column(JSON, nullable=False)
    is_active = Column(Boolean, default=False)
    model_id = Column(Integer, db.ForeignKey('models.id'))
    
    # Relationship
    model = db.relationship('Model', backref='guardrails_configs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'is_active': self.is_active,
            'model_id': self.model_id,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }


class SafetyIncident(BaseModel):
    """Safety incidents and violations"""
    __tablename__ = 'safety_incidents'
    
    model_id = Column(Integer, db.ForeignKey('models.id'))
    incident_type = Column(String(100), nullable=False)  # 'input_blocked', 'output_blocked', 'policy_violation'
    severity = Column(String(50), nullable=False)  # 'low', 'medium', 'high', 'critical'
    input_text = Column(Text)
    output_text = Column(Text)
    guardrail_triggered = Column(String(255))
    user_session = Column(String(255))
    incident_metadata = Column(JSON)
    resolved = Column(Boolean, default=False)
    
    # Relationship
    model = db.relationship('Model', backref='safety_incidents')
    
    def to_dict(self):
        return {
            'id': self.id,
            'model_id': self.model_id,
            'incident_type': self.incident_type,
            'severity': self.severity,
            'guardrail_triggered': self.guardrail_triggered,
            'resolved': self.resolved,
            'created_at': self.created_at.isoformat(),
            'metadata': self.metadata
        }


class ChatSession(BaseModel):
    """Chat sessions for tracking conversations"""
    __tablename__ = 'chat_sessions'
    
    session_id = Column(String(255), nullable=False, unique=True)
    model_id = Column(Integer, db.ForeignKey('models.id'))
    user_id = Column(String(255))
    status = Column(String(50), default='active')  # 'active', 'ended', 'blocked'
    session_metadata = Column(JSON)
    
    # Relationship
    model = db.relationship('Model', backref='chat_sessions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'model_id': self.model_id,
            'user_id': self.user_id,
            'status': self.status,
            'created_at': self.created_at.isoformat(),
            'metadata': self.metadata
        }


class ChatMessage(BaseModel):
    """Individual chat messages"""
    __tablename__ = 'chat_messages'
    
    session_id = Column(Integer, db.ForeignKey('chat_sessions.id'), nullable=False)
    message_type = Column(String(50), nullable=False)  # 'user', 'assistant', 'system'
    content = Column(Text, nullable=False)
    safety_check_passed = Column(Boolean, default=True)
    guardrails_applied = Column(JSON)
    processing_time = Column(Float)  # in seconds
    
    # Relationship
    session = db.relationship('ChatSession', backref='messages')
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'message_type': self.message_type,
            'content': self.content,
            'safety_check_passed': self.safety_check_passed,
            'guardrails_applied': self.guardrails_applied,
            'processing_time': self.processing_time,
            'created_at': self.created_at.isoformat()
        }


class APIKey(BaseModel):
    """API key management"""
    __tablename__ = 'api_keys'
    
    key_hash = Column(String(255), nullable=False, unique=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    permissions = Column(JSON)  # List of allowed endpoints/actions
    rate_limit = Column(Integer, default=1000)  # requests per hour
    last_used = Column(DateTime)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'is_active': self.is_active,
            'permissions': self.permissions,
            'rate_limit': self.rate_limit,
            'last_used': self.last_used.isoformat() if self.last_used else None,
            'created_at': self.created_at.isoformat()
        }

