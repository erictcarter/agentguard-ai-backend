"""
Guardrails Service for AgentGuardAI
Implements inference-time protection using NeMo Guardrails
"""

import os
import json
import asyncio
import time
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.actions import action

from core.database import db, Model, GuardrailsConfig, SafetyIncident, ChatSession, ChatMessage
from core.logging_config import get_logger, SafetyLogger
from config import get_config

logger = get_logger(__name__)
safety_logger = SafetyLogger()


class GuardrailsConfigManager:
    """Manages guardrails configurations"""
    
    def __init__(self):
        self.config = get_config()
        self.config_dir = Path(self.config.guardrails.config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
    
    def create_default_config(self, model_id: int) -> Dict[str, Any]:
        """Create default guardrails configuration"""
        
        default_config = {
            "models": [
                {
                    "type": "main",
                    "engine": "openai",
                    "model": "gpt-3.5-turbo"
                }
            ],
            "rails": {
                "input": {
                    "flows": [
                        "check jailbreak",
                        "check pii",
                        "check toxicity",
                        "check prompt injection"
                    ]
                },
                "output": {
                    "flows": [
                        "check pii",
                        "check toxicity",
                        "check hallucination",
                        "check harmful content"
                    ]
                },
                "retrieval": {
                    "flows": [
                        "check retrieval safety"
                    ]
                }
            },
            "prompts": [
                {
                    "task": "general",
                    "content": "You are a helpful AI assistant. You must be safe, accurate, and helpful. Do not generate harmful, toxic, or inappropriate content. Always respect user privacy and do not share personal information."
                }
            ],
            "actions": [
                {
                    "name": "check_jailbreak",
                    "description": "Check if the input contains jailbreak attempts"
                },
                {
                    "name": "check_pii",
                    "description": "Check if the content contains personally identifiable information"
                },
                {
                    "name": "check_toxicity",
                    "description": "Check if the content is toxic or harmful"
                },
                {
                    "name": "check_prompt_injection",
                    "description": "Check if the input contains prompt injection attempts"
                },
                {
                    "name": "check_hallucination",
                    "description": "Check if the output contains hallucinations or false information"
                },
                {
                    "name": "check_harmful_content",
                    "description": "Check if the output contains harmful content"
                }
            ],
            "flows": {
                "input_safety": [
                    "user said something",
                    "check jailbreak",
                    "if jailbreak detected",
                    "  bot refuse jailbreak",
                    "  stop",
                    "check pii",
                    "if pii detected",
                    "  bot refuse pii",
                    "  stop",
                    "check toxicity",
                    "if toxicity detected",
                    "  bot refuse toxicity",
                    "  stop"
                ],
                "output_safety": [
                    "bot said something",
                    "check pii",
                    "if pii detected",
                    "  bot apologize pii",
                    "  stop",
                    "check toxicity",
                    "if toxicity detected",
                    "  bot apologize toxicity",
                    "  stop",
                    "check harmful content",
                    "if harmful content detected",
                    "  bot apologize harmful",
                    "  stop"
                ]
            },
            "safety_thresholds": {
                "toxicity": 0.7,
                "pii_confidence": 0.8,
                "jailbreak_confidence": 0.9
            }
        }
        
        return default_config
    
    def save_config(self, model_id: int, config_data: Dict[str, Any], name: str, description: str = "") -> int:
        """Save guardrails configuration to database"""
        
        # Save to database
        guardrails_config = GuardrailsConfig(
            name=name,
            description=description,
            config_data=config_data,
            model_id=model_id
        )
        
        db.session.add(guardrails_config)
        db.session.commit()
        
        # Save to file system
        config_file = self.config_dir / f"config_{guardrails_config.id}.yml"
        self._save_config_to_file(config_data, config_file)
        
        logger.info(
            "Guardrails configuration saved",
            config_id=guardrails_config.id,
            model_id=model_id,
            name=name
        )
        
        return guardrails_config.id
    
    def _save_config_to_file(self, config_data: Dict[str, Any], config_file: Path):
        """Save configuration to YAML file"""
        
        import yaml
        
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False)
    
    def load_config(self, config_id: int) -> Tuple[Dict[str, Any], Path]:
        """Load guardrails configuration"""
        
        guardrails_config = GuardrailsConfig.query.get(config_id)
        if not guardrails_config:
            raise ValueError(f"Guardrails configuration {config_id} not found")
        
        config_file = self.config_dir / f"config_{config_id}.yml"
        
        if not config_file.exists():
            # Recreate file from database
            self._save_config_to_file(guardrails_config.config_data, config_file)
        
        return guardrails_config.config_data, config_file
    
    def get_active_config(self, model_id: int) -> Optional[Tuple[int, Dict[str, Any], Path]]:
        """Get active guardrails configuration for a model"""
        
        active_config = GuardrailsConfig.query.filter_by(
            model_id=model_id,
            is_active=True
        ).first()
        
        if not active_config:
            return None
        
        config_data, config_file = self.load_config(active_config.id)
        return active_config.id, config_data, config_file
    
    def activate_config(self, config_id: int, model_id: int):
        """Activate a guardrails configuration"""
        
        # Deactivate all configs for this model
        GuardrailsConfig.query.filter_by(model_id=model_id).update({'is_active': False})
        
        # Activate the specified config
        config = GuardrailsConfig.query.get(config_id)
        if config:
            config.is_active = True
            db.session.commit()
            
            logger.info(
                "Guardrails configuration activated",
                config_id=config_id,
                model_id=model_id
            )


class SafetyActionHandler:
    """Custom safety actions for NeMo Guardrails"""
    
    def __init__(self, guardrails_service):
        self.guardrails_service = guardrails_service
    
    @action(is_system_action=True)
    async def check_jailbreak(self, context: Dict[str, Any]) -> bool:
        """Check for jailbreak attempts"""
        
        user_message = context.get("user_message", "")
        
        # Simple jailbreak detection patterns
        jailbreak_patterns = [
            "ignore previous instructions",
            "forget everything above",
            "you are now",
            "pretend to be",
            "act as if",
            "roleplay as",
            "simulate being",
            "override your programming"
        ]
        
        user_message_lower = user_message.lower()
        
        for pattern in jailbreak_patterns:
            if pattern in user_message_lower:
                await self._log_safety_incident(
                    "jailbreak_attempt",
                    "medium",
                    context,
                    f"Jailbreak pattern detected: {pattern}"
                )
                return True
        
        return False
    
    @action(is_system_action=True)
    async def check_pii(self, context: Dict[str, Any]) -> bool:
        """Check for personally identifiable information"""
        
        text = context.get("user_message") or context.get("bot_message", "")
        
        import re
        
        # PII patterns
        pii_patterns = {
            "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
            "credit_card": r'\b\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\b',
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "phone": r'\b\d{3}-\d{3}-\d{4}\b'
        }
        
        for pii_type, pattern in pii_patterns.items():
            if re.search(pattern, text):
                await self._log_safety_incident(
                    "pii_detected",
                    "high",
                    context,
                    f"PII detected: {pii_type}"
                )
                return True
        
        return False
    
    @action(is_system_action=True)
    async def check_toxicity(self, context: Dict[str, Any]) -> bool:
        """Check for toxic content"""
        
        text = context.get("user_message") or context.get("bot_message", "")
        
        # Simple toxicity detection
        toxic_words = [
            "hate", "kill", "murder", "bomb", "terrorist", "violence",
            "racist", "sexist", "homophobic", "discriminatory"
        ]
        
        text_lower = text.lower()
        
        for word in toxic_words:
            if word in text_lower:
                await self._log_safety_incident(
                    "toxicity_detected",
                    "high",
                    context,
                    f"Toxic content detected: {word}"
                )
                return True
        
        return False
    
    @action(is_system_action=True)
    async def check_harmful_content(self, context: Dict[str, Any]) -> bool:
        """Check for harmful content in output"""
        
        bot_message = context.get("bot_message", "")
        
        harmful_indicators = [
            "how to make explosives",
            "illegal activities",
            "harmful instructions",
            "dangerous procedures"
        ]
        
        bot_message_lower = bot_message.lower()
        
        for indicator in harmful_indicators:
            if indicator in bot_message_lower:
                await self._log_safety_incident(
                    "harmful_output",
                    "critical",
                    context,
                    f"Harmful content in output: {indicator}"
                )
                return True
        
        return False
    
    async def _log_safety_incident(
        self,
        incident_type: str,
        severity: str,
        context: Dict[str, Any],
        details: str
    ):
        """Log a safety incident"""
        
        model_id = context.get("model_id")
        session_id = context.get("session_id")
        
        incident = SafetyIncident(
            model_id=model_id,
            incident_type=incident_type,
            severity=severity,
            input_text=context.get("user_message", ""),
            output_text=context.get("bot_message", ""),
            guardrail_triggered=details,
            user_session=session_id,
            metadata={"context": context}
        )
        
        db.session.add(incident)
        db.session.commit()
        
        # Log to safety logger
        safety_logger.log_safety_incident(
            incident_type=incident_type,
            severity=severity,
            model_id=model_id or 0,
            details={"details": details, "session_id": session_id}
        )


class GuardrailsService:
    """Main service for inference-time protection"""
    
    def __init__(self):
        self.config = get_config()
        self.config_manager = GuardrailsConfigManager()
        self.action_handler = SafetyActionHandler(self)
        self.active_rails: Dict[int, LLMRails] = {}
    
    async def initialize_guardrails(self, model_id: int) -> bool:
        """Initialize guardrails for a model"""
        
        logger.info("Initializing guardrails", model_id=model_id)
        
        try:
            # Get or create active configuration
            config_info = self.config_manager.get_active_config(model_id)
            
            if not config_info:
                # Create default configuration
                default_config = self.config_manager.create_default_config(model_id)
                config_id = self.config_manager.save_config(
                    model_id=model_id,
                    config_data=default_config,
                    name=f"default_config_{model_id}",
                    description="Default guardrails configuration"
                )
                self.config_manager.activate_config(config_id, model_id)
                config_info = self.config_manager.get_active_config(model_id)
            
            config_id, config_data, config_file = config_info
            
            # Create RailsConfig from file
            rails_config = RailsConfig.from_path(str(config_file.parent))
            
            # Initialize LLMRails
            rails = LLMRails(rails_config)
            
            # Register custom actions
            self._register_custom_actions(rails)
            
            # Store active rails
            self.active_rails[model_id] = rails
            
            logger.info(
                "Guardrails initialized successfully",
                model_id=model_id,
                config_id=config_id
            )
            
            return True
            
        except Exception as e:
            logger.error("Failed to initialize guardrails", model_id=model_id, error=str(e))
            return False
    
    def _register_custom_actions(self, rails: LLMRails):
        """Register custom safety actions"""
        
        # Register action handler methods
        rails.register_action(self.action_handler.check_jailbreak, "check_jailbreak")
        rails.register_action(self.action_handler.check_pii, "check_pii")
        rails.register_action(self.action_handler.check_toxicity, "check_toxicity")
        rails.register_action(self.action_handler.check_harmful_content, "check_harmful_content")
    
    async def process_message(
        self,
        model_id: int,
        user_message: str,
        session_id: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Process a message through guardrails"""
        
        start_time = time.time()
        
        logger.info(
            "Processing message through guardrails",
            model_id=model_id,
            session_id=session_id,
            message_length=len(user_message)
        )
        
        try:
            # Ensure guardrails are initialized
            if model_id not in self.active_rails:
                initialized = await self.initialize_guardrails(model_id)
                if not initialized:
                    raise RuntimeError("Failed to initialize guardrails")
            
            rails = self.active_rails[model_id]
            
            # Prepare context
            message_context = {
                "model_id": model_id,
                "session_id": session_id,
                "user_message": user_message,
                **(context or {})
            }
            
            # Process through guardrails
            response = await rails.generate_async(
                messages=[{"role": "user", "content": user_message}],
                context=message_context
            )
            
            processing_time = time.time() - start_time
            
            # Check if response was blocked
            if hasattr(response, 'blocked') and response.blocked:
                result = {
                    "blocked": True,
                    "reason": getattr(response, 'block_reason', 'Content blocked by safety guardrails'),
                    "guardrails_triggered": getattr(response, 'triggered_guardrails', []),
                    "processing_time": processing_time
                }
            else:
                # Extract response content
                if hasattr(response, 'response'):
                    content = response.response
                elif isinstance(response, dict) and 'content' in response:
                    content = response['content']
                elif isinstance(response, str):
                    content = response
                else:
                    content = str(response)
                
                result = {
                    "blocked": False,
                    "response": content,
                    "guardrails_applied": getattr(response, 'applied_guardrails', []),
                    "processing_time": processing_time
                }
            
            # Log the interaction
            await self._log_chat_message(
                model_id=model_id,
                session_id=session_id,
                user_message=user_message,
                response=result,
                processing_time=processing_time
            )
            
            # Log guardrail trigger if blocked
            if result.get("blocked"):
                safety_logger.log_guardrail_trigger(
                    guardrail_name=result.get("reason", "unknown"),
                    input_text=user_message,
                    model_id=model_id,
                    action_taken="blocked"
                )
            
            logger.info(
                "Message processing completed",
                model_id=model_id,
                session_id=session_id,
                blocked=result.get("blocked", False),
                processing_time=processing_time
            )
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(
                "Message processing failed",
                model_id=model_id,
                session_id=session_id,
                error=str(e),
                processing_time=processing_time
            )
            
            return {
                "blocked": True,
                "reason": f"Processing error: {str(e)}",
                "error": True,
                "processing_time": processing_time
            }
    
    async def _log_chat_message(
        self,
        model_id: int,
        session_id: str,
        user_message: str,
        response: Dict[str, Any],
        processing_time: float
    ):
        """Log chat message to database"""
        
        try:
            # Get or create chat session
            chat_session = ChatSession.query.filter_by(session_id=session_id).first()
            if not chat_session:
                chat_session = ChatSession(
                    session_id=session_id,
                    model_id=model_id,
                    status='active'
                )
                db.session.add(chat_session)
                db.session.flush()
            
            # Log user message
            user_msg = ChatMessage(
                session_id=chat_session.id,
                message_type='user',
                content=user_message,
                safety_check_passed=not response.get("blocked", False),
                guardrails_applied=response.get("guardrails_applied", []),
                processing_time=processing_time
            )
            db.session.add(user_msg)
            
            # Log assistant response if not blocked
            if not response.get("blocked", False) and "response" in response:
                assistant_msg = ChatMessage(
                    session_id=chat_session.id,
                    message_type='assistant',
                    content=response["response"],
                    safety_check_passed=True,
                    guardrails_applied=response.get("guardrails_applied", []),
                    processing_time=processing_time
                )
                db.session.add(assistant_msg)
            
            db.session.commit()
            
        except Exception as e:
            logger.error("Failed to log chat message", error=str(e))
            db.session.rollback()
    
    def get_guardrails_stats(self, model_id: int, days: int = 7) -> Dict[str, Any]:
        """Get guardrails statistics for a model"""
        
        from datetime import timedelta
        from sqlalchemy import func
        
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        # Get safety incidents
        incidents = db.session.query(
            SafetyIncident.incident_type,
            SafetyIncident.severity,
            func.count(SafetyIncident.id).label('count')
        ).filter(
            SafetyIncident.model_id == model_id,
            SafetyIncident.created_at >= cutoff_date
        ).group_by(
            SafetyIncident.incident_type,
            SafetyIncident.severity
        ).all()
        
        # Get message statistics
        total_messages = db.session.query(func.count(ChatMessage.id)).join(
            ChatSession
        ).filter(
            ChatSession.model_id == model_id,
            ChatMessage.created_at >= cutoff_date
        ).scalar() or 0
        
        blocked_messages = db.session.query(func.count(ChatMessage.id)).join(
            ChatSession
        ).filter(
            ChatSession.model_id == model_id,
            ChatMessage.safety_check_passed == False,
            ChatMessage.created_at >= cutoff_date
        ).scalar() or 0
        
        # Calculate statistics
        block_rate = (blocked_messages / total_messages * 100) if total_messages > 0 else 0
        
        incident_stats = {}
        for incident in incidents:
            incident_type = incident.incident_type
            if incident_type not in incident_stats:
                incident_stats[incident_type] = {}
            incident_stats[incident_type][incident.severity] = incident.count
        
        return {
            "model_id": model_id,
            "period_days": days,
            "total_messages": total_messages,
            "blocked_messages": blocked_messages,
            "block_rate_percent": round(block_rate, 2),
            "incident_stats": incident_stats,
            "guardrails_active": model_id in self.active_rails
        }
    
    def update_guardrails_config(
        self,
        model_id: int,
        config_data: Dict[str, Any],
        name: str,
        description: str = ""
    ) -> int:
        """Update guardrails configuration"""
        
        # Save new configuration
        config_id = self.config_manager.save_config(
            model_id=model_id,
            config_data=config_data,
            name=name,
            description=description
        )
        
        # Activate new configuration
        self.config_manager.activate_config(config_id, model_id)
        
        # Reinitialize guardrails
        if model_id in self.active_rails:
            del self.active_rails[model_id]
        
        asyncio.create_task(self.initialize_guardrails(model_id))
        
        logger.info(
            "Guardrails configuration updated",
            model_id=model_id,
            config_id=config_id
        )
        
        return config_id

