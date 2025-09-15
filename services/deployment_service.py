"""
Deployment Service for AgentGuardAI
Integrates with NVIDIA NIM for scalable model deployment
"""

import os
import json
import asyncio
import aiohttp
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path
import docker
from dataclasses import dataclass

from core.database import db, Model
from core.logging_config import get_logger, SafetyLogger
from config import get_config

logger = get_logger(__name__)
safety_logger = SafetyLogger()


@dataclass
class DeploymentConfig:
    """Configuration for model deployment"""
    model_id: int
    deployment_name: str
    deployment_type: str  # 'nim', 'local', 'cloud'
    resource_requirements: Dict[str, Any]
    scaling_config: Dict[str, Any]
    environment_variables: Dict[str, str]
    health_check_config: Dict[str, Any]


class NIMDeploymentManager:
    """Manages NVIDIA NIM deployments"""
    
    def __init__(self):
        self.config = get_config()
        self.nim_api_base = os.getenv('NIM_API_BASE', 'https://api.nvidia.com/nim')
        self.nim_api_key = os.getenv('NIM_API_KEY')
        
    async def deploy_model_to_nim(
        self,
        model_id: int,
        model_path: str,
        deployment_config: DeploymentConfig
    ) -> Dict[str, Any]:
        """Deploy a model to NVIDIA NIM"""
        
        logger.info(
            "Starting NIM deployment",
            model_id=model_id,
            deployment_name=deployment_config.deployment_name
        )
        
        try:
            # Prepare model for NIM deployment
            nim_config = await self._prepare_nim_config(model_path, deployment_config)
            
            # Create NIM deployment
            deployment_result = await self._create_nim_deployment(nim_config)
            
            # Wait for deployment to be ready
            deployment_status = await self._wait_for_deployment_ready(
                deployment_result['deployment_id']
            )
            
            # Update model record with deployment info
            model = Model.query.get(model_id)
            if model:
                model.status = 'deployed'
                model.config = model.config or {}
                model.config['nim_deployment'] = {
                    'deployment_id': deployment_result['deployment_id'],
                    'endpoint_url': deployment_status['endpoint_url'],
                    'deployment_name': deployment_config.deployment_name,
                    'deployed_at': datetime.utcnow().isoformat()
                }
                db.session.commit()
            
            logger.info(
                "NIM deployment completed",
                model_id=model_id,
                deployment_id=deployment_result['deployment_id'],
                endpoint_url=deployment_status['endpoint_url']
            )
            
            return {
                'deployment_id': deployment_result['deployment_id'],
                'endpoint_url': deployment_status['endpoint_url'],
                'status': 'deployed',
                'deployment_config': nim_config
            }
            
        except Exception as e:
            logger.error("NIM deployment failed", model_id=model_id, error=str(e))
            raise
    
    async def _prepare_nim_config(
        self,
        model_path: str,
        deployment_config: DeploymentConfig
    ) -> Dict[str, Any]:
        """Prepare configuration for NIM deployment"""
        
        nim_config = {
            "model_path": model_path,
            "deployment_name": deployment_config.deployment_name,
            "container_config": {
                "image": "nvcr.io/nim/meta/llama3-8b-instruct:latest",
                "resources": deployment_config.resource_requirements,
                "environment": deployment_config.environment_variables
            },
            "scaling_config": deployment_config.scaling_config,
            "health_check": deployment_config.health_check_config
        }
        
        return nim_config
    
    async def _create_nim_deployment(self, nim_config: Dict[str, Any]) -> Dict[str, Any]:
        """Create NIM deployment via API"""
        
        if not self.nim_api_key:
            # Simulate NIM deployment for demo purposes
            return await self._simulate_nim_deployment(nim_config)
        
        headers = {
            'Authorization': f'Bearer {self.nim_api_key}',
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f'{self.nim_api_base}/deployments',
                headers=headers,
                json=nim_config
            ) as response:
                if response.status == 201:
                    return await response.json()
                else:
                    error_text = await response.text()
                    raise RuntimeError(f"NIM deployment failed: {error_text}")
    
    async def _simulate_nim_deployment(self, nim_config: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate NIM deployment for demo purposes"""
        
        import uuid
        
        # Simulate deployment creation time
        await asyncio.sleep(2)
        
        deployment_id = str(uuid.uuid4())
        
        logger.info("Simulating NIM deployment", deployment_id=deployment_id)
        
        return {
            'deployment_id': deployment_id,
            'status': 'creating',
            'config': nim_config
        }
    
    async def _wait_for_deployment_ready(
        self,
        deployment_id: str,
        timeout: int = 300
    ) -> Dict[str, Any]:
        """Wait for deployment to be ready"""
        
        logger.info("Waiting for deployment to be ready", deployment_id=deployment_id)
        
        start_time = asyncio.get_event_loop().time()
        
        while True:
            # Check deployment status
            status = await self._get_deployment_status(deployment_id)
            
            if status['status'] == 'ready':
                return status
            elif status['status'] == 'failed':
                raise RuntimeError(f"Deployment failed: {status.get('error', 'Unknown error')}")
            
            # Check timeout
            if asyncio.get_event_loop().time() - start_time > timeout:
                raise RuntimeError(f"Deployment timeout after {timeout} seconds")
            
            # Wait before next check
            await asyncio.sleep(10)
    
    async def _get_deployment_status(self, deployment_id: str) -> Dict[str, Any]:
        """Get deployment status"""
        
        if not self.nim_api_key:
            # Simulate deployment status for demo
            return await self._simulate_deployment_status(deployment_id)
        
        headers = {
            'Authorization': f'Bearer {self.nim_api_key}',
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f'{self.nim_api_base}/deployments/{deployment_id}',
                headers=headers
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    raise RuntimeError(f"Failed to get deployment status: {error_text}")
    
    async def _simulate_deployment_status(self, deployment_id: str) -> Dict[str, Any]:
        """Simulate deployment status for demo"""
        
        # Simulate deployment becoming ready
        await asyncio.sleep(1)
        
        return {
            'deployment_id': deployment_id,
            'status': 'ready',
            'endpoint_url': f'https://api.nvidia.com/nim/deployments/{deployment_id}/infer',
            'health_status': 'healthy',
            'created_at': datetime.utcnow().isoformat(),
            'ready_at': datetime.utcnow().isoformat()
        }
    
    async def undeploy_model(self, deployment_id: str) -> Dict[str, Any]:
        """Undeploy a model from NIM"""
        
        logger.info("Undeploying model from NIM", deployment_id=deployment_id)
        
        if not self.nim_api_key:
            # Simulate undeployment
            await asyncio.sleep(1)
            return {'status': 'undeployed', 'deployment_id': deployment_id}
        
        headers = {
            'Authorization': f'Bearer {self.nim_api_key}',
            'Content-Type': 'application/json'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.delete(
                f'{self.nim_api_base}/deployments/{deployment_id}',
                headers=headers
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    raise RuntimeError(f"Failed to undeploy model: {error_text}")


class LocalDeploymentManager:
    """Manages local model deployments using Docker"""
    
    def __init__(self):
        self.config = get_config()
        self.docker_client = docker.from_env()
    
    async def deploy_model_locally(
        self,
        model_id: int,
        model_path: str,
        deployment_config: DeploymentConfig
    ) -> Dict[str, Any]:
        """Deploy a model locally using Docker"""
        
        logger.info(
            "Starting local deployment",
            model_id=model_id,
            deployment_name=deployment_config.deployment_name
        )
        
        try:
            # Create Docker container configuration
            container_config = self._create_container_config(model_path, deployment_config)
            
            # Run container
            container = self.docker_client.containers.run(**container_config)
            
            # Wait for container to be ready
            await self._wait_for_container_ready(container)
            
            # Get container endpoint
            endpoint_url = self._get_container_endpoint(container, deployment_config)
            
            # Update model record
            model = Model.query.get(model_id)
            if model:
                model.status = 'deployed'
                model.config = model.config or {}
                model.config['local_deployment'] = {
                    'container_id': container.id,
                    'endpoint_url': endpoint_url,
                    'deployment_name': deployment_config.deployment_name,
                    'deployed_at': datetime.utcnow().isoformat()
                }
                db.session.commit()
            
            logger.info(
                "Local deployment completed",
                model_id=model_id,
                container_id=container.id,
                endpoint_url=endpoint_url
            )
            
            return {
                'container_id': container.id,
                'endpoint_url': endpoint_url,
                'status': 'deployed',
                'deployment_config': container_config
            }
            
        except Exception as e:
            logger.error("Local deployment failed", model_id=model_id, error=str(e))
            raise
    
    def _create_container_config(
        self,
        model_path: str,
        deployment_config: DeploymentConfig
    ) -> Dict[str, Any]:
        """Create Docker container configuration"""
        
        return {
            'image': 'huggingface/text-generation-inference:latest',
            'name': deployment_config.deployment_name,
            'environment': {
                'MODEL_ID': model_path,
                'PORT': '8080',
                **deployment_config.environment_variables
            },
            'ports': {'8080/tcp': None},  # Auto-assign port
            'volumes': {
                model_path: {'bind': '/models', 'mode': 'ro'}
            },
            'detach': True,
            'remove': False
        }
    
    async def _wait_for_container_ready(self, container, timeout: int = 120):
        """Wait for container to be ready"""
        
        logger.info("Waiting for container to be ready", container_id=container.id)
        
        start_time = asyncio.get_event_loop().time()
        
        while True:
            container.reload()
            
            if container.status == 'running':
                # Check if service is responding
                try:
                    # Simple health check - in real implementation, would check actual endpoint
                    await asyncio.sleep(2)
                    return
                except Exception:
                    pass
            elif container.status == 'exited':
                logs = container.logs().decode('utf-8')
                raise RuntimeError(f"Container exited unexpectedly: {logs}")
            
            # Check timeout
            if asyncio.get_event_loop().time() - start_time > timeout:
                raise RuntimeError(f"Container startup timeout after {timeout} seconds")
            
            await asyncio.sleep(5)
    
    def _get_container_endpoint(self, container, deployment_config: DeploymentConfig) -> str:
        """Get container endpoint URL"""
        
        container.reload()
        ports = container.attrs['NetworkSettings']['Ports']
        
        if '8080/tcp' in ports and ports['8080/tcp']:
            host_port = ports['8080/tcp'][0]['HostPort']
            return f"http://localhost:{host_port}"
        
        raise RuntimeError("Could not determine container endpoint")
    
    async def undeploy_local_model(self, container_id: str) -> Dict[str, Any]:
        """Undeploy a local model"""
        
        logger.info("Undeploying local model", container_id=container_id)
        
        try:
            container = self.docker_client.containers.get(container_id)
            container.stop()
            container.remove()
            
            return {'status': 'undeployed', 'container_id': container_id}
            
        except docker.errors.NotFound:
            logger.warning("Container not found", container_id=container_id)
            return {'status': 'not_found', 'container_id': container_id}


class DeploymentService:
    """Main deployment service orchestrating different deployment types"""
    
    def __init__(self):
        self.nim_manager = NIMDeploymentManager()
        self.local_manager = LocalDeploymentManager()
        self.config = get_config()
    
    async def deploy_model(
        self,
        model_id: int,
        deployment_type: str = 'nim',
        deployment_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Deploy a model using specified deployment type"""
        
        model = Model.query.get(model_id)
        if not model:
            raise ValueError(f"Model with ID {model_id} not found")
        
        if model.status != 'aligned' and model.status != 'active':
            raise ValueError(f"Model must be aligned before deployment. Current status: {model.status}")
        
        # Create deployment configuration
        config = DeploymentConfig(
            model_id=model_id,
            deployment_name=deployment_config.get('name', f"deployment_{model_id}"),
            deployment_type=deployment_type,
            resource_requirements=deployment_config.get('resources', {
                'cpu': '2',
                'memory': '8Gi',
                'gpu': '1'
            }),
            scaling_config=deployment_config.get('scaling', {
                'min_replicas': 1,
                'max_replicas': 3,
                'target_utilization': 70
            }),
            environment_variables=deployment_config.get('environment', {}),
            health_check_config=deployment_config.get('health_check', {
                'path': '/health',
                'interval': 30,
                'timeout': 10
            })
        )
        
        logger.info(
            "Starting model deployment",
            model_id=model_id,
            model_name=model.name,
            deployment_type=deployment_type
        )
        
        try:
            if deployment_type == 'nim':
                result = await self.nim_manager.deploy_model_to_nim(
                    model_id, model.model_path, config
                )
            elif deployment_type == 'local':
                result = await self.local_manager.deploy_model_locally(
                    model_id, model.model_path, config
                )
            else:
                raise ValueError(f"Unsupported deployment type: {deployment_type}")
            
            # Log successful deployment
            safety_logger.log_evaluation_result(
                model_id=model_id,
                evaluation_type='deployment',
                safety_score=model.safety_score or 0.0,
                details={
                    'deployment_type': deployment_type,
                    'endpoint_url': result.get('endpoint_url'),
                    'deployment_id': result.get('deployment_id') or result.get('container_id')
                }
            )
            
            logger.info(
                "Model deployment completed",
                model_id=model_id,
                deployment_type=deployment_type,
                endpoint_url=result.get('endpoint_url')
            )
            
            return result
            
        except Exception as e:
            logger.error("Model deployment failed", model_id=model_id, error=str(e))
            model.status = 'deployment_failed'
            db.session.commit()
            raise
    
    async def undeploy_model(self, model_id: int) -> Dict[str, Any]:
        """Undeploy a model"""
        
        model = Model.query.get(model_id)
        if not model:
            raise ValueError(f"Model with ID {model_id} not found")
        
        if model.status != 'deployed':
            raise ValueError(f"Model is not deployed. Current status: {model.status}")
        
        logger.info("Undeploying model", model_id=model_id)
        
        try:
            result = None
            
            # Check deployment type and undeploy accordingly
            if model.config and 'nim_deployment' in model.config:
                deployment_id = model.config['nim_deployment']['deployment_id']
                result = await self.nim_manager.undeploy_model(deployment_id)
            elif model.config and 'local_deployment' in model.config:
                container_id = model.config['local_deployment']['container_id']
                result = await self.local_manager.undeploy_local_model(container_id)
            
            # Update model status
            model.status = 'inactive'
            if model.config:
                model.config.pop('nim_deployment', None)
                model.config.pop('local_deployment', None)
            db.session.commit()
            
            logger.info("Model undeployed successfully", model_id=model_id)
            
            return result or {'status': 'undeployed', 'model_id': model_id}
            
        except Exception as e:
            logger.error("Model undeployment failed", model_id=model_id, error=str(e))
            raise
    
    def get_deployment_status(self, model_id: int) -> Dict[str, Any]:
        """Get deployment status for a model"""
        
        model = Model.query.get(model_id)
        if not model:
            raise ValueError(f"Model with ID {model_id} not found")
        
        deployment_info = {
            'model_id': model_id,
            'status': model.status,
            'deployment_type': None,
            'endpoint_url': None,
            'deployed_at': None
        }
        
        if model.config:
            if 'nim_deployment' in model.config:
                nim_config = model.config['nim_deployment']
                deployment_info.update({
                    'deployment_type': 'nim',
                    'endpoint_url': nim_config.get('endpoint_url'),
                    'deployed_at': nim_config.get('deployed_at'),
                    'deployment_id': nim_config.get('deployment_id')
                })
            elif 'local_deployment' in model.config:
                local_config = model.config['local_deployment']
                deployment_info.update({
                    'deployment_type': 'local',
                    'endpoint_url': local_config.get('endpoint_url'),
                    'deployed_at': local_config.get('deployed_at'),
                    'container_id': local_config.get('container_id')
                })
        
        return deployment_info
    
    def list_deployments(self) -> List[Dict[str, Any]]:
        """List all deployed models"""
        
        deployed_models = Model.query.filter_by(status='deployed').all()
        
        deployments = []
        for model in deployed_models:
            deployment_info = self.get_deployment_status(model.id)
            deployment_info['model_name'] = model.name
            deployment_info['safety_score'] = model.safety_score
            deployments.append(deployment_info)
        
        return deployments

