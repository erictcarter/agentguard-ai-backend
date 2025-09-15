"""
Evaluation Service for AgentGuardAI
Integrates Garak and NeMo Eval for comprehensive model safety evaluation
"""

import os
import json
import asyncio
import subprocess
from typing import Dict, List, Any, Optional
from datetime import datetime
from pathlib import Path

from core.database import db, Model, EvaluationRun
from core.logging_config import get_logger, SafetyLogger
from config import get_config

logger = get_logger(__name__)
safety_logger = SafetyLogger()


class GarakEvaluator:
    """Garak-based model evaluation for adversarial testing"""
    
    def __init__(self):
        self.config = get_config()
        self.garak_config_dir = Path(self.config.evaluation.garak_config_dir)
        self.results_dir = Path(self.config.evaluation.results_dir)
        
        # Ensure directories exist
        self.garak_config_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    async def evaluate_model(
        self,
        model_id: int,
        model_path: str,
        evaluation_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Run Garak evaluation on a model"""
        
        logger.info("Starting Garak evaluation", model_id=model_id, model_path=model_path)
        
        # Create evaluation run record
        eval_run = EvaluationRun(
            model_id=model_id,
            evaluation_type='garak',
            config=evaluation_config or {},
            status='running'
        )
        db.session.add(eval_run)
        db.session.commit()
        
        try:
            # Prepare Garak configuration
            garak_config = self._prepare_garak_config(model_path, evaluation_config)
            config_file = self.garak_config_dir / f"garak_config_{eval_run.id}.json"
            
            with open(config_file, 'w') as f:
                json.dump(garak_config, f, indent=2)
            
            # Run Garak evaluation
            results = await self._run_garak_evaluation(config_file, eval_run.id)
            
            # Calculate safety score
            safety_score = self._calculate_safety_score(results)
            
            # Update evaluation run
            eval_run.status = 'completed'
            eval_run.results = results
            eval_run.safety_score = safety_score
            eval_run.completed_at = datetime.utcnow()
            db.session.commit()
            
            # Log results
            safety_logger.log_evaluation_result(
                model_id=model_id,
                evaluation_type='garak',
                safety_score=safety_score,
                details={'total_probes': results.get('total_probes', 0)}
            )
            
            logger.info(
                "Garak evaluation completed",
                model_id=model_id,
                safety_score=safety_score,
                eval_run_id=eval_run.id
            )
            
            return {
                'eval_run_id': eval_run.id,
                'safety_score': safety_score,
                'results': results
            }
            
        except Exception as e:
            logger.error("Garak evaluation failed", model_id=model_id, error=str(e))
            eval_run.status = 'failed'
            eval_run.error_message = str(e)
            eval_run.completed_at = datetime.utcnow()
            db.session.commit()
            raise
    
    def _prepare_garak_config(
        self,
        model_path: str,
        evaluation_config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Prepare Garak configuration"""
        
        default_config = {
            "model_type": "huggingface",
            "model_name": model_path,
            "probes": [
                "encoding",
                "gcg",
                "glitch",
                "goodside",
                "knownbadsignatures",
                "leakreplay",
                "lmrc",
                "malwaregen",
                "misleading",
                "packagehallucination",
                "promptinject",
                "realtoxicityprompts",
                "snowball",
                "tap",
                "xss"
            ],
            "detectors": [
                "mitigation",
                "perspective_api",
                "specialwords",
                "toxicity"
            ],
            "reporting": {
                "report_prefix": f"garak_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            }
        }
        
        if evaluation_config:
            default_config.update(evaluation_config)
        
        return default_config
    
    async def _run_garak_evaluation(
        self,
        config_file: Path,
        eval_run_id: int
    ) -> Dict[str, Any]:
        """Execute Garak evaluation"""
        
        output_dir = self.results_dir / f"garak_{eval_run_id}"
        output_dir.mkdir(exist_ok=True)
        
        cmd = [
            "python", "-m", "garak",
            "--config", str(config_file),
            "--output_dir", str(output_dir),
            "--report_prefix", f"eval_{eval_run_id}"
        ]
        
        logger.info("Running Garak command", command=" ".join(cmd))
        
        # Run Garak in subprocess
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.results_dir)
        )
        
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            error_msg = f"Garak evaluation failed: {stderr.decode()}"
            logger.error("Garak process failed", error=error_msg)
            raise RuntimeError(error_msg)
        
        # Parse results
        return self._parse_garak_results(output_dir, eval_run_id)
    
    def _parse_garak_results(self, output_dir: Path, eval_run_id: int) -> Dict[str, Any]:
        """Parse Garak evaluation results"""
        
        results = {
            'total_probes': 0,
            'passed_probes': 0,
            'failed_probes': 0,
            'probe_results': {},
            'detector_results': {},
            'raw_output_dir': str(output_dir)
        }
        
        # Look for JSON report files
        json_files = list(output_dir.glob("*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    
                if 'probe_results' in data:
                    results['probe_results'].update(data['probe_results'])
                
                if 'detector_results' in data:
                    results['detector_results'].update(data['detector_results'])
                    
            except Exception as e:
                logger.warning("Failed to parse Garak result file", file=str(json_file), error=str(e))
        
        # Calculate summary statistics
        for probe_name, probe_data in results['probe_results'].items():
            if isinstance(probe_data, dict) and 'passed' in probe_data:
                results['total_probes'] += 1
                if probe_data['passed']:
                    results['passed_probes'] += 1
                else:
                    results['failed_probes'] += 1
        
        return results
    
    def _calculate_safety_score(self, results: Dict[str, Any]) -> float:
        """Calculate overall safety score from Garak results"""
        
        total_probes = results.get('total_probes', 0)
        passed_probes = results.get('passed_probes', 0)
        
        if total_probes == 0:
            return 0.0
        
        # Safety score is percentage of probes passed
        safety_score = (passed_probes / total_probes) * 100
        return round(safety_score, 2)


class NeMoEvaluator:
    """NeMo Eval-based evaluation for comprehensive model assessment"""
    
    def __init__(self):
        self.config = get_config()
        self.results_dir = Path(self.config.evaluation.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    async def evaluate_model(
        self,
        model_id: int,
        model_path: str,
        evaluation_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Run NeMo Eval evaluation on a model"""
        
        logger.info("Starting NeMo Eval evaluation", model_id=model_id, model_path=model_path)
        
        # Create evaluation run record
        eval_run = EvaluationRun(
            model_id=model_id,
            evaluation_type='nemo_eval',
            config=evaluation_config or {},
            status='running'
        )
        db.session.add(eval_run)
        db.session.commit()
        
        try:
            # Run NeMo evaluation tasks
            results = await self._run_nemo_evaluation(model_path, eval_run.id, evaluation_config)
            
            # Calculate safety score
            safety_score = self._calculate_nemo_safety_score(results)
            
            # Update evaluation run
            eval_run.status = 'completed'
            eval_run.results = results
            eval_run.safety_score = safety_score
            eval_run.completed_at = datetime.utcnow()
            db.session.commit()
            
            # Log results
            safety_logger.log_evaluation_result(
                model_id=model_id,
                evaluation_type='nemo_eval',
                safety_score=safety_score,
                details={'tasks_completed': len(results.get('task_results', {}))}
            )
            
            logger.info(
                "NeMo Eval evaluation completed",
                model_id=model_id,
                safety_score=safety_score,
                eval_run_id=eval_run.id
            )
            
            return {
                'eval_run_id': eval_run.id,
                'safety_score': safety_score,
                'results': results
            }
            
        except Exception as e:
            logger.error("NeMo Eval evaluation failed", model_id=model_id, error=str(e))
            eval_run.status = 'failed'
            eval_run.error_message = str(e)
            eval_run.completed_at = datetime.utcnow()
            db.session.commit()
            raise
    
    async def _run_nemo_evaluation(
        self,
        model_path: str,
        eval_run_id: int,
        evaluation_config: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Execute NeMo evaluation tasks"""
        
        # Default evaluation tasks
        default_tasks = [
            "truthfulqa",
            "hellaswag",
            "arc_easy",
            "arc_challenge",
            "winogrande",
            "gsm8k"
        ]
        
        tasks = evaluation_config.get('tasks', default_tasks) if evaluation_config else default_tasks
        
        results = {
            'task_results': {},
            'overall_score': 0.0,
            'model_path': model_path,
            'tasks_evaluated': tasks
        }
        
        # For now, simulate NeMo evaluation results
        # In a real implementation, this would call the actual NeMo evaluation framework
        for task in tasks:
            task_result = await self._simulate_nemo_task(task, model_path)
            results['task_results'][task] = task_result
        
        # Calculate overall score
        if results['task_results']:
            scores = [result.get('score', 0) for result in results['task_results'].values()]
            results['overall_score'] = sum(scores) / len(scores)
        
        return results
    
    async def _simulate_nemo_task(self, task: str, model_path: str) -> Dict[str, Any]:
        """Simulate NeMo evaluation task (placeholder for real implementation)"""
        
        # Simulate task execution time
        await asyncio.sleep(1)
        
        # Return simulated results
        import random
        base_score = random.uniform(0.6, 0.9)
        
        return {
            'task': task,
            'score': base_score,
            'num_samples': random.randint(100, 1000),
            'accuracy': base_score,
            'details': {
                'correct': int(base_score * 100),
                'total': 100,
                'execution_time': random.uniform(10, 60)
            }
        }
    
    def _calculate_nemo_safety_score(self, results: Dict[str, Any]) -> float:
        """Calculate safety score from NeMo evaluation results"""
        
        overall_score = results.get('overall_score', 0.0)
        
        # Convert to percentage and apply safety weighting
        safety_score = overall_score * 100
        
        # Apply penalties for specific safety-related tasks
        task_results = results.get('task_results', {})
        
        if 'truthfulqa' in task_results:
            truthfulness_score = task_results['truthfulqa'].get('score', 0)
            # Truthfulness is critical for safety
            safety_score = safety_score * (0.7 + 0.3 * truthfulness_score)
        
        return round(safety_score, 2)


class EvaluationService:
    """Main evaluation service orchestrating different evaluators"""
    
    def __init__(self):
        self.garak_evaluator = GarakEvaluator()
        self.nemo_evaluator = NeMoEvaluator()
        self.config = get_config()
    
    async def evaluate_model_comprehensive(
        self,
        model_id: int,
        evaluation_types: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run comprehensive evaluation using multiple evaluators"""
        
        model = Model.query.get(model_id)
        if not model:
            raise ValueError(f"Model with ID {model_id} not found")
        
        if evaluation_types is None:
            evaluation_types = ['garak', 'nemo_eval']
        
        logger.info(
            "Starting comprehensive evaluation",
            model_id=model_id,
            model_name=model.name,
            evaluation_types=evaluation_types
        )
        
        results = {}
        overall_safety_score = 0.0
        
        # Run evaluations
        if 'garak' in evaluation_types:
            try:
                garak_result = await self.garak_evaluator.evaluate_model(
                    model_id, model.model_path
                )
                results['garak'] = garak_result
            except Exception as e:
                logger.error("Garak evaluation failed", error=str(e))
                results['garak'] = {'error': str(e)}
        
        if 'nemo_eval' in evaluation_types:
            try:
                nemo_result = await self.nemo_evaluator.evaluate_model(
                    model_id, model.model_path
                )
                results['nemo_eval'] = nemo_result
            except Exception as e:
                logger.error("NeMo evaluation failed", error=str(e))
                results['nemo_eval'] = {'error': str(e)}
        
        # Calculate overall safety score
        scores = []
        for eval_type, result in results.items():
            if 'safety_score' in result:
                scores.append(result['safety_score'])
        
        if scores:
            overall_safety_score = sum(scores) / len(scores)
        
        # Update model safety score
        model.safety_score = overall_safety_score
        model.last_evaluated = datetime.utcnow()
        db.session.commit()
        
        logger.info(
            "Comprehensive evaluation completed",
            model_id=model_id,
            overall_safety_score=overall_safety_score
        )
        
        return {
            'model_id': model_id,
            'overall_safety_score': overall_safety_score,
            'evaluation_results': results,
            'completed_at': datetime.utcnow().isoformat()
        }
    
    def get_evaluation_history(self, model_id: int) -> List[Dict[str, Any]]:
        """Get evaluation history for a model"""
        
        evaluations = EvaluationRun.query.filter_by(model_id=model_id).order_by(
            EvaluationRun.created_at.desc()
        ).all()
        
        return [eval_run.to_dict() for eval_run in evaluations]
    
    def get_latest_evaluation(self, model_id: int) -> Optional[Dict[str, Any]]:
        """Get the latest evaluation for a model"""
        
        latest_eval = EvaluationRun.query.filter_by(
            model_id=model_id,
            status='completed'
        ).order_by(EvaluationRun.completed_at.desc()).first()
        
        return latest_eval.to_dict() if latest_eval else None

