#!/usr/bin/env python3
"""
Environment Setup for Voice Studio Factory
Handles Python 3.12 virtual environment creation and package installation.
"""

import os
import sys
import subprocess
import venv
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import shutil

logger = logging.getLogger(__name__)


class EnvironmentSetup:
    """Manages Python 3.12 virtual environment and package installation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.env_config = config.get('environment', {})
        self.python_version = self.env_config.get('python_version', '3.12')
        self.venv_path = Path(self.env_config.get('venv_path', '/content/venv'))
        self.requirements = self.env_config.get('requirements', [])
        
        self.python_executable = self.venv_path / 'bin' / 'python'
        self.pip_executable = self.venv_path / 'bin' / 'pip'
    
    def check_python_version(self) -> bool:
        """Check if Python 3.12 is available."""
        try:
            result = subprocess.run(
                ['python3.12', '--version'],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                logger.info(f"Found Python: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        
        # Try python3
        try:
            result = subprocess.run(
                ['python3', '--version'],
                capture_output=True,
                text=True
            )
            if result.returncode == 0 and '3.12' in result.stdout:
                logger.info(f"Found Python 3.12: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        
        logger.error("Python 3.12 not found")
        return False
    
    def create_venv(self) -> bool:
        """Create Python 3.12 virtual environment."""
        if self.venv_path.exists():
            logger.info(f"Virtual environment already exists at {self.venv_path}")
            return True
        
        logger.info(f"Creating virtual environment at {self.venv_path} with Python {self.python_version}")
        
        try:
            # Use python3.12 explicitly
            result = subprocess.run(
                ['python3.12', '-m', 'venv', str(self.venv_path)],
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                logger.error(f"Failed to create venv: {result.stderr}")
                return False
            
            logger.info("Virtual environment created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Exception creating venv: {e}")
            return False
    
    def upgrade_pip(self) -> bool:
        """Upgrade pip in the virtual environment."""
        logger.info("Upgrading pip...")
        try:
            result = subprocess.run(
                [str(self.pip_executable), 'install', '--upgrade', 'pip', 'setuptools', 'wheel'],
                capture_output=True,
                text=True
            )
            if result.returncode != 0:
                logger.warning(f"Pip upgrade warning: {result.stderr}")
            else:
                logger.info("Pip upgraded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to upgrade pip: {e}")
            return False
    
    def install_requirements(self) -> bool:
        """Install all required packages with visible progress."""
        logger.info("Installing requirements...")
        
        # Core packages first
        core_packages = [
            'torch==2.5.1',
            'torchaudio==2.5.1',
            'numpy==1.26.4',
        ]
        
        # Audio processing packages
        audio_packages = [
            'praat-parselmouth',
            'librosa',
            'soundfile',
        ]
        
        # ML packages
        ml_packages = [
            'speechbrain',
            'huggingface_hub',
        ]
        
        # UI packages
        ui_packages = [
            'gradio',
            'pyyaml',
        ]
        
        all_packages = core_packages + audio_packages + ml_packages + ui_packages
        
        for package in all_packages:
            logger.info(f"Installing {package}...")
            try:
                result = subprocess.run(
                    [str(self.pip_executable), 'install', package],
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    logger.error(f"Failed to install {package}: {result.stderr}")
                    return False
                logger.info(f"✓ {package} installed")
            except Exception as e:
                logger.error(f"Exception installing {package}: {e}")
                return False
        
        logger.info("All requirements installed successfully")
        return True
    
    def verify_installation(self) -> bool:
        """Verify that all packages can be imported."""
        logger.info("Verifying installation...")
        
        test_imports = [
            'torch',
            'torchaudio',
            'numpy',
            'parselmouth',
            'librosa',
            'soundfile',
            'speechbrain',
            'gradio',
            'yaml',
            'huggingface_hub',
        ]
        
        for module in test_imports:
            try:
                result = subprocess.run(
                    [str(self.python_executable), '-c', f'import {module}; print(f"{module} OK")'],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                if result.returncode != 0:
                    logger.error(f"Failed to import {module}: {result.stderr}")
                    return False
                logger.info(f"✓ {module}")
            except subprocess.TimeoutExpired:
                logger.error(f"Timeout importing {module}")
                return False
            except Exception as e:
                logger.error(f"Exception testing {module}: {e}")
                return False
        
        # Check CUDA availability
        try:
            result = subprocess.run(
                [str(self.python_executable), '-c', 'import torch; print(f"CUDA: {torch.cuda.is_available()}"); print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}")'],
                capture_output=True,
                text=True,
                timeout=30
            )
            logger.info(result.stdout.strip())
        except Exception as e:
            logger.warning(f"Could not check CUDA: {e}")
        
        logger.info("All verifications passed")
        return True
    
    def setup(self) -> bool:
        """Run complete environment setup."""
        logger.info("=" * 60)
        logger.info("Voice Studio Factory - Environment Setup")
        logger.info("=" * 60)
        
        if not self.check_python_version():
            logger.error("Python 3.12 is required but not found")
            return False
        
        if not self.create_venv():
            return False
        
        if not self.upgrade_pip():
            return False
        
        if not self.install_requirements():
            return False
        
        if not self.verify_installation():
            return False
        
        logger.info("=" * 60)
        logger.info("Environment setup completed successfully!")
        logger.info("=" * 60)
        return True
    
    def get_python_path(self) -> str:
        """Get the path to the virtual environment Python."""
        return str(self.python_executable)
    
    def run_script(self, script_path: str, args: List[str] = None) -> subprocess.CompletedProcess:
        """Run a Python script using the virtual environment."""
        cmd = [str(self.python_executable), script_path]
        if args:
            cmd.extend(args)
        return subprocess.run(cmd, capture_output=True, text=True)


def setup_environment(config: Dict[str, Any]) -> EnvironmentSetup:
    """Setup environment and return EnvironmentSetup instance."""
    env_setup = EnvironmentSetup(config)
    if not env_setup.setup():
        raise RuntimeError("Environment setup failed")
    return env_setup