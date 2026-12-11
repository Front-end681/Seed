#!/usr/bin/env python3
"""
Voice Studio Factory - Main Entry Point
Launches the Gradio web interface.
"""

import os
import sys
import logging
import yaml
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Add local Seed-VC repository to path
SEED_VC_LOCAL = Path("/content/seed-vc-main/seed-vc-main")
if SEED_VC_LOCAL.exists():
    sys.path.insert(0, str(SEED_VC_LOCAL))
    logger.info(f"Added Seed-VC local path: {SEED_VC_LOCAL}")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def main():
    """Main entry point."""
    logger.info("=" * 60)
    logger.info("Voice Studio Factory - Starting")
    logger.info("=" * 60)
    
    # Load config
    config = load_config()
    
    # Create Gradio app
    from ui.gradio_app import create_gradio_app
    
    logger.info("Creating Gradio interface...")
    demo = create_gradio_app(config)
    
    # Launch configuration from config
    ui_config = config.get('ui', {})
    
    logger.info("Launching Gradio interface...")
    logger.info(f"Share: {ui_config.get('share', True)}")
    logger.info(f"Allowed paths: {ui_config.get('allowed_paths', [])}")
    
    demo.queue(max_size=ui_config.get('max_queue_size', 10)).launch(
        share=ui_config.get('share', True),
        allowed_paths=ui_config.get('allowed_paths', [
            "/content/drive/MyDrive/VoiceFactory",
            "/content"
        ]),
        show_error=True,
        server_name="0.0.0.0",
        server_port=7860
    )


if __name__ == "__main__":
    main()