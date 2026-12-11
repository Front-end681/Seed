#!/usr/bin/env python3
"""
Exporter - Exports accepted segments as Applio/RVC ready dataset.
"""

import os
import json
import logging
import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import csv
import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports
librosa = None
soundfile = None


def _lazy_import_audio_libs():
    """Lazily import audio processing libraries."""
    global librosa, soundfile
    if librosa is None:
        import librosa
    if soundfile is None:
        import soundfile


@dataclass
class ExportManifestEntry:
    """Entry in the dataset manifest."""
    filename: str
    duration: float
    sample_rate: int
    anchor_similarity: float
    source_leakage_similarity: float
    pitch_drift_semitones: float
    sha256: str
    original_source: str
    anchor_used: str
    created_at: str


class DatasetExporter:
    """Exports accepted segments as Applio/RVC training dataset."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.outputs_config = config.get('outputs', {})
        self.exports_dir = Path(self.outputs_config.get('exports_dir', '/content/drive/MyDrive/VoiceFactory/exports'))
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        
        self.audio_config = config.get('audio', {})
        self.target_sample_rate = self.audio_config.get('target_sample_rate', 40000)
    
    def export_dataset(
        self,
        accepted_segments: List['AcceptedSegment'],
        anchor_data: 'AnchorData',
        export_name: str = None,
        create_zip: bool = True
    ) -> Dict[str, Any]:
        """Export accepted segments as dataset."""
        
        if export_name is None:
            export_name = f"dataset_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        
        export_dir = self.exports_dir / export_name
        export_dir.mkdir(parents=True, exist_ok=True)
        
        wav_dir = export_dir / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Exporting {len(accepted_segments)} segments to {export_dir}")
        
        manifest_entries = []
        
        for i, segment in enumerate(accepted_segments):
            # Generate output filename
            out_filename = f"{export_name}_{i:04d}.wav"
            out_path = wav_dir / out_filename
            
            # Resample to 40kHz mono
            self._resample_and_save(segment.segment_path, str(out_path), self.target_sample_rate)
            
            # Verify output
            import soundfile as sf
            info = sf.info(str(out_path))
            
            # Create manifest entry
            entry = ExportManifestEntry(
                filename=out_filename,
                duration=info.duration,
                sample_rate=info.samplerate,
                anchor_similarity=segment.anchor_similarity,
                source_leakage_similarity=segment.source_leakage_similarity,
                pitch_drift_semitones=segment.pitch_drift_semitones,
                sha256=segment.sha256,
                original_source=segment.original_path,
                anchor_used=anchor_data.anchor_path,
                created_at=datetime.utcnow().isoformat() + 'Z'
            )
            
            manifest_entries.append(entry)
            logger.info(f"  Exported: {out_filename} ({info.duration:.2f}s)")
        
        # Write manifest.csv
        manifest_path = export_dir / "manifest.csv"
        self._write_manifest(manifest_path, manifest_entries)
        
        # Write report.md
        report_path = export_dir / "report.md"
        self._write_report(report_path, manifest_entries, anchor_data, export_name)
        
        # Write training instructions
        instructions_path = export_dir / "TRAINING_INSTRUCTIONS.md"
        self._write_instructions(instructions_path, export_name)
        
        # Create ZIP if requested
        zip_path = None
        if create_zip:
            zip_path = self.exports_dir / f"{export_name}.zip"
            self._create_zip(export_dir, zip_path)
            logger.info(f"Created ZIP: {zip_path}")
        
        result = {
            'export_dir': str(export_dir),
            'zip_path': str(zip_path) if zip_path else None,
            'manifest_path': str(manifest_path),
            'report_path': str(report_path),
            'instructions_path': str(instructions_path),
            'num_segments': len(manifest_entries),
            'total_duration': sum(e.duration for e in manifest_entries),
            'target_sample_rate': self.target_sample_rate
        }
        
        logger.info(f"Export complete: {len(manifest_entries)} segments, {result['total_duration']:.1f}s total")
        return result
    
    def _resample_and_save(self, input_path: str, output_path: str, target_sr: int) -> None:
        """Resample audio to target sample rate and save as mono WAV."""
        _lazy_import_audio_libs()
        
        import soundfile as sf
        import librosa
        
        audio, sr = sf.read(input_path)
        
        # Convert to mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        
        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio)) * 0.95
        
        # Save as WAV
        sf.write(output_path, audio.astype(np.float32), target_sr, subtype='PCM_16')
    
    def _write_manifest(self, manifest_path: Path, entries: List[ExportManifestEntry]) -> None:
        """Write manifest.csv."""
        fieldnames = [
            'filename', 'duration', 'sample_rate',
            'anchor_similarity', 'source_leakage_similarity', 'pitch_drift_semitones',
            'sha256', 'original_source', 'anchor_used', 'created_at'
        ]
        
        with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entry in entries:
                writer.writerow(asdict(entry))
    
    def _write_report(self, report_path: Path, entries: List[ExportManifestEntry], 
                      anchor_data: 'AnchorData', export_name: str) -> None:
        """Write report.md."""
        total_duration = sum(e.duration for e in entries)
        avg_anchor_sim = np.mean([e.anchor_similarity for e in entries]) if entries else 0
        avg_source_leak = np.mean([e.source_leakage_similarity for e in entries]) if entries else 0
        avg_pitch_drift = np.mean([abs(e.pitch_drift_semitones) for e in entries]) if entries else 0
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"# Voice Studio Factory - Dataset Export Report\n\n")
            f.write(f"**Export Name:** {export_name}\n")
            f.write(f"**Export Date:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC\n")
            f.write(f"**Anchor Used:** {Path(anchor_data.anchor_path).parent.name}\n")
            f.write(f"**Anchor SHA-256:** {anchor_data.sha256}\n")
            f.write(f"**Anchor Prompt:** {anchor_data.prompt_text}\n\n")
            
            f.write(f"## Summary Statistics\n\n")
            f.write(f"| Metric | Value |\n")
            f.write(f"|--------|-------|\n")
            f.write(f"| Total Segments | {len(entries)} |\n")
            f.write(f"| Total Duration | {total_duration:.2f} seconds |\n")
            if len(entries) > 0:
                f.write(f"| Average Duration | {total_duration/len(entries):.2f} seconds |\n")
            else:
                f.write(f"| Average Duration | 0.00 seconds |\n")
            f.write(f"| Target Sample Rate | {self.target_sample_rate} Hz |\n")
            f.write(f"| Average Anchor Similarity | {avg_anchor_sim:.4f} |\n")
            f.write(f"| Average Source Leakage | {avg_source_leak:.4f} |\n")
            f.write(f"| Average Pitch Drift | {avg_pitch_drift:.2f} semitones |\n\n")
            
            f.write(f"## Segment Details\n\n")
            f.write(f"| # | Filename | Duration (s) | Anchor Sim | Source Leak | Pitch Drift (st) |\n")
            f.write(f"|---|----------|--------------|------------|-------------|------------------|\n")
            
            for i, entry in enumerate(entries):
                f.write(f"| {i+1} | {entry.filename} | {entry.duration:.2f} | "
                        f"{entry.anchor_similarity:.4f} | {entry.source_leakage_similarity:.4f} | "
                        f"{entry.pitch_drift_semitones:.2f} |\n")
            
            f.write(f"\n## Important Notes\n\n")
            f.write(f"⚠️ **Similarity is measured, not guaranteed.** The similarity scores are computed using ")
            f.write(f"ECAPA-TDNN embeddings and represent statistical similarity, not perceptual identity. ")
            f.write(f"Always verify audio quality manually before training.\n\n")
            
            f.write(f"⚠️ **Source leakage threshold:** {self.config.get('models', {}).get('ecapa_tdnn', {}).get('similarity_threshold_source', 0.45)}. ")
            f.write(f"Segments with similarity above this to the source speaker were rejected.\n\n")
            
            f.write(f"⚠️ **Anchor match threshold:** {self.config.get('models', {}).get('ecapa_tdnn', {}).get('similarity_threshold_anchor', 0.70)}. ")
            f.write(f"Only segments meeting this similarity to the anchor were accepted.\n\n")
            
            f.write(f"## Anchor Characteristics\n\n")
            for key, value in anchor_data.characteristics.items():
                f.write(f"- **{key}**: {value}\n")
    
    def _write_instructions(self, instructions_path: Path, export_name: str) -> None:
        """Write TRAINING_INSTRUCTIONS.md for Applio/RVC."""
        with open(instructions_path, 'w', encoding='utf-8') as f:
            f.write(f"# Training Instructions for Applio / RVC v2\n\n")
            f.write(f"## Dataset: {export_name}\n\n")
            f.write(f"This dataset was generated by Voice Studio Factory and is ready for training in Applio or RVC v2.\n\n")
            
            f.write(f"## Step-by-Step Training in Applio\n\n")
            f.write(f"### 1. Prepare the Dataset\n")
            f.write(f"```bash\n# Extract the ZIP file (if using ZIP)\nunzip {export_name}.zip\n\n# Or navigate to the export directory\ncd {export_name}\n```\n\n")
            
            f.write(f"### 2. Open Applio WebUI\n")
            f.write(f"```bash\n# If using Applio locally\npython webui.py\n\n# Or use the provided Colab/remote link\n```\n\n")
            
            f.write(f"### 3. Configure Training\n")
            f.write(f"1. Go to the **Train** tab\n")
            f.write(f"2. **Model Name**: Enter a name for your model (e.g., `{export_name}`)\n")
            f.write(f"3. **Dataset Path**: Set to the `wavs` folder in this export\n")
            f.write(f"   - Example: `/content/{export_name}/wavs`\n")
            f.write(f"4. **Sample Rate**: **{self.target_sample_rate}** (IMPORTANT: Must match!)\n")
            f.write(f"5. **Pitch Extraction**: **RMVPE** (recommended for singing)\n")
            f.write(f"6. **Preprocessing**: Enable **Remove Silence** and **Normalize Volume**\n\n")
            
            f.write(f"### 4. Training Parameters (Recommended)\n")
            f.write(f"| Parameter | Value |\n")
            f.write(f"|-----------|-------|\n")
            f.write(f"| Total Epochs | 100-300 |\n")
            f.write(f"| Save Every N Epochs | 10 |\n")
            f.write(f"| Batch Size | 4-8 (depending on VRAM) |\n")
            f.write(f"| Learning Rate | 0.0001 |\n")
            f.write(f"| Optimizer | AdamW |\n")
            f.write(f"| Scheduler | Cosine Annealing |\n")
            f.write(f"| FP16 | Enabled |\n\n")
            
            f.write(f"### 5. Start Training\n")
            f.write(f"Click **Start Training** and monitor the loss curves.\n\n")
            
            f.write(f"### 6. Model Extraction\n")
            f.write(f"After training completes:\n")
            f.write(f"1. Go to **Model Extract** tab\n")
            f.write(f"2. Select the best epoch (usually lowest validation loss)\n")
            f.write(f"3. Extract as `.pth` file\n")
            f.write(f"4. The index file (`.index`) will be generated automatically\n\n")
            
            f.write(f"### 7. Inference\n")
            f.write(f"Use the extracted `.pth` and `.index` files for inference in Applio.\n\n")
            
            f.write(f"## Important Notes\n\n")
            f.write(f"- **Sample Rate**: This dataset is at **{self.target_sample_rate} Hz**. Make sure Applio is set to this exact rate.\n")
            f.write(f"- **Mono Audio**: All files are mono. Do not enable stereo training.\n")
            f.write(f"- **Quality Check**: Listen to a few samples in the `wavs` folder before training.\n")
            f.write(f"- **Manifest**: Use `manifest.csv` to review segment statistics.\n")
            f.write(f"- **Similarity Disclaimer**: ECAPA similarity scores are statistical measures, not perceptual guarantees.\n\n")
            
            f.write(f"## Troubleshooting\n\n")
            f.write(f"- **OOM Errors**: Reduce batch size, enable gradient checkpointing\n")
            f.write(f"- **Poor Quality**: Increase epochs, check dataset for artifacts\n")
            f.write(f"- **Pitch Issues**: Ensure RMVPE is selected, check semitone shift in inference\n")
            f.write(f"- **Artifacts**: Enable spectrogram loss, increase training time\n\n")
            
            f.write(f"---\n")
            f.write(f"*Generated by Voice Studio Factory on {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC*\n")
    
    def _create_zip(self, source_dir: Path, zip_path: Path) -> None:
        """Create ZIP archive of export directory."""
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
            for file_path in source_dir.rglob('*'):
                if file_path.is_file():
                    arcname = file_path.relative_to(source_dir.parent)
                    zipf.write(file_path, arcname)


def export_dataset(
    accepted_segments: List['AcceptedSegment'],
    anchor_data: 'AnchorData',
    config: Dict[str, Any],
    export_name: str = None
) -> Dict[str, Any]:
    """Convenience function for dataset export."""
    exporter = DatasetExporter(config)
    return exporter.export_dataset(accepted_segments, anchor_data, export_name)