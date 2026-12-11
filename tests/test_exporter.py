#!/usr/bin/env python3
"""
Tests for Stage 3: exporter.py (Dataset Export)
"""

import pytest
import numpy as np
import csv
import json
import zipfile
from pathlib import Path
import tempfile
import soundfile as sf


class TestExportManifestEntry:
    """Tests for ExportManifestEntry dataclass."""
    
    def test_manifest_entry_creation(self):
        """Test ExportManifestEntry creation."""
        from stages.exporter import ExportManifestEntry
        
        entry = ExportManifestEntry(
            filename="dataset_0001.wav",
            duration=4.5,
            sample_rate=40000,
            anchor_similarity=0.85,
            source_leakage_similarity=0.30,
            pitch_drift_semitones=0.5,
            sha256="a" * 64,
            original_source="/path/to/source.wav",
            anchor_used="/path/to/anchor.wav",
            created_at="2024-01-01T00:00:00Z"
        )
        
        assert entry.filename == "dataset_0001.wav"
        assert entry.duration == 4.5
        assert entry.sample_rate == 40000


class TestDatasetExporter:
    """Tests for DatasetExporter class."""
    
    def test_exporter_initialization(self, mock_config):
        """Test DatasetExporter initializes."""
        from stages.exporter import DatasetExporter
        
        exporter = DatasetExporter(mock_config)
        
        assert exporter.exports_dir.exists()
        assert exporter.target_sample_rate == 40000
    
    def test_resample_and_save(self, mock_config, sample_audio_48k, temp_dir):
        """Test resampling and saving."""
        from stages.exporter import DatasetExporter
        
        exporter = DatasetExporter(mock_config)
        output_path = temp_dir / "resampled.wav"
        
        exporter._resample_and_save(sample_audio_48k, str(output_path), 40000)
        
        assert output_path.exists()
        info = sf.info(str(output_path))
        assert info.samplerate == 40000
        assert info.duration > 0
    
    def test_write_manifest(self, mock_config, temp_dir):
        """Test manifest CSV writing."""
        from stages.exporter import DatasetExporter, ExportManifestEntry
        
        exporter = DatasetExporter(mock_config)
        manifest_path = temp_dir / "manifest.csv"
        
        entries = [
            ExportManifestEntry(
                filename="file1.wav", duration=4.0, sample_rate=40000,
                anchor_similarity=0.85, source_leakage_similarity=0.30,
                pitch_drift_semitones=0.5, sha256="a" * 64,
                original_source="/src.wav", anchor_used="/anchor.wav",
                created_at="2024-01-01T00:00:00Z"
            ),
            ExportManifestEntry(
                filename="file2.wav", duration=3.5, sample_rate=40000,
                anchor_similarity=0.90, source_leakage_similarity=0.25,
                pitch_drift_semitones=0.2, sha256="b" * 64,
                original_source="/src.wav", anchor_used="/anchor.wav",
                created_at="2024-01-01T00:00:00Z"
            )
        ]
        
        exporter._write_manifest(manifest_path, entries)
        
        assert manifest_path.exists()
        
        with open(manifest_path, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        assert len(rows) == 2
        assert rows[0]['filename'] == "file1.wav"
        assert rows[1]['filename'] == "file2.wav"
        assert float(rows[0]['anchor_similarity']) == 0.85
    
    def test_write_report(self, mock_config, temp_dir):
        """Test report.md writing."""
        from stages.exporter import DatasetExporter, ExportManifestEntry
        
        exporter = DatasetExporter(mock_config)
        report_path = temp_dir / "report.md"
        
        entries = [
            ExportManifestEntry(
                filename="file1.wav", duration=4.0, sample_rate=40000,
                anchor_similarity=0.85, source_leakage_similarity=0.30,
                pitch_drift_semitones=0.5, sha256="a" * 64,
                original_source="/src.wav", anchor_used="/anchor.wav",
                created_at="2024-01-01T00:00:00Z"
            )
        ]
        
        class MockAnchorData:
            anchor_path = "/anchor.wav"
            sha256 = "abc123"
            prompt_text = "Test prompt"
            characteristics = {"voice_category": "Tenor", "f0_median": 220}
        
        exporter._write_report(report_path, entries, MockAnchorData(), "test_export")
        
        assert report_path.exists()
        content = report_path.read_text()
        assert "Voice Studio Factory - Dataset Export Report" in content
        assert "test_export" in content
        assert "Similarity is measured, not guaranteed" in content
        assert "Tenor" in content
    
    def test_write_instructions(self, mock_config, temp_dir):
        """Test training instructions writing."""
        from stages.exporter import DatasetExporter
        
        exporter = DatasetExporter(mock_config)
        instructions_path = temp_dir / "TRAINING_INSTRUCTIONS.md"
        
        exporter._write_instructions(instructions_path, "my_dataset")
        
        assert instructions_path.exists()
        content = instructions_path.read_text()
        assert "Applio" in content
        assert "RVC" in content
        assert "40000" in content  # Sample rate
        assert "my_dataset" in content
    
    def test_create_zip(self, mock_config, temp_dir):
        """Test ZIP creation."""
        from stages.exporter import DatasetExporter
        
        exporter = DatasetExporter(mock_config)
        
        # Create some test files
        test_dir = temp_dir / "export_test"
        test_dir.mkdir()
        (test_dir / "file1.txt").write_text("content1")
        (test_dir / "file2.txt").write_text("content2")
        
        zip_path = temp_dir / "test.zip"
        exporter._create_zip(test_dir, zip_path)
        
        assert zip_path.exists()
        
        # Verify ZIP contents
        with zipfile.ZipFile(zip_path, 'r') as zf:
            names = zf.namelist()
            assert "export_test/file1.txt" in names or "file1.txt" in names
    
    def test_export_dataset_full(self, mock_config, temp_dir, sample_audio_48k):
        """Test full export dataset flow."""
        from stages.exporter import export_dataset, DatasetExporter
        from stages.filter import AcceptedSegment
        
        # Create accepted segments
        segments = []
        for i in range(3):
            seg_path = temp_dir / f"seg_{i}.wav"
            sf.write(str(seg_path), np.sin(2 * np.pi * 440 * np.linspace(0, 3, 48000 * 3)).astype(np.float32), 48000)
            
            # Compute sha256
            import hashlib
            sha256 = hashlib.sha256(seg_path.read_bytes()).hexdigest()
            
            segments.append(AcceptedSegment(
                segment_path=str(seg_path),
                original_path="/path/to/original.wav",
                start_time=0.0,
                end_time=3.0,
                duration=3.0,
                anchor_similarity=0.85,
                source_leakage_similarity=0.30,
                pitch_drift_semitones=0.5,
                sha256=sha256
            ))
        
        class MockAnchorData:
            anchor_path = "/path/to/anchor.wav"
            sha256 = "abc123def456"
            prompt_text = "Test anchor prompt"
            characteristics = {"voice_category": "Tenor", "f0_median": 220}
        
        result = export_dataset(
            accepted_segments=segments,
            anchor_data=MockAnchorData(),
            config=mock_config,
            export_name="test_export"
        )
        
        assert result['num_segments'] == 3
        assert result['total_duration'] > 0
        assert result['target_sample_rate'] == 40000
        assert Path(result['manifest_path']).exists()
        assert Path(result['report_path']).exists()
        assert Path(result['instructions_path']).exists()
        
        # Verify WAV files exist
        wav_dir = Path(result['export_dir']) / "wavs"
        wav_files = list(wav_dir.glob("*.wav"))
        assert len(wav_files) == 3
        
        # Verify ZIP exists
        assert result['zip_path'] is not None
        assert Path(result['zip_path']).exists()


def test_export_dataset_no_segments(mock_config, temp_dir):
    """Test export with no segments."""
    from stages.exporter import export_dataset
    
    class MockAnchorData:
        anchor_path = "/path/to/anchor.wav"
        sha256 = "abc123"
        prompt_text = "Test"
        characteristics = {}
    
    result = export_dataset(
        accepted_segments=[],
        anchor_data=MockAnchorData(),
        config=mock_config,
        export_name="empty_export"
    )
    
    assert result['num_segments'] == 0
    assert result['total_duration'] == 0