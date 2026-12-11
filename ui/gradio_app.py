#!/usr/bin/env python3
"""
Gradio UI for Voice Studio Factory - Dark theme professional interface.
"""

import os
import json
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import gradio as gr

# Import our modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.cache import CacheManager, setup_cache_environment
from stages.profiler import analyze_voice, VoiceAnalyzer
from stages.designer import design_voice, lock_anchor, VoxCPM2Wrapper, AnchorManager
from stages.converter import convert_singing, ConversionPipeline
from stages.filter import filter_conversion, DualFilterGate
from stages.exporter import export_dataset
from stages.history import HistoryManager, get_history, delete_history_item, delete_all_history

logger = logging.getLogger(__name__)


class VoiceStudioApp:
    """Main application class managing state and operations."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.cache_manager = setup_cache_environment(config)
        
        # State
        self.current_voice_prompt = None
        self.current_characteristics = None
        self.generated_candidates = []
        self.selected_candidate = None
        self.locked_anchor = None
        self.conversion_results = []
        self.accepted_segments = []
        
        # Model instances for memory management
        self.vox_cpm2_wrapper = None
        self.seed_vc_wrapper = None
        
        # Initialize managers
        self.history_manager = HistoryManager(config)
        self.anchor_manager = AnchorManager(config, self.cache_manager)
        
        # Load initial history
        self.refresh_history()
    
    def refresh_history(self) -> Dict[str, List]:
        """Refresh history from disk."""
        history = get_history(self.config)
        self.anchor_history = history.get('anchors', [])
        self.singing_history = history.get('singing', [])
        return history
    
    def get_anchor_choices(self) -> List[str]:
        """Get list of anchor names for dropdown."""
        return [a.name for a in self.anchor_history]
    
    def get_singing_choices(self) -> List[str]:
        """Get list of singing file names for dropdown."""
        return [s.name for s in self.singing_history]
    
    # ==================== STAGE 1: Voice Profiler & Designer ====================
    
    def analyze_voice_file(self, audio_file) -> Tuple[str, Dict[str, Any], str]:
        """Analyze uploaded voice file and generate prompt."""
        if audio_file is None:
            return "Please upload an audio file first.", {}, ""
        
        try:
            logger.info(f"Analyzing voice file: {audio_file}")
            voice_prompt = analyze_voice(audio_file, self.config)
            
            self.current_voice_prompt = voice_prompt
            self.current_characteristics = voice_prompt.characteristics.to_dict()
            
            # Format characteristics for display
            chars = voice_prompt.characteristics
            details = f"""
**Voice Category:** {chars.voice_category}
**Median F0:** {chars.f0_median:.1f} Hz
**F0 Range:** {chars.f0_range_semitones:.1f} semitones
**HNR (mean):** {chars.hnr_mean:.1f} dB
**Jitter (local):** {chars.jitter_local:.4f}
**Shimmer (local):** {chars.shimmer_local:.4f}
**Spectral Centroid:** {chars.spectral_centroid_mean:.0f} Hz
**Spectral Tilt:** {chars.spectral_tilt:.2f}

**Perceptual Scores:**
- Breathiness: {chars.breathiness_score:.2f}
- Roughness: {chars.roughness_score:.2f}
- Warmth: {chars.warmth_score:.2f}
- Airiness: {chars.airiness_score:.2f}

**Confidence:** {voice_prompt.confidence:.2f}
"""
            
            return voice_prompt.prompt_text, self.current_characteristics, details
            
        except Exception as e:
            logger.error(f"Voice analysis failed: {e}")
            return f"Analysis failed: {str(e)}", {}, ""
    
    def generate_candidates(self, prompt_text: str, num_candidates: int) -> Tuple[List, str]:
        """Generate voice candidates from prompt."""
        if not prompt_text or not prompt_text.strip():
            return [], "Please enter a prompt text first."
        
        try:
            logger.info(f"Generating {num_candidates} candidates...")
            
            output_dir = Path(self.config['outputs']['anchors_dir']).parent / "candidates"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            candidates, vox = design_voice(
                prompt_text=prompt_text,
                config=self.config,
                cache_manager=self.cache_manager,
                output_dir=output_dir,
                num_candidates=num_candidates
            )
            
            # Store VoxCPM2 wrapper for memory management (unload before Seed-VC)
            self.vox_cpm2_wrapper = vox
            
            self.generated_candidates = candidates
            
            # Prepare audio files for Gradio gallery
            audio_files = [(c.audio_path, f"Candidate {c.index+1} (seed: {c.seed})") for c in candidates]
            
            status = f"Generated {len(candidates)} candidates. Listen and select one to lock as anchor."
            return audio_files, status
            
        except Exception as e:
            logger.error(f"Candidate generation failed: {e}")
            return [], f"Generation failed: {str(e)}"
    
    def select_candidate(self, evt: gr.SelectData) -> Tuple[str, str]:
        """Handle candidate selection from gallery."""
        if evt.index < len(self.generated_candidates):
            self.selected_candidate = self.generated_candidates[evt.index]
            c = self.selected_candidate
            info = f"""
**Selected Candidate {c.index+1}**
- Seed: {c.seed}
- Duration: {c.duration:.2f}s
- Sample Rate: {c.sample_rate}Hz
- SHA-256: {c.sha256[:16]}...
"""
            return c.audio_path, info
        return None, "No candidate selected"
    
    def lock_anchor(self, prompt_text: str) -> Tuple[str, str, List[str]]:
        """Lock selected candidate as anchor."""
        if self.selected_candidate is None:
            return "No candidate selected!", "", self.get_anchor_choices()
        
        if not self.current_characteristics:
            return "No voice characteristics available!", "", self.get_anchor_choices()
        
        try:
            anchor_data = lock_anchor(
                candidate=self.selected_candidate,
                prompt_text=prompt_text,
                characteristics=self.current_characteristics,
                config=self.config,
                cache_manager=self.cache_manager
            )
            
            self.locked_anchor = anchor_data
            self.refresh_history()
            
            status = f"""
✅ **Anchor Locked Successfully!**

**Anchor Path:** {anchor_data.anchor_path}
**SHA-256:** {anchor_data.sha256}
**Duration:** {anchor_data.duration:.2f}s
**Sample Rate:** {anchor_data.sample_rate}Hz
**Created:** {anchor_data.created_at}

The anchor is now ready for singing conversion.
"""
            
            return status, anchor_data.anchor_path, self.get_anchor_choices()
            
        except Exception as e:
            logger.error(f"Anchor locking failed: {e}")
            return f"Locking failed: {str(e)}", "", self.get_anchor_choices()
    
    # ==================== STAGE 2: Singing Conversion ====================
    
    def run_conversion(
        self,
        source_audio,
        anchor_name: str,
        semitone_shift: float,
        auto_semitone: bool,
        max_passes: int
    ) -> Tuple[List, str]:
        """Run singing conversion pipeline."""
        if source_audio is None:
            return [], "Please upload a source singing audio file."
        
        if not anchor_name:
            return [], "Please select an anchor voice."
        
        # Find anchor data
        anchor_data = None
        for a in self.anchor_history:
            if a.name == anchor_name:
                anchor_data = self.anchor_manager.load_anchor(Path(a.path).parent)
                break
        
        if anchor_data is None:
            return [], f"Anchor not found: {anchor_name}"
        
        try:
            logger.info(f"Starting conversion: {source_audio} -> {anchor_name}")
            
            # ⚠️重要: Free VRAM from VoxCPM2 before loading Seed-VC to prevent OOM on Colab T4
            if self.vox_cpm2_wrapper is not None:
                logger.info("🗑️ Unloading VoxCPM2 from VRAM before loading Seed-VC...")
                self.vox_cpm2_wrapper.unload()
                self.vox_cpm2_wrapper = None
                logger.info("✅ VoxCPM2 unloaded successfully")
            
            results = convert_singing(
                source_path=source_audio,
                anchor_data=anchor_data,
                config=self.config,
                cache_manager=self.cache_manager,
                semitone_shift=semitone_shift if not auto_semitone else None,
                auto_semitone=auto_semitone,
                max_passes=max_passes
            )
            
            self.conversion_results = results
            
            # Prepare for display
            audio_files = [(r.output_path, f"Pass {r.generation_pass} (shift: {r.semitone_shift_applied:.2f}st)") for r in results]
            
            status = f"Conversion complete! Generated {len(results)} passes. Now run filtering."
            return audio_files, status
            
        except Exception as e:
            logger.error(f"Conversion failed: {e}")
            return [], f"Conversion failed: {str(e)}"
    
    def run_filtering(self, source_audio, anchor_name: str) -> Tuple[List, str, List[str]]:
        """Run dual filter gate on conversion results."""
        if not self.conversion_results:
            return [], "No conversion results to filter. Run conversion first.", self.get_singing_choices()
        
        if not anchor_name:
            return [], "Please select an anchor voice.", self.get_singing_choices()
        
        # Find anchor data
        anchor_data = None
        for a in self.anchor_history:
            if a.name == anchor_name:
                anchor_data = self.anchor_manager.load_anchor(Path(a.path).parent)
                break
        
        if anchor_data is None:
            return [], f"Anchor not found: {anchor_name}", self.get_singing_choices()
        
        try:
            logger.info("Running dual filter gate...")
            
            all_accepted = []
            
            for result in self.conversion_results:
                accepted = filter_conversion(
                    conversion_result=result,
                    anchor_path=anchor_data.anchor_path,
                    source_path=source_audio,
                    config=self.config,
                    cache_manager=self.cache_manager
                )
                all_accepted.extend(accepted)
            
            self.accepted_segments = all_accepted
            self.refresh_history()
            
            # Prepare for display
            audio_files = [(s.segment_path, f"Segment {i+1} (anchor_sim: {s.anchor_similarity:.3f})") 
                          for i, s in enumerate(all_accepted)]
            
            status = f"""
✅ **Filtering Complete!**

**Accepted Segments:** {len(all_accepted)}
**Rejected:** {sum(len(self.conversion_results)) - len(all_accepted) if self.conversion_results else 0}

All accepted segments are saved and ready for export.
"""
            
            return audio_files, status, self.get_singing_choices()
            
        except Exception as e:
            logger.error(f"Filtering failed: {e}")
            return [], f"Filtering failed: {str(e)}", self.get_singing_choices()
    
    # ==================== STAGE 3: History & Export ====================
    
    def get_history_display(self, item_type: str) -> List[List]:
        """Get history data for display in dataframe."""
        self.refresh_history()
        
        if item_type == 'anchor':
            items = self.anchor_history
            return [
                [a.name, f"{a.duration:.1f}s", f"{a.sample_rate}Hz", a.sha256[:16]+"...", a.created_at[:19]]
                for a in items
            ]
        else:
            items = self.singing_history
            return [
                [s.name, f"{s.duration:.1f}s", f"{s.sample_rate}Hz", 
                 f"{s.anchor_similarity:.3f}" if s.anchor_similarity else "N/A",
                 f"{s.source_leakage_similarity:.3f}" if s.source_leakage_similarity else "N/A",
                 f"{s.pitch_drift_semitones:.2f}" if s.pitch_drift_semitones else "N/A",
                 s.created_at[:19]]
                for s in items
            ]
    
    def play_history_item(self, item_type: str, name: str) -> Optional[str]:
        """Get audio path for playback."""
        if item_type == 'anchor':
            for a in self.anchor_history:
                if a.name == name:
                    return a.path
        else:
            for s in self.singing_history:
                if s.name == name:
                    return s.path
        return None
    
    def delete_history_item(self, item_type: str, name: str) -> Tuple[str, List[List], List[str]]:
        """Delete a history item."""
        success = delete_history_item(self.config, item_type, name)
        self.refresh_history()
        
        if success:
            status = f"✅ Deleted {item_type}: {name}"
        else:
            status = f"❌ Failed to delete {item_type}: {name}"
        
        if item_type == 'anchor':
            display = self.get_history_display('anchor')
            choices = self.get_anchor_choices()
        else:
            display = self.get_history_display('singing')
            choices = self.get_singing_choices()
        
        return status, display, choices
    
    def delete_all_history(self, item_type: str) -> Tuple[str, List[List], List[str]]:
        """Delete all history of a type."""
        results = delete_all_history(self.config, item_type if item_type != 'all' else None)
        self.refresh_history()
        
        status = f"✅ Deleted all: {results}"
        
        if item_type in ['anchor', 'all']:
            anchor_display = self.get_history_display('anchor')
            anchor_choices = self.get_anchor_choices()
        else:
            anchor_display = []
            anchor_choices = []
        
        if item_type in ['singing', 'all']:
            singing_display = self.get_history_display('singing')
            singing_choices = self.get_singing_choices()
        else:
            singing_display = []
            singing_choices = []
        
        return status, anchor_display, singing_display, anchor_choices, singing_choices
    
    def export_dataset(self, export_name: str) -> Tuple[str, str]:
        """Export accepted segments as dataset."""
        if not self.accepted_segments:
            return "No accepted segments to export. Run filtering first.", ""
        
        if not self.locked_anchor:
            return "No locked anchor. Please lock an anchor first.", ""
        
        try:
            result = export_dataset(
                accepted_segments=self.accepted_segments,
                anchor_data=self.locked_anchor,
                config=self.config,
                export_name=export_name if export_name else None
            )
            
            status = f"""
✅ **Export Complete!**

**Export Directory:** {result['export_dir']}
**ZIP File:** {result['zip_path'] or 'Not created'}
**Segments:** {result['num_segments']}
**Total Duration:** {result['total_duration']:.1f}s
**Sample Rate:** {result['target_sample_rate']}Hz

**Files Created:**
- `wavs/` - {result['num_segments']} WAV files at {result['target_sample_rate']}Hz mono
- `manifest.csv` - Segment metadata
- `report.md` - Statistical report
- `TRAINING_INSTRUCTIONS.md` - Applio/RVC training guide
"""
            
            return status, result.get('zip_path', '')
            
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return f"Export failed: {str(e)}", ""
    
    def get_storage_info(self) -> str:
        """Get storage usage information."""
        usage = self.history_manager.get_storage_usage()
        return f"""
**Storage Usage:**
- Anchors: {usage['anchors']['count']} files ({usage['anchors']['size_mb']:.1f} MB)
- Singing: {usage['singing']['count']} files ({usage['singing']['size_mb']:.1f} MB)
- **Total: {usage['total_mb']:.1f} MB**
"""


def create_gradio_app(config: Dict[str, Any]) -> gr.Blocks:
    """Create the Gradio interface."""
    
    app = VoiceStudioApp(config)
    
    # Custom dark theme CSS
    css = """
    .gradio-container {
        background: #1a1a2e !important;
    }
    .dark .gr-box, .dark .gr-panel, .dark .gr-group, .dark .gr-tabitem {
        background: #16213e !important;
        border-color: #0f3460 !important;
    }
    .dark .gr-button.primary {
        background: #e94560 !important;
        border-color: #e94560 !important;
    }
    .dark .gr-button.primary:hover {
        background: #ff6b6b !important;
    }
    .dark .gr-input, .dark .gr-textarea, .dark .gr-dropdown {
        background: #0f3460 !important;
        border-color: #e94560 !important;
        color: #ffffff !important;
    }
    .dark .gr-dataframe {
        background: #16213e !important;
    }
    .gr-audio {
        background: #0f3460 !important;
    }
    .title-text {
        text-align: center;
        color: #e94560;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.2em;
    }
    .subtitle-text {
        text-align: center;
        color: #aaa;
        font-size: 1.1em;
        margin-bottom: 1em;
    }
    .section-header {
        color: #e94560;
        font-size: 1.3em;
        font-weight: bold;
        border-bottom: 2px solid #e94560;
        padding-bottom: 0.3em;
        margin-top: 1em;
        margin-bottom: 0.5em;
    }
    .status-box {
        background: #0f3460;
        border: 1px solid #e94560;
        border-radius: 8px;
        padding: 1em;
        color: #fff;
        font-family: monospace;
        white-space: pre-wrap;
    }
    """
    
    with gr.Blocks(css=css, title="Voice Studio Factory", theme=gr.themes.Base()) as demo:
        # Header
        gr.HTML('<div class="title-text">🎙️ Voice Studio Factory</div>')
        gr.HTML('<div class="subtitle-text">Professional Singing Voice Conversion Studio</div>')
        
        with gr.Tabs():
            # ==================== TAB 1: Voice Profiler & Anchor ====================
            with gr.TabItem("1. تحليل وتصميم الصوت"):
                gr.HTML('<div class="section-header">📊 Voice Analyzer (مُحلل الخامة)</div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        input_audio = gr.Audio(
                            label="Upload Dry Vocal (صوت جاف معزول)",
                            type="filepath",
                            format="wav"
                        )
                        analyze_btn = gr.Button("🔍 Analyze Voice", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        generated_prompt = gr.Textbox(
                            label="Generated Voice Prompt (قابل للتعديل)",
                            lines=6,
                            placeholder="Voice analysis prompt will appear here..."
                        )
                        analysis_details = gr.Markdown("Upload a dry vocal file and click Analyze.")
                
                gr.HTML('<div class="section-header">🎨 Voice Designer (مُصمم الخامة)</div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        num_candidates = gr.Slider(4, 12, value=8, step=1, label="Number of Candidates")
                        generate_btn = gr.Button("🎵 Generate Candidates", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        generation_status = gr.Markdown("Enter a prompt and click Generate.")
                
                # Candidates Gallery
                candidates_gallery = gr.Gallery(
                    label="Generated Candidates (Click to select)",
                    show_label=True,
                    elem_id="candidates_gallery",
                    columns=4,
                    rows=2,
                    height="auto",
                    allow_preview=True,
                    preview=True
                )
                
                selected_candidate_info = gr.Markdown("No candidate selected.")
                selected_audio = gr.Audio(label="Selected Candidate Preview", type="filepath")
                
                with gr.Row():
                    lock_anchor_btn = gr.Button("🔒 Lock as Anchor", variant="primary", size="lg")
                    lock_status = gr.Markdown("")
                
                # Anchor dropdown for next tab
                anchor_dropdown_1 = gr.Dropdown(
                    label="Available Anchors",
                    choices=app.get_anchor_choices(),
                    interactive=True
                )
                refresh_anchors_1 = gr.Button("🔄 Refresh Anchors")
            
            # ==================== TAB 2: Singing Conversion ====================
            with gr.TabItem("2. استوديو الغناء"):
                gr.HTML('<div class="section-header">🎤 Singing Conversion (تحويل الغناء)</div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        source_singing = gr.Audio(
                            label="Upload Source Singing (غناء المستخدم)",
                            type="filepath",
                            format="wav"
                        )
                        anchor_dropdown_2 = gr.Dropdown(
                            label="Target Anchor",
                            choices=app.get_anchor_choices(),
                            interactive=True
                        )
                        refresh_anchors_2 = gr.Button("🔄 Refresh Anchors")
                        
                        with gr.Row():
                            auto_semitone = gr.Checkbox(label="Auto Semitone Shift", value=True)
                            semitone_shift = gr.Slider(-12, 12, value=0, step=0.5, label="Manual Semitone Shift")
                        
                        max_passes = gr.Slider(1, 5, value=3, step=1, label="Generation Passes")
                        convert_btn = gr.Button("🎵 Convert Singing", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        conversion_status = gr.Markdown("Upload source singing and select anchor.")
                
                # Conversion Results
                conversion_gallery = gr.Gallery(
                    label="Conversion Passes",
                    show_label=True,
                    columns=3,
                    rows=2,
                    height="auto",
                    allow_preview=True
                )
                
                gr.HTML('<div class="section-header">🛡️ Dual Filter Gate (بوابة الفلترة المزدوجة)</div>')
                
                with gr.Row():
                    filter_btn = gr.Button("🔍 Run Filtering", variant="primary", size="lg")
                    filter_status = gr.Markdown("Run conversion first, then click Filter.")
                
                # Filtered Results
                filtered_gallery = gr.Gallery(
                    label="Accepted Segments (Ready for Export)",
                    show_label=True,
                    columns=4,
                    rows=2,
                    height="auto",
                    allow_preview=True
                )
                
                # Anchor dropdown for export tab
                anchor_dropdown_3 = gr.Dropdown(
                    label="Anchor for Export",
                    choices=app.get_anchor_choices(),
                    interactive=True
                )
                refresh_anchors_3 = gr.Button("🔄 Refresh Anchors")
            
            # ==================== TAB 3: History & Export ====================
            with gr.TabItem("3. السجل والتصدير"):
                gr.HTML('<div class="section-header">📚 History Manager (إدارة المخرجات)</div>')
                
                with gr.Tabs():
                    # Anchors History
                    with gr.TabItem("Anchors"):
                        anchors_df = gr.Dataframe(
                            headers=["Name", "Duration", "Sample Rate", "SHA-256", "Created"],
                            label="Anchor History",
                            interactive=False,
                            wrap=True
                        )
                        with gr.Row():
                            anchor_play = gr.Audio(label="Preview", type="filepath")
                            anchor_select = gr.Dropdown(label="Select Anchor", choices=app.get_anchor_choices())
                            play_anchor_btn = gr.Button("▶️ Play")
                            delete_anchor_btn = gr.Button("🗑️ Delete Selected", variant="secondary")
                            delete_all_anchors_btn = gr.Button("🗑️ Delete ALL Anchors", variant="stop")
                        anchor_action_status = gr.Markdown("")
                    
                    # Singing History
                    with gr.TabItem("Singing Outputs"):
                        singing_df = gr.Dataframe(
                            headers=["Name", "Duration", "Sample Rate", "Anchor Sim", "Source Leak", "Pitch Drift", "Created"],
                            label="Singing History",
                            interactive=False,
                            wrap=True
                        )
                        with gr.Row():
                            singing_play = gr.Audio(label="Preview", type="filepath")
                            singing_select = gr.Dropdown(label="Select Segment", choices=app.get_singing_choices())
                            play_singing_btn = gr.Button("▶️ Play")
                            delete_singing_btn = gr.Button("🗑️ Delete Selected", variant="secondary")
                            delete_all_singing_btn = gr.Button("🗑️ Delete ALL Singing", variant="stop")
                        singing_action_status = gr.Markdown("")
                
                # Storage Info
                storage_info = gr.Markdown(app.get_storage_info())
                refresh_storage_btn = gr.Button("🔄 Refresh Storage Info")
                
                gr.HTML('<div class="section-header">📦 Export for Applio/RVC (التصدير للتدريب)</div>')
                
                with gr.Row():
                    export_name = gr.Textbox(
                        label="Export Name (optional)",
                        placeholder="Leave empty for auto-generated name"
                    )
                    export_btn = gr.Button("📦 Export Dataset", variant="primary", size="lg")
                
                export_status = gr.Markdown("Run filtering in Tab 2 first to generate accepted segments.")
                export_zip = gr.File(label="Download ZIP", visible=False)
        
        # ==================== Event Handlers ====================
        
        # Tab 1 Events
        analyze_btn.click(
            fn=app.analyze_voice_file,
            inputs=[input_audio],
            outputs=[generated_prompt, gr.State(), analysis_details]
        )
        
        generate_btn.click(
            fn=app.generate_candidates,
            inputs=[generated_prompt, num_candidates],
            outputs=[candidates_gallery, generation_status]
        )
        
        candidates_gallery.select(
            fn=app.select_candidate,
            inputs=None,
            outputs=[selected_audio, selected_candidate_info]
        )
        
        lock_anchor_btn.click(
            fn=app.lock_anchor,
            inputs=[generated_prompt],
            outputs=[lock_status, gr.State(), anchor_dropdown_1]
        )
        
        refresh_anchors_1.click(
            fn=lambda: gr.update(choices=app.get_anchor_choices()),
            inputs=None,
            outputs=[anchor_dropdown_1]
        )
        
        # Tab 2 Events
        refresh_anchors_2.click(
            fn=lambda: gr.update(choices=app.get_anchor_choices()),
            inputs=None,
            outputs=[anchor_dropdown_2]
        )
        
        convert_btn.click(
            fn=app.run_conversion,
            inputs=[source_singing, anchor_dropdown_2, semitone_shift, auto_semitone, max_passes],
            outputs=[conversion_gallery, conversion_status]
        )
        
        filter_btn.click(
            fn=app.run_filtering,
            inputs=[source_singing, anchor_dropdown_2],
            outputs=[filtered_gallery, filter_status, anchor_dropdown_3]
        )
        
        refresh_anchors_3.click(
            fn=lambda: gr.update(choices=app.get_anchor_choices()),
            inputs=None,
            outputs=[anchor_dropdown_3]
        )
        
        # Tab 3 Events - Anchors
        def load_anchors_df():
            return app.get_history_display('anchor')
        
        def load_singing_df():
            return app.get_history_display('singing')
        
        demo.load(
            fn=load_anchors_df,
            inputs=None,
            outputs=[anchors_df]
        )
        
        demo.load(
            fn=load_singing_df,
            inputs=None,
            outputs=[singing_df]
        )
        
        play_anchor_btn.click(
            fn=app.play_history_item,
            inputs=[gr.State('anchor'), anchor_select],
            outputs=[anchor_play]
        )
        
        delete_anchor_btn.click(
            fn=app.delete_history_item,
            inputs=[gr.State('anchor'), anchor_select],
            outputs=[anchor_action_status, anchors_df, anchor_select]
        )
        
        delete_all_anchors_btn.click(
            fn=app.delete_all_history,
            inputs=[gr.State('anchor')],
            outputs=[anchor_action_status, anchors_df, singing_df, anchor_select, singing_select]
        )
        
        # Tab 3 Events - Singing
        play_singing_btn.click(
            fn=app.play_history_item,
            inputs=[gr.State('singing'), singing_select],
            outputs=[singing_play]
        )
        
        delete_singing_btn.click(
            fn=app.delete_history_item,
            inputs=[gr.State('singing'), singing_select],
            outputs=[singing_action_status, singing_df, singing_select]
        )
        
        delete_all_singing_btn.click(
            fn=app.delete_all_history,
            inputs=[gr.State('singing')],
            outputs=[singing_action_status, anchors_df, singing_df, anchor_select, singing_select]
        )
        
        refresh_storage_btn.click(
            fn=app.get_storage_info,
            inputs=None,
            outputs=[storage_info]
        )
        
        # Export
        export_btn.click(
            fn=app.export_dataset,
            inputs=[export_name],
            outputs=[export_status, export_zip]
        ).then(
            fn=lambda x: gr.update(visible=bool(x)),
            inputs=[export_zip],
            outputs=[export_zip]
        )
    
    return demo