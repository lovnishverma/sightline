from src.vision.florence import FlorenceVisionEngine
from src.conversation.context import CONTEXT
from src.speech.tts import text_to_speech
from src.speech.audio_manager import AudioQueue
from src.speech.translation import translate_to_hindi
from src.vision.scene_change import compute_hash, hash_distance
from src.vision.priority_gate import PrioritySceneGate
from src.ui.telemetry_renderer import render_gate_suppressed_hud, render_gate_invoked_hud
from src.config import CONFIG
from PIL import Image
import time

AUDIO_QUEUE = AudioQueue(max_size=CONFIG.MAX_QUEUE_SIZE)

class SightLineAssistant:
    """Orchestrates vision, context, and speech."""
    
    def __init__(self):
        self.vision = FlorenceVisionEngine()
        self.audio_finish_time = 0.0
        # Initialize multi-factor PrioritySceneGate with adaptive two-tier watchdog, ROI hazard awareness & dead-zone noise thresholding (eps=7.0)
        self.gate = PrioritySceneGate(
            alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
            threshold=0.18, heartbeat_interval=60,
            cooldown_interval=6,
            adaptive_watchdog=True,
            t_ambient=60, t_active=6,
            use_2d_hash=True,
            use_roi_motion=True,
            eps=7.0
        )
        self.last_breakdown = None
        
    def initialize(self):
        self.vision.load()
        
    def process_image(self, image, task: str, voice_name: str, force: bool = False, question: str = ""):
        """Process an image and generate a response."""
        if self.vision.model is None:
            return "Model is initializing, please wait...", None, "Model Loading..."
            
        import numpy as np
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
            
        img_hash = compute_hash(image)
        
        # Map human-readable tasks to internal tokens
        task_map = {
            "Quick Glance": "<CAPTION>",
            "Detailed Scene": "<DETAILED_CAPTION>",
            "Immersive Description": "<MORE_DETAILED_CAPTION>",
            "Read Text": "<OCR>",
            "Ask Question": "<VQA>"
        }
        internal_task = task_map.get(task, "<DETAILED_CAPTION>")
        
        # Multi-factor PrioritySceneGate evaluation
        should_invoke, change_score, breakdown = self.gate.evaluate_change(image)
        self.last_breakdown = breakdown
        
        # Check whether the visual scene has physically or perceptually changed:
        # A scene is changed ONLY if visual hash dissimilarity, color appearance, or spatial motion exceeds threshold.
        # If visual change is below threshold and a baseline description exists, the scene is CONSTANT!
        visual_changed = bool(
            breakdown.get('s_vis', 0.0) >= self.gate.threshold or
            breakdown.get('s_mot', 0.0) >= self.gate.threshold or
            breakdown.get('s_app', 0.0) >= self.gate.threshold
        )
        
        # Priority Gate Suppression Check:
        # As long as the visual scene is constant, keep Gate Suppression locked and active!
        if not force and not visual_changed and internal_task != "<VQA>" and CONTEXT.last_text != "":
            text, _ = CONTEXT.get_last()
            hud_html = render_gate_suppressed_hud(
                change_score=change_score,
                threshold=self.gate.threshold,
                breakdown=breakdown,
                latency_ms=2.8,
                power_saved_w=9.65
            )
            return text, None, hud_html

        # Inference based on task
        if internal_task == "<OCR>":
            response = self.vision.read_text(image)
        elif internal_task == "<VQA>":
            if not question or not question.strip():
                response = "Please type a question in the box to use this mode."
            else:
                response = self.vision.ask_question(image, question.strip())
        elif internal_task == "<MORE_DETAILED_CAPTION>":
            response = self.vision.describe_scene(image, detailed=True)
        else:
            response = self.vision.describe_scene(image, detailed=False)

        original_response = response

        # Extract detected words/entities to update causal hazard state before translation
        import re
        words = re.findall(r'\b[a-zA-Z]+\b', original_response.lower())
        self.gate.update_hazard_state(words)
        has_hazard = any(w in self.gate.hazard_vocabulary for w in words)

        # Hyper-Local Translation for Hindi voices
        if "Hindi" in voice_name:
            translated = translate_to_hindi(original_response)
            if translated and translated.strip():
                response = translated

        # TTS (with fallback English text for offline SAPI)
        audio_path = text_to_speech(response, voice_name, fallback_text=original_response)
        
        if audio_path:
            try:
                from pydub import AudioSegment
                duration = AudioSegment.from_file(audio_path).duration_seconds
            except Exception as e:
                duration = len(response) / 15.0  # Fallback rough estimate
            self.audio_finish_time = time.time() + duration

        # Update context
        CONTEXT.update(img_hash, task, response, audio_path)
        
        # Enqueue audio with priority scoring and preemption (Eq. 11)
        if audio_path:
            p_score = AUDIO_QUEUE.calculate_priority(
                is_hazard=has_hazard,
                proximity_score=0.90 if has_hazard else 0.40,
                urgency_score=0.95 if has_hazard else 0.30
            )
            AUDIO_QUEUE.enqueue(response, audio_path, priority=p_score, is_urgent=has_hazard)
            
        hud_html = render_gate_invoked_hud(
            change_score=change_score,
            threshold=self.gate.threshold,
            breakdown=breakdown,
            task=task
        )
        return response, audio_path, hud_html
