import gradio as gr
from src.ui.telemetry_renderer import format_status

def _wrap_status(status_payload) -> str:
    """Format and wrap status in the target status div."""
    rendered = format_status(status_payload)
    return f'<div id="sightline-status" role="status" aria-live="polite">{rendered}</div>'

def wire_events(demo, components, assistant):
    c = components

    def handle_describe(webcam_img, upload_img, task, voice, question):
        # Prioritize upload image if user supplied one
        img = upload_img if upload_img is not None else webcam_img
        is_webcam = (upload_img is None) and (webcam_img is not None)
        
        if img is None:
            return gr.update(), gr.update(), _wrap_status("Please provide an image or turn on camera.")
            
        import numpy as np
        import cv2
        # If the image came from webcam, un-mirror it so spatial relationships are preserved
        if is_webcam and isinstance(img, np.ndarray):
            img = cv2.flip(img, 1)
            
        from src.conversation.context import CONTEXT
        # First-ever inference or explicit question answering requires invocation.
        # Once a baseline description exists, clicking Describe evaluates whether the frame has changed!
        force_mode = True if (not CONTEXT.last_text or task == "Ask Question") else False
        
        text, audio, status = assistant.process_image(img, task, voice, force=force_mode, question=question)
        return text or gr.update(), audio or gr.update(), _wrap_status(status)

    c["describe_btn"].click(
        handle_describe,
        inputs=[c["webcam"], c["upload"], c["task_radio"], c["voice_dropdown"], c["question_box"]],
        outputs=[c["caption_box"], c["audio_player"], c["status_bar"]]
    )

    c["question_box"].submit(
        handle_describe,
        inputs=[c["webcam"], c["upload"], c["task_radio"], c["voice_dropdown"], c["question_box"]],
        outputs=[c["caption_box"], c["audio_player"], c["status_bar"]]
    )

    def toggle_rt(is_active):
        new_state = not is_active
        btn_text = "Stop Realtime (R)" if new_state else "Start Realtime (R)"
        status_msg = "Realtime Started" if new_state else "Realtime Paused"
        return new_state, gr.update(value=btn_text), _wrap_status(status_msg)

    c["realtime_btn"].click(
        toggle_rt,
        inputs=[c["rt_state"]],
        outputs=[c["rt_state"], c["realtime_btn"], c["status_bar"]]
    )

    def handle_repeat():
        from src.conversation.context import CONTEXT
        text, audio = CONTEXT.get_last()
        if text:
            return text, audio, _wrap_status("Repeating last description...")
        return gr.update(), gr.update(), _wrap_status("No previous description to repeat.")

    c["repeat_btn"].click(
        handle_repeat,
        inputs=[],
        outputs=[c["caption_box"], c["audio_player"], c["status_bar"]]
    )

    def handle_stop():
        assistant.audio_finish_time = 0.0
        return False, gr.update(value="Start Realtime (R)"), None, _wrap_status("Playback stopped & Realtime paused")

    c["stop_btn"].click(
        handle_stop,
        inputs=[],
        outputs=[c["rt_state"], c["realtime_btn"], c["audio_player"], c["status_bar"]]
    )

    def handle_rt_stream(image, task, voice, question, is_active):
        if is_active is False:
            return gr.update(), gr.update(), _wrap_status("Realtime Paused")
        if not is_active:
            is_active = True
            
        if image is None:
            return gr.update(), gr.update(), _wrap_status("No Camera")
            
        import numpy as np
        import cv2
        if isinstance(image, np.ndarray):
            image = cv2.flip(image, 1)
            
        text, audio, status = assistant.process_image(image, task, voice, force=False, question=question)
        return text or gr.update(), audio or gr.update(), _wrap_status(status)

    c["webcam"].stream(
        handle_rt_stream,
        inputs=[c["webcam"], c["task_radio"], c["voice_dropdown"], c["question_box"], c["rt_state"]],
        outputs=[c["caption_box"], c["audio_player"], c["status_bar"]],
        stream_every=2.0
    )
