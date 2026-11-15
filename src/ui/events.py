import gradio as gr

def wire_events(demo, components, assistant):
    c = components

    def handle_describe(webcam_img, upload_img, task, voice, question):
        # Prioritize upload image if user supplied one (helpful for sample images / benchmark testing)
        img = upload_img if upload_img is not None else webcam_img
        is_webcam = (upload_img is None) and (webcam_img is not None)
        
        if img is None:
            return gr.update(), gr.update(), f'<div id="sightline-status">Please provide an image or turn on camera.</div>'
            
        import numpy as np
        import cv2
        # If the image came from the webcam, it is horizontally mirrored by Gradio.
        # We un-mirror it so text and spatial relationships are preserved correctly.
        if is_webcam and isinstance(img, np.ndarray):
            img = cv2.flip(img, 1)
            
        text, audio, status = assistant.process_image(img, task, voice, force=True, question=question)
        return text or gr.update(), audio or gr.update(), f'<div id="sightline-status">{status}</div>'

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
        return new_state, gr.update(value=btn_text), f'<div id="sightline-status">{status_msg}</div>'

    c["realtime_btn"].click(
        toggle_rt,
        inputs=[c["rt_state"]],
        outputs=[c["rt_state"], c["realtime_btn"], c["status_bar"]]
    )

    def handle_repeat():
        from src.conversation.context import CONTEXT
        text, audio = CONTEXT.get_last()
        if text:
            return text, audio, f'<div id="sightline-status">Repeating last description...</div>'
        return gr.update(), gr.update(), f'<div id="sightline-status">No previous description to repeat.</div>'

    c["repeat_btn"].click(
        handle_repeat,
        inputs=[],
        outputs=[c["caption_box"], c["audio_player"], c["status_bar"]]
    )

    def handle_stop():
        assistant.audio_finish_time = 0.0
        return False, gr.update(value="Start Realtime (R)"), None, f'<div id="sightline-status">Playback stopped & Realtime paused</div>'

    c["stop_btn"].click(
        handle_stop,
        inputs=[],
        outputs=[c["rt_state"], c["realtime_btn"], c["audio_player"], c["status_bar"]]
    )

    def handle_rt_stream(image, task, voice, question, is_active):
        if is_active is False:
            return gr.update(), gr.update(), f'<div id="sightline-status">Realtime Paused</div>'
        if not is_active:
            is_active = True
            
        if image is None:
            return gr.update(), gr.update(), f'<div id="sightline-status">No Camera</div>'
            
        import numpy as np
        import cv2
        if isinstance(image, np.ndarray):
            image = cv2.flip(image, 1)
            
        text, audio, status = assistant.process_image(image, task, voice, force=False, question=question)
        return text or gr.update(), audio or gr.update(), f'<div id="sightline-status">{status}</div>'

    c["webcam"].stream(
        handle_rt_stream,
        inputs=[c["webcam"], c["task_radio"], c["voice_dropdown"], c["question_box"], c["rt_state"]],
        outputs=[c["caption_box"], c["audio_player"], c["status_bar"]],
        stream_every=3.0
    )
