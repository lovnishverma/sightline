"""
SightLine UI Telemetry Renderer.
Ultra-clean, minimalist, white-theme executive HUD banner for PrioritySceneGate.
Designed for international research publications, white-paper booklets, and modern web UI.
"""
from typing import Dict, Any, Optional

def render_gate_suppressed_hud(
    change_score: float = 0.041,
    threshold: float = 0.180,
    breakdown: Optional[Dict[str, Any]] = None,
    latency_ms: float = 1.4,
    power_saved_w: Optional[float] = None
) -> str:
    """Render a minimalist, executive-tier suppression banner for white theme."""
    max_scale = 0.36
    pct_score = min(100.0, max(3.0, (change_score / max_scale) * 100))
    pct_thresh = min(100.0, max(3.0, (threshold / max_scale) * 100))
    saved_chip = f'<span class="sl-chip">Est. Saved: <strong>~{power_saved_w:.1f}W</strong></span>' if power_saved_w is not None else '<span class="sl-chip">VLM: <strong>Skipped</strong></span>'
    
    return f"""
    <div class="sl-banner sl-banner-suppressed" role="status" aria-live="polite">
        <div class="sl-banner-left">
            <span class="sl-dot sl-dot-amber"></span>
            <span class="sl-title amber">GATE SUPPRESSION ACTIVE</span>
            <span class="sl-tag amber">Redundancy Filtered</span>
            <span class="sl-tag green">VLM Pass Skipped</span>
            <span class="sl-caption">Scene unchanged below threshold • Forward pass bypassed</span>
        </div>
        
        <div class="sl-banner-right">
            <div class="sl-meter-inline">
                <span class="sl-meter-label">&Delta; <strong class="amber">{change_score:.3f}</strong> <span class="sl-meter-sub">/ &tau; {threshold:.3f}</span></span>
                <div class="sl-meter-track">
                    <div class="sl-meter-fill amber" style="width: {pct_score:.1f}%;"></div>
                    <div class="sl-meter-pin" style="left: {pct_thresh:.1f}%;"></div>
                </div>
            </div>
            
            <div class="sl-chips">
                <span class="sl-chip">Gate: <strong>{latency_ms:.1f}ms</strong></span>
                {saved_chip}
                <span class="sl-chip">Context: <strong>Retained</strong></span>
            </div>
        </div>
    </div>
    """

def render_gate_invoked_hud(
    change_score: float = 0.324,
    threshold: float = 0.180,
    breakdown: Optional[Dict[str, Any]] = None,
    task: str = "Detailed Scene",
    latency_ms: float = 385.0
) -> str:
    """Render a minimalist, executive-tier VLM invocation banner for white theme."""
    bd = breakdown or {}
    heartbeat = bd.get('heartbeat_forced', False)
    reason = "Watchdog Paced" if heartbeat else f"Scene Shift (&Delta; {change_score:.3f} &ge; {threshold:.3f})"
    
    max_scale = 0.36
    pct_score = min(100.0, max(3.0, (change_score / max_scale) * 100))
    pct_thresh = min(100.0, max(3.0, (threshold / max_scale) * 100))
    
    return f"""
    <div class="sl-banner sl-banner-invoked" role="status" aria-live="polite">
        <div class="sl-banner-left">
            <span class="sl-dot sl-dot-emerald"></span>
            <span class="sl-title emerald">VLM INVOCATION ACTIVE</span>
            <span class="sl-tag emerald">Scene Change Detected</span>
            <span class="sl-tag blue">{task}</span>
            <span class="sl-caption">{reason} • Synthesizing scene speech</span>
        </div>
        
        <div class="sl-banner-right">
            <div class="sl-meter-inline">
                <span class="sl-meter-label">&Delta; <strong class="emerald">{change_score:.3f}</strong> <span class="sl-meter-sub">/ &tau; {threshold:.3f}</span></span>
                <div class="sl-meter-track">
                    <div class="sl-meter-fill emerald" style="width: {pct_score:.1f}%;"></div>
                    <div class="sl-meter-pin" style="left: {pct_thresh:.1f}%;"></div>
                </div>
            </div>
            
            <div class="sl-chips">
                <span class="sl-chip">Engine: <strong>Florence-2</strong></span>
                <span class="sl-chip">Mode: <strong>ZeroGPU</strong></span>
            </div>
        </div>
    </div>
    """

def render_standard_status(msg: str) -> str:
    """Render clean, neutral operational status for white theme."""
    dot_class = "blue"
    badge = "SYSTEM STATUS"
    
    msg_lower = msg.lower()
    if "speaking" in msg_lower:
        dot_class = "purple"
        badge = "AUDIO PLAYBACK"
    elif "ready" in msg_lower:
        dot_class = "emerald"
        badge = "READY"
    elif "pause" in msg_lower or "stop" in msg_lower:
        dot_class = "amber"
        badge = "PAUSED"
    elif "loading" in msg_lower or "initializing" in msg_lower:
        dot_class = "cyan"
        badge = "INITIALIZING"
    elif "camera" in msg_lower:
        dot_class = "amber"
        badge = "CAMERA INPUT"

    return f"""
    <div class="sl-banner sl-banner-neutral" role="status" aria-live="polite">
        <div class="sl-banner-left">
            <span class="sl-dot sl-dot-{dot_class}"></span>
            <span class="sl-title neutral">{badge}</span>
            <span class="sl-caption" style="margin-left: 8px;">{msg}</span>
        </div>
    </div>
    """

def format_status(status_payload: Any) -> str:
    """Intelligently dispatch to the proper banner renderer."""
    if isinstance(status_payload, dict):
        state = status_payload.get("state", "").upper()
        if "SUPPRESS" in state:
            return render_gate_suppressed_hud(
                change_score=status_payload.get("score", 0.041),
                threshold=status_payload.get("threshold", 0.180),
                breakdown=status_payload.get("breakdown", {}),
                latency_ms=status_payload.get("latency_ms", 1.4),
                power_saved_w=status_payload.get("power_saved_w", None)
            )
        elif "INVOK" in state:
            return render_gate_invoked_hud(
                change_score=status_payload.get("score", 0.324),
                threshold=status_payload.get("threshold", 0.180),
                breakdown=status_payload.get("breakdown", {}),
                task=status_payload.get("task", "Detailed Scene")
            )
        else:
            return render_standard_status(status_payload.get("message", "Ready"))
            
    if isinstance(status_payload, str):
        if "sl-banner" in status_payload:
            return status_payload
        if "gate suppressed" in status_payload.lower():
            import re
            m = re.search(r'change:\s*([\d\.]+)', status_payload)
            score = float(m.group(1)) if m else 0.041
            return render_gate_suppressed_hud(change_score=score)
        if "processed task" in status_payload.lower():
            import re
            m = re.search(r'change:\s*([\d\.]+)', status_payload)
            score = float(m.group(1)) if m else 0.310
            return render_gate_invoked_hud(change_score=score)
        return render_standard_status(status_payload)
        
    return render_standard_status("Ready")
