CSS = """
/* ==========================================================================
   SightLine — Pristine White Light Theme
   Clean, Accessible, International Publication Standard
   ========================================================================== */

:root {
    --bg-page: #f8fafc;
    --bg-card: #ffffff;
    --border-card: #e2e8f0;
    --border-hover: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #94a3b8;
    --accent-blue: #2563eb;
    --accent-blue-hover: #1d4ed8;
    --radius-sm: 8px;
    --radius-md: 12px;
}

body, .gradio-container {
    background-color: var(--bg-page) !important;
    color: var(--text-primary) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 16px 24px !important;
}

/* ==========================================================================
   Buttons (White Theme: Crisp Blue & Clean White)
   ========================================================================== */
.gr-button {
    min-height: 48px !important;
    height: 48px !important;
    font-size: 0.98rem !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    border: 1.5px solid var(--border-hover) !important;
    background: #ffffff !important;
    color: var(--text-primary) !important;
    transition: all 0.18s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05) !important;
}

.gr-button:hover {
    background: #f1f5f9 !important;
    border-color: #94a3b8 !important;
    color: #0f172a !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 3px 8px rgba(0, 0, 0, 0.08) !important;
}

.gr-button:focus {
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.25) !important;
}

/* Primary Action Button (Describe) */
.gr-button-primary {
    background: #2563eb !important;
    color: #ffffff !important;
    border: 1px solid #1d4ed8 !important;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28) !important;
}
.gr-button-primary:hover {
    background: #1d4ed8 !important;
    border-color: #1e40af !important;
    color: #ffffff !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.38) !important;
}

/* Status Bar Container */
#sightline-status {
    width: 100%;
    margin: 6px 0 14px 0;
}

/* ==========================================================================
   Minimalist Dynamic Gate Status Banner (White Theme)
   ========================================================================== */
.sl-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 11px 18px;
    border-radius: var(--radius-md);
    background: #ffffff;
    border: 1px solid var(--border-card);
    transition: all 0.25s ease;
    box-sizing: border-box;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}

/* 🛡️ GATE SUPPRESSION (Warm Amber on White) */
.sl-banner-suppressed {
    background: #ffffff;
    border: 1.5px solid #f59e0b;
    box-shadow: 0 4px 16px rgba(245, 158, 11, 0.12);
}

/* ⚡ VLM INVOCATION (Emerald on White) */
.sl-banner-invoked {
    background: #ffffff;
    border: 1.5px solid #10b981;
    box-shadow: 0 4px 16px rgba(16, 185, 129, 0.12);
}

/* Neutral / Ready */
.sl-banner-neutral {
    background: #ffffff;
    border: 1px solid var(--border-card);
}

.sl-banner-left {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.sl-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.sl-dot-amber {
    background: #f59e0b;
    box-shadow: 0 0 6px #f59e0b;
    animation: sl-pulse 2s infinite;
}
.sl-dot-emerald {
    background: #10b981;
    box-shadow: 0 0 6px #10b981;
    animation: sl-pulse 2s infinite;
}
.sl-dot-blue { background: #2563eb; }
.sl-dot-purple { background: #7c3aed; }
.sl-dot-cyan { background: #0284c7; }

@keyframes sl-pulse {
    0%, 100% { opacity: 0.7; transform: scale(0.95); }
    50% { opacity: 1; transform: scale(1.15); }
}

.sl-title {
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.sl-title.amber { color: #b45309; }
.sl-title.emerald { color: #047857; }
.sl-title.neutral { color: #1e293b; }

.sl-tag {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    letter-spacing: 0.02em;
}
.sl-tag.amber { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
.sl-tag.green { background: #dcfce7; color: #15803d; border: 1px solid #86efac; }
.sl-tag.emerald { background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }
.sl-tag.blue { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }

.sl-caption {
    font-size: 0.84rem;
    color: var(--text-secondary);
    margin-left: 4px;
}

.sl-banner-right {
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
}

/* Inline Mini Gauge */
.sl-meter-inline {
    display: flex;
    align-items: center;
    gap: 8px;
}
.sl-meter-label {
    font-size: 0.82rem;
    color: var(--text-secondary);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.sl-meter-label strong.amber { color: #d97706; font-weight: 700; }
.sl-meter-label strong.emerald { color: #059669; font-weight: 700; }
.sl-meter-sub { color: var(--text-muted); font-size: 0.75rem; }

.sl-meter-track {
    position: relative;
    width: 68px;
    height: 7px;
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    overflow: visible;
}
.sl-meter-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.25s ease;
}
.sl-meter-fill.amber { background: #f59e0b; }
.sl-meter-fill.emerald { background: #10b981; }

.sl-meter-pin {
    position: absolute;
    top: -2px;
    bottom: -2px;
    width: 2px;
    background: #ef4444;
    border-radius: 1px;
}

/* Micro Telemetry Chips */
.sl-chips {
    display: flex;
    align-items: center;
    gap: 6px;
}
.sl-chip {
    font-size: 0.76rem;
    color: var(--text-secondary);
    background: #f8fafc;
    padding: 3px 9px;
    border-radius: 6px;
    border: 1px solid var(--border-card);
}
.sl-chip strong { color: var(--text-primary); font-family: ui-monospace, monospace; }

/* Panels, Boxes, Inputs in White Theme */
.gr-box, .gr-panel, .gr-form, .gr-block {
    background-color: #ffffff !important;
    border: 1px solid var(--border-card) !important;
    border-radius: var(--radius-md) !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

input, textarea, select {
    background-color: #ffffff !important;
    color: var(--text-primary) !important;
    border: 1.5px solid var(--border-card) !important;
    border-radius: var(--radius-sm) !important;
}

input:focus, textarea:focus, select:focus {
    border-color: var(--accent-blue) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2) !important;
}

/* Screen reader only */
.sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    border: 0;
}
"""
