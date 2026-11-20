"""
SightLine Flat Vector Icons Library.
Ultra-clean, modern, accessible SVG flat icons and brand logos.
"""

# SightLine Master Brand Logo (Flat Geometric Shield-Optic Horizon)
SIGHTLINE_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="42" height="42" fill="none">
  <defs>
    <linearGradient id="slGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#3b82f6"/>
      <stop offset="100%" stop-color="#06b6d4"/>
    </linearGradient>
    <linearGradient id="slGlow" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#3b82f6"/>
    </linearGradient>
  </defs>
  <!-- Rounded Squircle Badge Base (White) -->
  <rect x="2" y="2" width="44" height="44" rx="12" fill="#ffffff" stroke="url(#slGrad)" stroke-width="2"/>
  <!-- Optical Eye Contour -->
  <path d="M10 24C13.5 16.5 18.5 13 24 13C29.5 13 34.5 16.5 38 24C34.5 31.5 29.5 35 24 35C18.5 35 13.5 31.5 10 24Z" stroke="url(#slGrad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  <!-- Center Pupil Aperture -->
  <circle cx="24" cy="24" r="5.5" fill="url(#slGlow)"/>
  <circle cx="24" cy="24" r="2.2" fill="#ffffff"/>
  <!-- Horizontal Horizon / SightLine -->
  <line x1="5" y1="24" x2="10" y2="24" stroke="#38bdf8" stroke-width="2.5" stroke-linecap="round"/>
  <line x1="38" y1="24" x2="43" y2="24" stroke="#38bdf8" stroke-width="2.5" stroke-linecap="round"/>
</svg>"""

# Gate Shield Icon (Amber - Redundancy Filtered)
ICON_SHIELD_GATE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
  <path d="M9 12l2 2 4-4"/>
</svg>"""

# VLM Invocation Lightning Bolt (Emerald - Inference Dispatched)
ICON_BOLT_VLM = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#10b981" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>
</svg>"""

# 2D-dHash Visual Scan Icon
ICON_VISUAL_SCAN = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#60a5fa" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>
  <circle cx="12" cy="12" r="3"/>
  <line x1="12" y1="2" x2="12" y2="5"/>
  <line x1="12" y1="19" x2="12" y2="22"/>
</svg>"""

# Color Appearance Palette Icon
ICON_APPEARANCE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#c084fc" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="13.5" cy="6.5" r=".5" fill="#c084fc"/>
  <circle cx="17.5" cy="10.5" r=".5" fill="#c084fc"/>
  <circle cx="8.5" cy="7.5" r=".5" fill="#c084fc"/>
  <circle cx="6.5" cy="12.5" r=".5" fill="#c084fc"/>
  <path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.926 0 1.648-.746 1.648-1.688 0-.437-.18-.835-.437-1.125-.29-.289-.438-.652-.438-1.125a1.64 1.64 0 0 1 1.668-1.668h1.996c3.051 0 5.563-2.512 5.563-5.563C22 6.5 17.5 2 12 2Z"/>
</svg>"""

# ROI Spatial Motion Radar Icon
ICON_MOTION = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2a10 10 0 1 0 10 10"/>
  <path d="M12 6a6 6 0 1 0 6 6"/>
  <circle cx="12" cy="12" r="2"/>
  <line x1="12" y1="12" x2="19" y2="5"/>
</svg>"""

# Hazard State Alert Icon
ICON_HAZARD = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#f43f5e" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
  <line x1="12" y1="9" x2="12" y2="13"/>
  <line x1="12" y1="17" x2="12.01" y2="17"/>
</svg>"""

# Hazard Safe Check Icon
ICON_SAFE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#34d399" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
  <polyline points="22 4 12 14.01 9 11.01"/>
</svg>"""

# Edge Power Battery Energy Icon
ICON_BATTERY_ENERGY = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#fbbf24" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <rect x="2" y="7" width="16" height="10" rx="2" ry="2"/>
  <line x1="22" y1="11" x2="22" y2="13"/>
  <path d="M10 9l-2 3h4l-2 3" stroke="#fbbf24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

# Edge CPU Hardware Chip Icon
ICON_CPU = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#94a3b8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <rect x="4" y="4" width="16" height="16" rx="2"/>
  <rect x="9" y="9" width="6" height="6"/>
  <line x1="9" y1="1" x2="9" y2="4"/>
  <line x1="15" y1="1" x2="15" y2="4"/>
  <line x1="9" y1="20" x2="9" y2="23"/>
  <line x1="15" y1="20" x2="15" y2="23"/>
  <line x1="20" y1="9" x2="23" y2="9"/>
  <line x1="20" y1="15" x2="23" y2="15"/>
  <line x1="1" y1="9" x2="4" y2="9"/>
  <line x1="1" y1="15" x2="4" y2="15"/>
</svg>"""

# Speech / Voice Waveform Icon
ICON_VOICE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#a855f7" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
  <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
  <path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>
</svg>"""

# Camera / Optical Sensor Icon
ICON_CAMERA = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
  <circle cx="12" cy="13" r="4"/>
</svg>"""

# Ready Checkpoint Icon
ICON_READY = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#10b981" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="12" r="10"/>
  <polyline points="12 6 12 12 16 14"/>
</svg>"""

# Pause / Stop Icon
ICON_PAUSE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="12" r="10"/>
  <line x1="10" y1="15" x2="10" y2="9"/>
  <line x1="14" y1="15" x2="14" y2="9"/>
</svg>"""
