"""
NYC EMS Dispatch Efficiency & Golden Period — Full-Screen GIS & Floating Tiles Dashboard

Map engine: MapLibre GL (basemap + camera) with a deck.gl overlay, hosted in a small custom
Streamlit component. The camera lives in the browser, so wheel / pinch / drag / double-click zoom,
the +/- buttons, recenter and 2D/3D tilt are instant, eased, and never reset by a Streamlit rerun.
Python only sends the camera a command when it really wants to move it (e.g. you pick another
borough), and only receives a message back when you click a borough on the map.
"""

import hashlib
import json
import math
import tempfile
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import xgboost as xgb

try:
    from streamlit_geolocation import streamlit_geolocation

    HAS_GEOLOC = True
except ImportError:
    HAS_GEOLOC = False

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="NYC EMS Dispatch & Golden Period",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = Path("artifacts")

DEFAULT_BOROUGHS = {
    "MANHATTAN": {
        "label": "Manhattan",
        "lat": 40.7831,
        "lon": -73.9712,
        "open_inc_borough": 72,
        "load_borough_hour": 58,
        "load_city_hour": 215,
        "acs_pop_density_per_sqmi": 74000,
        "acs_pct_no_vehicle": 76.0,
        "is_q1_income": 0,
        "breach_rate_clinical": 0.415,
        "breach_rate_9m": 0.440,
        "median_response_min": 8.9,
    },
    "BROOKLYN": {
        "label": "Brooklyn",
        "lat": 40.6782,
        "lon": -73.9442,
        "open_inc_borough": 78,
        "load_borough_hour": 62,
        "load_city_hour": 215,
        "acs_pop_density_per_sqmi": 39500,
        "acs_pct_no_vehicle": 56.0,
        "is_q1_income": 1,
        "breach_rate_clinical": 0.432,
        "breach_rate_9m": 0.465,
        "median_response_min": 9.4,
    },
    "BRONX": {
        "label": "Bronx",
        "lat": 40.8448,
        "lon": -73.8648,
        "open_inc_borough": 68,
        "load_borough_hour": 55,
        "load_city_hour": 215,
        "acs_pop_density_per_sqmi": 34800,
        "acs_pct_no_vehicle": 62.0,
        "is_q1_income": 1,
        "breach_rate_clinical": 0.468,
        "breach_rate_9m": 0.495,
        "median_response_min": 10.1,
    },
    "QUEENS": {
        "label": "Queens",
        "lat": 40.7282,
        "lon": -73.7949,
        "open_inc_borough": 54,
        "load_borough_hour": 44,
        "load_city_hour": 215,
        "acs_pop_density_per_sqmi": 22000,
        "acs_pct_no_vehicle": 38.0,
        "is_q1_income": 0,
        "breach_rate_clinical": 0.398,
        "breach_rate_9m": 0.450,
        "median_response_min": 9.2,
    },
    "STATEN ISLAND": {
        "label": "Staten Island",
        "lat": 40.5795,
        "lon": -74.1502,
        "open_inc_borough": 22,
        "load_borough_hour": 16,
        "load_city_hour": 215,
        "acs_pop_density_per_sqmi": 8500,
        "acs_pct_no_vehicle": 18.0,
        "is_q1_income": 0,
        "breach_rate_clinical": 0.365,
        "breach_rate_9m": 0.470,
        "median_response_min": 9.6,
    },
}

BOROUGH_POLYGONS = {
    "MANHATTAN": [
        [-74.017, 40.701],
        [-74.012, 40.745],
        [-73.992, 40.775],
        [-73.968, 40.812],
        [-73.944, 40.852],
        [-73.926, 40.878],
        [-73.911, 40.870],
        [-73.934, 40.808],
        [-73.943, 40.782],
        [-73.968, 40.746],
        [-73.975, 40.713],
        [-74.005, 40.700],
        [-74.017, 40.701],
    ],
    "BRONX": [
        [-73.933, 40.806],
        [-73.922, 40.878],
        [-73.910, 40.914],
        [-73.842, 40.905],
        [-73.782, 40.880],
        [-73.788, 40.822],
        [-73.822, 40.804],
        [-73.880, 40.797],
        [-73.926, 40.801],
        [-73.933, 40.806],
    ],
    "BROOKLYN": [
        [-74.041, 40.618],
        [-74.018, 40.656],
        [-73.999, 40.703],
        [-73.960, 40.738],
        [-73.920, 40.706],
        [-73.864, 40.678],
        [-73.868, 40.634],
        [-73.912, 40.584],
        [-73.982, 40.571],
        [-74.036, 40.596],
        [-74.041, 40.618],
    ],
    "QUEENS": [
        [-73.958, 40.742],
        [-73.918, 40.780],
        [-73.850, 40.796],
        [-73.770, 40.795],
        [-73.714, 40.755],
        [-73.710, 40.688],
        [-73.755, 40.632],
        [-73.828, 40.638],
        [-73.864, 40.678],
        [-73.920, 40.708],
        [-73.958, 40.742],
    ],
    "STATEN ISLAND": [
        [-74.256, 40.505],
        [-74.210, 40.562],
        [-74.196, 40.638],
        [-74.076, 40.649],
        [-74.055, 40.604],
        [-74.095, 40.554],
        [-74.165, 40.514],
        [-74.245, 40.498],
        [-74.256, 40.505],
    ],
}

CALL_TYPE_MAP = {
    "CARDBR — Cardiac / Breathing Urgent": ("CARDBR", 2),
    "DIFFBR — Breathing Difficulty": ("DIFFBR", 3),
    "CARD — Cardiac Issue": ("CARD", 3),
    "INJURY — Injury / Trauma": ("INJURY", 5),
    "SICK — General Illness": ("SICK", 6),
}

DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}

MAP_STYLES = {
    "Dark Tactical": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    "Voyager (Detailed)": "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
    "Clean Light": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
}

BOROUGH_FOCUS_ZOOM = 11.4  # zoom used when a borough is chosen from the sidebar / Recenter
HOME_PITCH = 28

# ---------------------------------------------------------
# Map component frontend (MapLibre GL + deck.gl, camera handled in the browser)
# ---------------------------------------------------------
MAP_COMPONENT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NYC EMS Map</title>
<style>
  :root {
    --bg: #0B1120;
    --glass: rgba(15, 23, 42, 0.94);
    --border: rgba(148, 163, 184, 0.24);
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    --fg: #F8FAFC;
    --hover: rgba(148, 163, 184, 0.18);
  }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    overflow: hidden; background: var(--bg);
    overscroll-behavior: none;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  #map { position: absolute; inset: 0; background: var(--bg); }
  .maplibregl-canvas { outline: none; }

  .ctl-wrap {
    position: absolute; z-index: 5;
    right: calc(28vw + 6px); top: 36vh;
    display: flex; flex-direction: column; gap: 10px;
    user-select: none; -webkit-user-select: none;
  }
  .ctl {
    display: flex; flex-direction: column; overflow: hidden;
    background: var(--glass); border: 1px solid var(--border);
    border-radius: 12px; box-shadow: var(--shadow);
    -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  }
  .ctl .sep { height: 1px; background: var(--border); }
  .ctl button {
    width: 42px; height: 40px; padding: 0; margin: 0; border: 0;
    background: transparent; color: var(--fg); cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    font: 700 12px/1 Inter, -apple-system, "Segoe UI", sans-serif;
    touch-action: manipulation; -webkit-tap-highlight-color: transparent;
    transition: background-color 0.18s ease, transform 0.12s ease;
  }
  .ctl button:hover { background: var(--hover); }
  .ctl button:active { transform: scale(0.92); }
  .ctl button:focus-visible { outline: 2px solid #22C55E; outline-offset: -2px; }
  .ctl svg {
    width: 20px; height: 20px; fill: none; stroke: currentColor;
    stroke-width: 2; stroke-linecap: round; stroke-linejoin: round;
  }
  #compassIcon { transition: transform 0.12s linear; }
  #compassIcon path { fill: currentColor; stroke: none; }

  @media (max-width: 1100px) {
    .ctl-wrap { right: 14px; top: auto; bottom: 22vh; }
  }

  .maplibregl-ctrl-attrib { font-size: 10px; }

  #err {
    display: none; position: absolute; z-index: 9; left: 50%; top: 40%;
    transform: translateX(-50%); max-width: 420px; padding: 12px 16px;
    background: var(--glass); color: var(--fg); border: 1px solid var(--border);
    border-radius: 12px; font-size: 13px; text-align: center;
  }
</style>
</head>
<body>
<div id="map"></div>

<div class="ctl-wrap" id="ctlWrap">
  <div class="ctl">
    <button id="zin" title="Zoom in" aria-label="Zoom in">
      <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>
    </button>
    <div class="sep"></div>
    <button id="zout" title="Zoom out" aria-label="Zoom out">
      <svg viewBox="0 0 24 24"><path d="M5 12h14"/></svg>
    </button>
  </div>
  <div class="ctl">
    <button id="home" title="Recenter on selected borough" aria-label="Recenter">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="6.5"/><circle cx="12" cy="12" r="1.8" fill="currentColor" stroke="none"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3"/></svg>
    </button>
    <div class="sep"></div>
    <button id="tilt" title="Toggle 2D / 3D tilt" aria-label="Toggle tilt">3D</button>
    <div class="sep"></div>
    <button id="compass" title="Reset north" aria-label="Reset north">
      <svg id="compassIcon" viewBox="0 0 24 24"><path d="M12 3l4.2 9H7.8z"/><path d="M12 21l-4.2-9h8.4z" opacity="0.4"/></svg>
    </button>
  </div>
</div>
<div id="err"></div>

<script>
(function () {
  'use strict';

  var ML_VER = '3.6.2', DECK_VER = '8.9.36';
  var ML_JS   = ['https://unpkg.com/maplibre-gl@' + ML_VER + '/dist/maplibre-gl.js',
                 'https://cdn.jsdelivr.net/npm/maplibre-gl@' + ML_VER + '/dist/maplibre-gl.js'];
  var ML_CSS  = ['https://unpkg.com/maplibre-gl@' + ML_VER + '/dist/maplibre-gl.css',
                 'https://cdn.jsdelivr.net/npm/maplibre-gl@' + ML_VER + '/dist/maplibre-gl.css'];
  var DECK_JS = ['https://unpkg.com/deck.gl@' + DECK_VER + '/dist.min.js',
                 'https://cdn.jsdelivr.net/npm/deck.gl@' + DECK_VER + '/dist.min.js'];

  var MIN_ZOOM = 8, MAX_ZOOM = 18.5, TILT_3D = 40;
  var easeOut = function (t) { return 1 - Math.pow(1 - t, 3); };
  var easeInOut = function (t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };

  var map = null, overlay = null, libsReady = false, pending = null;
  var lastNonce = null, lastLayersJson = null, lastStyle = null, lastThemeJson = null;
  var state = { selected: null, centers: {}, home: null, theme: {} };
  var zoomTarget = null, storeKey = '', persistTimer = null;

  function $(id) { return document.getElementById(id); }
  function send(type, data) {
    var msg = { isStreamlitMessage: true, type: type };
    for (var k in (data || {})) { msg[k] = data[k]; }
    window.parent.postMessage(msg, '*');
  }
  function setValue(value) { send('streamlit:setComponentValue', { value: value, dataType: 'json' }); }
  function esc(s) {
    return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function showError(msg) {
    var el = $('err'); el.textContent = msg; el.style.display = 'block';
  }

  /* ---------- library loading (unpkg first, jsDelivr fallback) ---------- */
  function loadScript(urls) {
    return new Promise(function (resolve, reject) {
      var i = 0;
      (function next() {
        if (i >= urls.length) { reject(new Error('Could not load ' + urls[0])); return; }
        var s = document.createElement('script');
        s.src = urls[i++]; s.async = false;
        s.onload = function () { resolve(); };
        s.onerror = function () { s.remove(); next(); };
        document.head.appendChild(s);
      })();
    });
  }
  function loadCss(urls) {
    var l = document.createElement('link'), i = 0;
    l.rel = 'stylesheet'; l.href = urls[0];
    l.onerror = function () { if (++i < urls.length) { l.href = urls[i]; } };
    document.head.appendChild(l);
  }

  /* ---------- theme ---------- */
  function applyTheme(t) {
    var r = document.documentElement.style;
    if (t.app_bg) r.setProperty('--bg', t.app_bg);
    if (t.glass_strong) r.setProperty('--glass', t.glass_strong);
    if (t.glass_border) r.setProperty('--border', t.glass_border);
    if (t.glass_shadow) r.setProperty('--shadow', t.glass_shadow);
    if (t.text_primary) r.setProperty('--fg', t.text_primary);
    r.setProperty('--hover', t.is_dark ? 'rgba(148,163,184,0.18)' : 'rgba(15,23,42,0.07)');
  }

  /* ---------- deck.gl layers ---------- */
  function buildLayers(specs) {
    var trans = {
      getFillColor: { duration: 450, easing: easeOut },
      getLineColor: { duration: 450, easing: easeOut },
      getRadius:    { duration: 450, easing: easeOut }
    };
    return specs.map(function (s) {
      var base = Object.assign({
        id: s.id,
        data: s.data,
        pickable: !!s.pickable,
        autoHighlight: !!s.autoHighlight,
        highlightColor: s.highlightColor || [255, 255, 255, 50],
        // Flat, overlapping layers: depth testing only causes z-fighting flicker when tilted.
        parameters: { depthTest: false },
        transitions: trans
      }, s.opts || {});
      if (s.kind === 'polygon') {
        return new deck.PolygonLayer(Object.assign({
          getPolygon: function (d) { return d.polygon; },
          getFillColor: function (d) { return d.fill_color; },
          getLineColor: function (d) { return d.line_color; }
        }, base));
      }
      return new deck.ScatterplotLayer(Object.assign({
        getPosition: function (d) { return [d.lon, d.lat]; },
        getRadius: function (d) { return d.radius; },
        getFillColor: function (d) { return d.color; },
        getLineColor: function (d) { return d.line_color || [255, 255, 255, 180]; }
      }, base));
    });
  }

  function getTooltip(info) {
    var o = info && info.object;
    if (!o || !o.name) return null;
    var t = state.theme || {};
    return {
      html: '<b>' + esc(o.name) + '</b><br/>' + esc(o.metric) +
            '<br/><span style="color:' + (t.tooltip_sub || '#94A3B8') + '">' + esc(o.detail) + '</span>',
      style: {
        backgroundColor: t.tooltip_bg || '#0F172A',
        color: t.tooltip_fg || '#F8FAFC',
        borderRadius: '10px',
        border: '1px solid ' + (t.glass_border || 'rgba(148,163,184,0.24)'),
        padding: '9px 12px',
        fontSize: '12px',
        boxShadow: '0 8px 24px rgba(0,0,0,0.28)'
      }
    };
  }

  function onHover(info) {
    var cv = map && map.getCanvas();
    if (cv) cv.style.cursor = (info && info.object && info.object.borough_key) ? 'pointer' : '';
  }

  function onClick(info) {
    var o = info && info.object;
    if (!o || !o.borough_key) return;
    var key = o.borough_key;
    if (key === state.selected) return;
    var c = state.centers[key];
    // Move instantly on the client; Python only needs to know the new selection.
    if (c) map.easeTo({ center: [c[1], c[0]], duration: 900, easing: easeInOut, essential: true });
    state.selected = key;
    setValue({ borough: key, ts: Date.now() });
  }

  /* ---------- camera ---------- */
  function runCamera(cam) {
    var z = cam.zoom != null ? cam.zoom : map.getZoom();
    map.easeTo({
      center: [cam.lon, cam.lat],
      zoom: Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z)),
      pitch: cam.pitch != null ? cam.pitch : map.getPitch(),
      bearing: cam.bearing != null ? cam.bearing : map.getBearing(),
      duration: cam.duration != null ? cam.duration : 1000,
      easing: easeInOut,
      essential: true
    });
  }

  function stepZoom(delta) {
    var base = (zoomTarget !== null && map.isEasing()) ? zoomTarget : map.getZoom();
    var target = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, base + delta));
    map.easeTo({ zoom: target, duration: 280, easing: easeOut, essential: true });
    zoomTarget = target; // set after easeTo: starting a new ease fires moveend for the old one
  }

  function syncHud() {
    if (!map) return;
    $('compassIcon').style.transform = 'rotate(' + (-map.getBearing()) + 'deg)';
    var label = map.getPitch() > 1 ? '2D' : '3D';
    if ($('tilt').textContent !== label) $('tilt').textContent = label;
  }

  function persist() {
    clearTimeout(persistTimer);
    persistTimer = setTimeout(function () {
      try {
        var c = map.getCenter();
        sessionStorage.setItem(storeKey, JSON.stringify({
          n: lastNonce,
          v: { lng: c.lng, lat: c.lat, zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing() }
        }));
      } catch (e) { /* storage may be unavailable; ignore */ }
    }, 150);
  }

  function bindControls() {
    $('zin').addEventListener('click', function () { stepZoom(+1); });
    $('zout').addEventListener('click', function () { stepZoom(-1); });
    $('home').addEventListener('click', function () {
      var h = state.home;
      if (!h) return;
      map.easeTo({ center: [h.lon, h.lat], zoom: h.zoom, pitch: h.pitch, bearing: 0,
                   duration: 900, easing: easeInOut, essential: true });
    });
    $('tilt').addEventListener('click', function () {
      map.easeTo({ pitch: map.getPitch() > 1 ? 0 : TILT_3D, duration: 600, easing: easeInOut, essential: true });
    });
    $('compass').addEventListener('click', function () {
      map.easeTo({ bearing: 0, duration: 600, easing: easeInOut, essential: true });
    });
  }

  function createMap(cam, styleUrl) {
    storeKey = 'nyc_ems_cam_' + (cam.sid || '');
    var start = {
      lng: cam.lon, lat: cam.lat,
      zoom: cam.zoom != null ? cam.zoom : 11.2,
      pitch: cam.pitch != null ? cam.pitch : 0,
      bearing: 0
    };
    try {
      // If this iframe gets remounted, resume exactly where the user left the camera.
      var saved = JSON.parse(sessionStorage.getItem(storeKey) || 'null');
      if (saved && saved.n === cam.nonce && saved.v) start = saved.v;
    } catch (e) { /* ignore */ }

    map = new maplibregl.Map({
      container: 'map',
      style: styleUrl,
      center: [start.lng, start.lat],
      zoom: start.zoom,
      pitch: start.pitch,
      bearing: start.bearing,
      minZoom: MIN_ZOOM,
      maxZoom: MAX_ZOOM,
      maxPitch: 60,
      renderWorldCopies: false,
      attributionControl: false,
      antialias: true,
      fadeDuration: 120,
      dragRotate: true,
      pitchWithRotate: true
    });
    lastStyle = styleUrl;
    lastNonce = cam.nonce;

    map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-right');
    // Google-Maps-like wheel feel: ~0.45 zoom levels per mouse-wheel notch, eased and inertial.
    map.scrollZoom.setWheelZoomRate(1 / 240);
    map.scrollZoom.setZoomRate(1 / 90);

    overlay = new deck.MapboxOverlay({
      interleaved: false,
      layers: [],
      pickingRadius: 6,
      getTooltip: getTooltip,
      onClick: onClick,
      onHover: onHover
    });
    map.addControl(overlay);

    map.on('pitch', syncHud);
    map.on('rotate', syncHud);
    map.on('moveend', function () { zoomTarget = null; persist(); });
    map.on('error', function (e) {
      if (window.console) console.warn('map:', e && e.error && e.error.message);
    });
    bindControls();
    syncHud();
  }


  /* ---------- pin this iframe to the whole viewport (independent of Streamlit's layout/CSS) ---------- */
  function pinToViewport() {
    try {
      var f = window.frameElement;
      if (!f) return;
      var doc = f.ownerDocument, view = doc.defaultView;
      var important = function (el, prop, val) { el.style.setProperty(prop, val, 'important'); };
      important(f, 'position', 'fixed');
      important(f, 'top', '0'); important(f, 'left', '0'); important(f, 'right', 'auto'); important(f, 'bottom', 'auto');
      important(f, 'width', '100vw'); important(f, 'height', '100vh');
      important(f, 'max-width', 'none'); important(f, 'max-height', 'none');
      important(f, 'z-index', '1'); important(f, 'border', '0'); important(f, 'display', 'block');
      important(f, 'opacity', '1'); important(f, 'pointer-events', 'auto');
      important(f, 'background', 'transparent');

      // Streamlit dims "stale" elements while it reruns; never let that touch the map.
      var box = f.closest ? f.closest('[data-testid="stElementContainer"]') : null;
      if (box) { important(box, 'opacity', '1'); important(box, 'transition', 'none'); }

      // Any ancestor with transform/filter/contain/container-type traps position:fixed inside it
      // (that is what made the map scroll away with the page). Neutralise those.
      for (var el = f.parentElement; el && el !== doc.documentElement; el = el.parentElement) {
        var cs = view.getComputedStyle(el);
        var traps = (cs.transform && cs.transform !== 'none') ||
                    (cs.filter && cs.filter !== 'none') ||
                    (cs.perspective && cs.perspective !== 'none') ||
                    (cs.backdropFilter && cs.backdropFilter !== 'none') ||
                    (cs.contain && /layout|paint|strict|content/.test(cs.contain)) ||
                    (cs.containerType && cs.containerType !== 'normal') ||
                    (cs.willChange && /transform|filter|perspective|contain/.test(cs.willChange)) ||
                    (cs.contentVisibility && cs.contentVisibility !== 'visible');
        if (traps) {
          important(el, 'transform', 'none'); important(el, 'filter', 'none');
          important(el, 'perspective', 'none'); important(el, 'backdrop-filter', 'none');
          important(el, 'contain', 'none'); important(el, 'container-type', 'normal');
          important(el, 'will-change', 'auto'); important(el, 'content-visibility', 'visible');
        }
      }
    } catch (e) { /* cross-origin or sandboxed: the CSS in the parent app is the fallback */ }
  }

  /* ---------- Streamlit render ---------- */
  function apply(a) {
    pinToViewport();
    var cam = JSON.parse(a.cam_json);
    state.theme = JSON.parse(a.theme_json);
    state.selected = a.selected || null;
    state.centers = JSON.parse(a.centers_json || '{}');
    state.home = JSON.parse(a.home_json || 'null');

    if (a.theme_json !== lastThemeJson) { applyTheme(state.theme); lastThemeJson = a.theme_json; }

    if (!map) {
      createMap(cam, a.style_url);
    } else if (a.style_url !== lastStyle) {
      lastStyle = a.style_url;
      map.setStyle(a.style_url, { diff: true });
    }

    // Only touch deck.gl when the layer data really changed.
    if (a.layers_json !== lastLayersJson) {
      lastLayersJson = a.layers_json;
      overlay.setProps({ layers: buildLayers(JSON.parse(a.layers_json)) });
    }

    // Only move the camera when Python explicitly asks (new nonce). Reruns never reset the view.
    if (cam.nonce !== lastNonce) {
      lastNonce = cam.nonce;
      runCamera(cam);
    }
  }

  window.addEventListener('message', function (ev) {
    var d = ev.data;
    if (!d || d.type !== 'streamlit:render') return;
    pending = d.args || {};
    if (libsReady) {
      try { apply(pending); } catch (e) { showError('Map error: ' + e.message); if (window.console) console.error(e); }
    }
  });

  loadCss(ML_CSS);
  Promise.all([loadScript(ML_JS), loadScript(DECK_JS)]).then(function () {
    libsReady = true;
    if (pending) {
      try { apply(pending); } catch (e) { showError('Map error: ' + e.message); if (window.console) console.error(e); }
    }
  }).catch(function () {
    showError('Map libraries could not be loaded. Check your internet connection and reload.');
  });

  pinToViewport();
  setTimeout(pinToViewport, 250);
  setTimeout(pinToViewport, 1200);
  window.addEventListener('resize', pinToViewport);
  send('streamlit:componentReady', { apiVersion: 1 });
})();
</script>
</body>
</html>
"""

THEME_TOKENS = {
    "dark": {
        "app_bg": "#0B1120",
        "glass_bg": "rgba(15, 23, 42, 0.84)",
        "glass_strong": "rgba(15, 23, 42, 0.94)",
        "glass_border": "rgba(148, 163, 184, 0.24)",
        "glass_shadow": "0 12px 32px rgba(0, 0, 0, 0.45)",
        "text_primary": "#F8FAFC",
        "text_secondary": "#94A3B8",
        "text_muted": "#CBD5E1",
        "input_bg": "rgba(30, 41, 59, 0.92)",
        "input_border": "rgba(148, 163, 184, 0.30)",
        "card_inner_bg": "rgba(30, 41, 59, 0.80)",
        "divider": "rgba(148, 163, 184, 0.20)",
        "tab_bg": "rgba(30, 41, 59, 0.85)",
        "tab_fg": "#CBD5E1",
        "pill_slate_bg": "rgba(51, 65, 85, 0.85)",
        "pill_slate_fg": "#E2E8F0",
        "pill_green_bg": "rgba(22, 163, 74, 0.22)",
        "pill_green_fg": "#4ADE80",
        "pill_amber_bg": "rgba(245, 158, 11, 0.22)",
        "pill_amber_fg": "#FBBF24",
        "pill_red_bg": "rgba(239, 68, 68, 0.22)",
        "pill_red_fg": "#F87171",
        "step_bg": "rgba(22, 163, 74, 0.18)",
        "step_border": "rgba(74, 222, 128, 0.35)",
        "step_fg": "#4ADE80",
        "takeaway_bg": "rgba(6, 78, 59, 0.45)",
        "takeaway_border": "rgba(52, 211, 153, 0.35)",
        "takeaway_fg": "#A7F3D0",
        "tooltip_bg": "#0F172A",
        "tooltip_fg": "#F8FAFC",
        "tooltip_sub": "#94A3B8",
        "mpl_bg": "#0F172A",
        "mpl_fg": "#CBD5E1",
        "mpl_spine": "#334155",
    },
    "light": {
        "app_bg": "#E2E8F0",
        "glass_bg": "rgba(255, 255, 255, 0.90)",
        "glass_strong": "rgba(255, 255, 255, 0.96)",
        "glass_border": "rgba(203, 213, 225, 0.90)",
        "glass_shadow": "0 10px 28px rgba(15, 23, 42, 0.14)",
        "text_primary": "#0F172A",
        "text_secondary": "#64748B",
        "text_muted": "#334155",
        "input_bg": "#F8FAFC",
        "input_border": "#CBD5E1",
        "card_inner_bg": "#F8FAFC",
        "divider": "#E2E8F0",
        "tab_bg": "#F1F5F9",
        "tab_fg": "#475569",
        "pill_slate_bg": "#F1F5F9",
        "pill_slate_fg": "#334155",
        "pill_green_bg": "#DCFCE7",
        "pill_green_fg": "#15803D",
        "pill_amber_bg": "#FEF3C7",
        "pill_amber_fg": "#B45309",
        "pill_red_bg": "#FEE2E2",
        "pill_red_fg": "#B91C1C",
        "step_bg": "#DCFCE7",
        "step_border": "#BBF7D0",
        "step_fg": "#15803D",
        "takeaway_bg": "#ECFDF5",
        "takeaway_border": "#A7F3D0",
        "takeaway_fg": "#065F46",
        "tooltip_bg": "#FFFFFF",
        "tooltip_fg": "#0F172A",
        "tooltip_sub": "#475569",
        "mpl_bg": "#FFFFFF",
        "mpl_fg": "#334155",
        "mpl_spine": "#E2E8F0",
    },
}


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_meta():
    """Load trained XGBoost model, feature columns, borough profiles, and study insights."""
    ubj_path = ARTIFACTS_DIR / "xgb_golden_breach.ubj"
    cols_path = ARTIFACTS_DIR / "feature_cols.json"
    prof_path = ARTIFACTS_DIR / "borough_profiles.json"
    ins_path = ARTIFACTS_DIR / "app_insights.json"

    model = None
    if ubj_path.exists() and ubj_path.stat().st_size > 0:
        try:
            clf = xgb.XGBClassifier()
            clf.load_model(str(ubj_path))
            model = clf
        except Exception:
            model = None

    feature_cols = json.loads(cols_path.read_text()) if cols_path.exists() else None

    if prof_path.exists():
        try:
            loaded_prof = json.loads(prof_path.read_text())
            borough_profiles = {**DEFAULT_BOROUGHS, **loaded_prof}
        except Exception:
            borough_profiles = DEFAULT_BOROUGHS
    else:
        borough_profiles = DEFAULT_BOROUGHS

    insights = None
    if ins_path.exists():
        try:
            insights = json.loads(ins_path.read_text())
        except Exception:
            insights = None

    return model, feature_cols, borough_profiles, insights


def nearest_nyc_borough(lat: float, lon: float, profiles: dict) -> str:
    """Find the nearest NYC borough key to the given GPS coordinates."""
    best_b = "MANHATTAN"
    best_dist = float("inf")
    for b_key, p in profiles.items():
        d = math.hypot(lat - p["lat"], lon - p["lon"])
        if d < best_dist:
            best_dist = d
            best_b = b_key
    return best_b


def predict_breach_prob(model, feature_cols, row_dict: dict) -> float:
    """Predict Golden Period breach probability via XGBoost or calibrated heuristic."""
    if model is not None and feature_cols:
        x_row = pd.DataFrame([{c: row_dict.get(c, 0) for c in feature_cols}])
        return float(model.predict_proba(x_row)[0, 1])

    score = -0.55
    score += 0.014 * row_dict.get("open_inc_borough", 60)
    sev = row_dict.get("sev_initial", 4)
    score += 0.14 if sev <= 2 else (-0.08 if sev >= 5 else 0.02)
    score += 0.16 if row_dict.get("is_q1_income", 0) == 1 else 0.0
    score += 0.05 if row_dict.get("wx_adverse", 0) == 1 else 0.0
    if row_dict.get("hour_of_day", 14) in range(12, 19):
        score += 0.18
    prob = 1.0 / (1.0 + math.exp(-score))
    return max(0.05, min(0.95, prob))


def get_dynamic_target_min(sev: int) -> tuple[str, int]:
    """Return the clinical severity tier label and Golden Period target in minutes."""
    if sev <= 2:
        return "Tier 1 · Urgent (Sev 1–2)", 6
    if sev == 3:
        return "Tier 2 · Moderate (Sev 3)", 9
    return "Tier 3 · Standard (Sev 4+)", 15


def render_legend_bar(colors: list[str], left_lbl: str, right_lbl: str) -> None:
    """Render a segmented color scale bar matching the Map Layers panel."""
    segs = "".join(f'<div class="legend-seg" style="background:{c};"></div>' for c in colors)
    st.markdown(
        f"""
        <div class="legend-bar-wrap">
            <div class="legend-bar">{segs}</div>
            <div class="legend-labels"><span>{left_lbl}</span><span>{right_lbl}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def make_organic_contour(
    center_lon: float,
    center_lat: float,
    rx: float,
    ry: float,
    rotation_deg: float = 20.0,
    n_pts: int = 48,
) -> list[list[float]]:
    """Create a smooth organic risk contour polygon ring around (center_lon, center_lat)."""
    rot = math.radians(rotation_deg)
    cos_r, sin_r = math.cos(rot), math.sin(rot)
    ring = []
    for i in range(n_pts + 1):
        theta = (2.0 * math.pi * i) / n_pts
        wobble = 1.0 + 0.11 * math.sin(2.0 * theta + 0.6) + 0.06 * math.cos(3.0 * theta)
        x = rx * wobble * math.cos(theta)
        y = ry * wobble * math.sin(theta)
        lon = center_lon + (x * cos_r - y * sin_r)
        lat = center_lat + (x * sin_r + y * cos_r)
        ring.append([lon, lat])
    return ring


def _json_default(o):
    """Make numpy scalars / arrays JSON-serialisable for the map component."""
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def to_json(obj) -> str:
    return json.dumps(obj, default=_json_default, separators=(",", ":"))


@st.cache_resource
def _map_component_dir(content_hash: str) -> str:
    """Write the map frontend next to the app (or to a temp dir) and return its folder."""
    candidates = [
        Path(__file__).resolve().parent / "_nyc_map_component",
        Path(tempfile.gettempdir()) / "nyc_ems_map_component",
    ]
    last_err = None
    for folder in candidates:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / "index.html"
            if not target.exists() or target.read_text(encoding="utf-8") != MAP_COMPONENT_HTML:
                target.write_text(MAP_COMPONENT_HTML, encoding="utf-8")
            return str(folder)
        except OSError as err:  # read-only folder -> try the next candidate
            last_err = err
    raise RuntimeError(f"Could not write the map component files: {last_err}")


nyc_map_component = components.declare_component(
    "nyc_ems_map",
    path=_map_component_dir(hashlib.md5(MAP_COMPONENT_HTML.encode("utf-8")).hexdigest()),
)


def request_camera(lat, lon, zoom=None, pitch=None, duration=1000) -> None:
    """Ask the browser to glide the camera somewhere. zoom/pitch=None keeps the user's current value."""
    cam = dict(st.session_state["cam"])
    cam.update(
        lat=float(lat),
        lon=float(lon),
        zoom=None if zoom is None else float(zoom),
        pitch=None if pitch is None else float(pitch),
        duration=int(duration),
        nonce=int(cam.get("nonce", 0)) + 1,
    )
    st.session_state["cam"] = cam


# ---------------------------------------------------------
# Load Model, Metadata & Session State Initialization
# ---------------------------------------------------------
model, feature_cols, borough_profiles, insights = load_model_and_meta()

DEFAULTS = {
    "ui_theme": "🌙 Dark",
    "show_layers_panel": True,
    "cam": {
        "lat": DEFAULT_BOROUGHS["MANHATTAN"]["lat"],
        "lon": DEFAULT_BOROUGHS["MANHATTAN"]["lon"],
        "zoom": 11.2,
        "pitch": HOME_PITCH,
        "nonce": 0,
        "duration": 0,
        "sid": uuid.uuid4().hex,
    },
    "skip_camera_once": False,
    "selected_borough": "MANHATTAN",
    "last_synced_borough": "MANHATTAN",
    "last_map_click_ts": None,
    "chk_metro": True,
    "chk_breach": True,
    "sl_breach": 0.65,
    "chk_load": True,
    "sl_load": 0.45,
    "chk_equity": False,
    "sl_equity": 0.50,
    "chk_pins": True,
    "map_basemap": "Dark Tactical",
    "open_inc_slider": int(borough_profiles["MANHATTAN"].get("open_inc_borough", 72)),
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state["selected_borough"] != st.session_state["last_synced_borough"]:
    new_b = st.session_state["selected_borough"]
    st.session_state["open_inc_slider"] = int(borough_profiles[new_b].get("open_inc_borough", 60))
    st.session_state["last_synced_borough"] = new_b
    if st.session_state["skip_camera_once"]:
        # Selection came from a map click: the browser already glided there, don't move it twice.
        st.session_state["skip_camera_once"] = False
    else:
        request_camera(
            borough_profiles[new_b]["lat"], borough_profiles[new_b]["lon"], zoom=BOROUGH_FOCUS_ZOOM
        )


# ---------------------------------------------------------
# UI Callbacks (Theme, Panel Toggle, Layer Reset)
# ---------------------------------------------------------
def on_theme_change():
    if "Dark" in st.session_state["ui_theme"]:
        st.session_state["map_basemap"] = "Dark Tactical"
    else:
        st.session_state["map_basemap"] = "Clean Light"


def toggle_layers_panel():
    st.session_state["show_layers_panel"] = not st.session_state["show_layers_panel"]


def reset_map_layers():
    st.session_state["chk_metro"] = True
    st.session_state["chk_breach"] = True
    st.session_state["sl_breach"] = 0.65
    st.session_state["chk_load"] = True
    st.session_state["sl_load"] = 0.45
    st.session_state["chk_equity"] = False
    st.session_state["sl_equity"] = 0.50
    st.session_state["chk_pins"] = True
    st.session_state["map_basemap"] = (
        "Dark Tactical" if "Dark" in st.session_state["ui_theme"] else "Clean Light"
    )


# ---------------------------------------------------------
# Theme-Aware CSS (Smooth Easing + Unobstructed Map Pan/Zoom)
# ---------------------------------------------------------
is_dark = "Dark" in st.session_state["ui_theme"]
T = THEME_TOKENS["dark" if is_dark else "light"]

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        --ease-fluid: cubic-bezier(0.22, 1, 0.36, 1);
        --app-bg: {T['app_bg']};
        --glass-bg: {T['glass_bg']};
        --glass-strong: {T['glass_strong']};
        --glass-border: {T['glass_border']};
        --glass-shadow: {T['glass_shadow']};
        --text-primary: {T['text_primary']};
        --text-secondary: {T['text_secondary']};
        --text-muted: {T['text_muted']};
        --input-bg: {T['input_bg']};
        --input-border: {T['input_border']};
        --card-inner-bg: {T['card_inner_bg']};
        --divider: {T['divider']};
        --tab-bg: {T['tab_bg']};
        --tab-fg: {T['tab_fg']};
        --pill-slate-bg: {T['pill_slate_bg']};
        --pill-slate-fg: {T['pill_slate_fg']};
        --pill-green-bg: {T['pill_green_bg']};
        --pill-green-fg: {T['pill_green_fg']};
        --pill-amber-bg: {T['pill_amber_bg']};
        --pill-amber-fg: {T['pill_amber_fg']};
        --pill-red-bg: {T['pill_red_bg']};
        --pill-red-fg: {T['pill_red_fg']};
        --step-bg: {T['step_bg']};
        --step-border: {T['step_border']};
        --step-fg: {T['step_fg']};
        --takeaway-bg: {T['takeaway_bg']};
        --takeaway_border: {T['takeaway_border']};
        --takeaway-fg: {T['takeaway_fg']};
    }}

    @keyframes softPulse {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(255, 255, 255, 0.65); opacity: 1; }}
        50%      {{ box-shadow: 0 0 0 6px rgba(255, 255, 255, 0); opacity: 0.75; }}
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .stApp {{
        background-color: var(--app-bg) !important;
        color: var(--text-primary) !important;
        transition: background-color 0.55s var(--ease-fluid), color 0.4s var(--ease-fluid);
    }}

    header[data-testid="stHeader"] {{
        background: transparent !important;
        z-index: 60 !important;
        pointer-events: none !important;
    }}
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] a,
    div[data-testid="collapsedControl"],
    div[data-testid="collapsedControl"] button,
    div[data-testid="stExpandSidebarButton"],
    div[data-testid="stExpandSidebarButton"] button,
    div[data-testid="stSidebarCollapseButton"] button {{
        pointer-events: auto !important;
        background: var(--glass-strong) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 10px !important;
        box-shadow: var(--glass-shadow) !important;
        transition: transform 0.35s var(--ease-fluid), background-color 0.4s var(--ease-fluid) !important;
    }}
    header[data-testid="stHeader"] button svg,
    div[data-testid="collapsedControl"] svg,
    div[data-testid="stExpandSidebarButton"] svg,
    div[data-testid="stSidebarCollapseButton"] svg {{
        fill: var(--text-primary) !important;
        color: var(--text-primary) !important;
    }}

    /* Let wheel/pinch zoom and drag pass through empty layout containers */
    div[data-testid="stAppViewContainer"],
    section[data-testid="stMain"],
    div[data-testid="stMainBlockContainer"],
    .block-container,
    div[data-testid="stVerticalBlock"],
    div[data-testid="stHorizontalBlock"],
    div[data-testid="stColumn"],
    div[data-testid="stElementContainer"],
    div[data-testid="stLayoutWrapper"],
    div[data-testid="stMarkdownContainer"] {{
        pointer-events: none !important;
    }}

    div[data-testid="stColumn"] {{
        transition: flex 0.5s var(--ease-fluid), width 0.5s var(--ease-fluid);
    }}

    .block-container {{
        padding: 0.75rem 1.2rem 1rem 1.2rem !important;
        max-width: 100% !important;
    }}

    /* Map = custom component iframe pinned to the whole viewport, behind the floating UI.
       (The iframe also pins itself from inside via JS, in case Streamlit wraps it in a container
       that traps position:fixed.) */
    iframe[title$="nyc_ems_map"] {{
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        z-index: 1 !important;
        border: 0 !important;
        display: block !important;
        background: transparent !important;
        opacity: 1 !important;
        pointer-events: auto !important;
        touch-action: none !important;
    }}
    /* Streamlit dims "stale" elements during every rerun - that made the map flash. Never dim it. */
    div[data-testid="stElementContainer"]:has(iframe[title$="nyc_ems_map"]) {{
        opacity: 1 !important;
        transition: none !important;
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }}

    div[data-testid="stHorizontalBlock"],
    div[data-testid="stExpander"],
    div[data-testid="stButton"],
    .top-header-card,
    .emerald-hero-card,
    .kpi-card {{
        position: relative !important;
        z-index: 20 !important;
    }}

    .top-header-card, .top-header-card *,
    .emerald-hero-card, .emerald-hero-card *,
    .kpi-card, .kpi-card *,
    div[data-testid="stButton"], div[data-testid="stButton"] *,
    div[data-testid="stExpander"], div[data-testid="stExpander"] *,
    section[data-testid="stSidebar"], section[data-testid="stSidebar"] *,
    div[data-testid="stToast"], div[data-testid="stToast"] *,
    [data-baseweb="popover"], [data-baseweb="popover"] * {{
        pointer-events: auto !important;
    }}

    section[data-testid="stSidebar"] {{
        background-color: var(--glass-strong) !important;
        backdrop-filter: blur(18px) saturate(140%);
        -webkit-backdrop-filter: blur(18px) saturate(140%);
        border-right: 1px solid var(--glass-border) !important;
        z-index: 70 !important;
        transition: background-color 0.45s var(--ease-fluid), border-color 0.45s var(--ease-fluid), transform 0.45s var(--ease-fluid);
    }}

    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] [data-testid="stTickBarMin"],
    section[data-testid="stSidebar"] [data-testid="stTickBarMax"],
    div[data-testid="stExpander"] label,
    div[data-testid="stExpander"] p,
    div[data-testid="stExpander"] li,
    div[data-testid="stExpander"] h4 {{
        color: var(--text-primary) !important;
        transition: color 0.35s var(--ease-fluid);
    }}

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    div[data-testid="stExpander"] .saas-card-sub {{
        color: var(--text-secondary) !important;
    }}

    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    div[data-testid="stExpander"] [data-baseweb="select"] > div {{
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
        color: var(--text-primary) !important;
        border-radius: 10px !important;
        transition: border-color 0.35s var(--ease-fluid), background-color 0.4s var(--ease-fluid);
    }}
    section[data-testid="stSidebar"] [data-baseweb="select"] svg,
    div[data-testid="stExpander"] [data-baseweb="select"] svg,
    div[data-testid="stExpander"] summary svg {{
        fill: var(--text-secondary) !important;
    }}

    div.stButton > button[kind="secondary"] {{
        background: var(--glass-strong) !important;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        color: var(--text-primary) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        box-shadow: var(--glass-shadow) !important;
        transition: transform 0.35s var(--ease-fluid), border-color 0.35s var(--ease-fluid), background-color 0.4s var(--ease-fluid), box-shadow 0.35s var(--ease-fluid) !important;
    }}
    div.stButton > button[kind="secondary"]:hover {{
        transform: translateY(-2px);
        border-color: #22C55E !important;
    }}
    div.stButton > button[kind="secondary"]:active {{
        transform: translateY(0) scale(0.97);
    }}
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #16A34A 0%, #22C55E 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 18px rgba(22, 163, 74, 0.30) !important;
        transition: transform 0.35s var(--ease-fluid), box-shadow 0.35s var(--ease-fluid) !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 24px rgba(22, 163, 74, 0.42) !important;
    }}

    .sidebar-brand {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.25rem 0 0.85rem 0;
        border-bottom: 1px solid var(--divider);
        margin-bottom: 0.85rem;
    }}
    .brand-icon {{
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #16A34A 0%, #22C55E 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        color: #FFFFFF;
        box-shadow: 0 4px 14px rgba(22, 163, 74, 0.35);
        flex-shrink: 0;
    }}
    .brand-text-title {{
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.2;
    }}
    .brand-text-sub {{
        font-size: 0.74rem;
        color: var(--text-secondary);
        font-weight: 500;
    }}

    .step-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--step-fg);
        background: var(--step-bg);
        border: 1px solid var(--step-border);
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }}

    .top-header-card {{
        background: var(--glass-bg);
        backdrop-filter: blur(18px) saturate(140%);
        -webkit-backdrop-filter: blur(18px) saturate(140%);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 0.7rem 1.15rem;
        box-shadow: var(--glass-shadow);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.7rem;
        margin-bottom: 0.75rem;
        transition: background-color 0.5s var(--ease-fluid), border-color 0.5s var(--ease-fluid), box-shadow 0.5s var(--ease-fluid);
    }}
    .top-header-left {{
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }}
    .top-header-title {{
        font-size: 1.18rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        margin: 0;
    }}
    .top-header-sub {{
        font-size: 0.79rem;
        color: var(--text-secondary);
        margin: 0.1rem 0 0 0;
    }}
    .top-header-pills {{
        display: flex;
        align-items: center;
        gap: 0.42rem;
        flex-wrap: wrap;
    }}

    .saas-card-header {{
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0 0 0.2rem 0;
    }}
    .saas-card-sub {{
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin: 0 0 0.6rem 0;
    }}

    .emerald-hero-card {{
        background: linear-gradient(135deg, rgba(22, 163, 74, 0.92) 0%, rgba(34, 197, 94, 0.90) 100%);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 16px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 12px 28px rgba(22, 163, 74, 0.30);
        margin-bottom: 0.7rem;
        transition: transform 0.45s var(--ease-fluid), box-shadow 0.45s var(--ease-fluid), background 0.55s var(--ease-fluid);
    }}
    .emerald-hero-card:hover {{ transform: translateY(-2px); }}
    .emerald-hero-card.risk-high {{
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.92) 0%, rgba(239, 68, 68, 0.90) 100%);
        box-shadow: 0 12px 28px rgba(220, 38, 38, 0.34);
    }}
    .emerald-hero-card.risk-mod {{
        background: linear-gradient(135deg, rgba(217, 119, 6, 0.92) 0%, rgba(245, 158, 11, 0.90) 100%);
        box-shadow: 0 12px 28px rgba(217, 119, 6, 0.34);
    }}
    .emerald-hero-label {{
        display: flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.94;
    }}
    .live-dot {{
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: #FFFFFF;
        display: inline-block;
        animation: softPulse 2.8s var(--ease-fluid) infinite;
    }}
    .emerald-hero-value {{
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.1;
        margin: 0.22rem 0 0.28rem 0;
    }}
    .emerald-hero-foot {{
        font-size: 0.78rem;
        opacity: 0.95;
        line-height: 1.35;
    }}

    .kpi-card {{
        background: var(--glass-bg);
        backdrop-filter: blur(18px) saturate(140%);
        -webkit-backdrop-filter: blur(18px) saturate(140%);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 0.85rem 1rem;
        box-shadow: var(--glass-shadow);
        margin-bottom: 0.7rem;
        transition: transform 0.45s var(--ease-fluid), border-color 0.4s var(--ease-fluid), background-color 0.5s var(--ease-fluid), box-shadow 0.45s var(--ease-fluid);
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        border-color: rgba(34, 197, 94, 0.45);
    }}
    .kpi-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.3rem;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--text-secondary);
    }}
    .kpi-value {{
        font-size: 1.42rem;
        font-weight: 800;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.74rem;
        color: var(--text-secondary);
        margin-top: 0.2rem;
    }}
    .kpi-note {{
        background: var(--card-inner-bg);
        border: 1px solid var(--divider);
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
        margin-top: 0.6rem;
        font-size: 0.76rem;
        color: var(--text-muted);
        line-height: 1.4;
        transition: background-color 0.5s var(--ease-fluid);
    }}

    .pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        transition: background-color 0.4s var(--ease-fluid), color 0.4s var(--ease-fluid);
    }}
    .pill-green {{ background: var(--pill-green-bg); color: var(--pill-green-fg); }}
    .pill-amber {{ background: var(--pill-amber-bg); color: var(--pill-amber-fg); }}
    .pill-red   {{ background: var(--pill-red-bg); color: var(--pill-red-fg); }}
    .pill-slate {{ background: var(--pill-slate-bg); color: var(--pill-slate-fg); }}

    .legend-bar-wrap {{ margin: 0.15rem 0 0.3rem 0; }}
    .legend-bar {{
        display: flex;
        height: 9px;
        border-radius: 6px;
        overflow: hidden;
        border: 1px solid var(--divider);
    }}
    .legend-seg {{ flex: 1; }}
    .legend-labels {{
        display: flex;
        justify-content: space-between;
        font-size: 0.67rem;
        color: var(--text-secondary);
        margin-top: 0.16rem;
        font-weight: 500;
    }}

    .tier-card {{
        background: var(--card-inner-bg);
        border: 1px solid var(--glass-border);
        border-top: 4px solid #16A34A;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        height: 100%;
        transition: transform 0.35s var(--ease-fluid);
    }}
    .tier-card:hover {{ transform: translateY(-2px); }}
    .tier-card.tier-1 {{ border-top-color: #EF4444; }}
    .tier-card.tier-2 {{ border-top-color: #F59E0B; }}
    .tier-card.tier-3 {{ border-top-color: #16A34A; }}

    .takeaway-banner {{
        background: var(--takeaway-bg);
        border: 1px solid var(--takeaway-border);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        color: var(--takeaway-fg);
        font-size: 0.88rem;
    }}

    div[data-testid="stMetric"] {{
        background: var(--card-inner-bg);
        border: 1px solid var(--glass-border);
        padding: 0.85rem 1rem;
        border-radius: 12px;
    }}
    div[data-testid="stMetric"] label {{ color: var(--text-secondary) !important; font-weight: 600 !important; }}
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{ color: var(--text-primary) !important; font-weight: 700 !important; }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.45rem;
        background: var(--tab-bg);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid var(--glass-border);
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 0.45rem 0.95rem;
        font-weight: 600;
        font-size: 0.84rem;
        color: var(--tab-fg) !important;
        transition: background-color 0.3s var(--ease-fluid), color 0.3s var(--ease-fluid);
    }}
    .stTabs [aria-selected="true"] {{
        background-color: #16A34A !important;
        color: #FFFFFF !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{ display: none; }}

    div[data-testid="stExpander"] {{
        background: var(--glass-bg) !important;
        backdrop-filter: blur(18px) saturate(140%);
        -webkit-backdrop-filter: blur(18px) saturate(140%);
        border: 1px solid var(--glass-border) !important;
        border-radius: 16px !important;
        box-shadow: var(--glass-shadow);
        overflow: hidden;
        transition: background-color 0.5s var(--ease-fluid), border-color 0.5s var(--ease-fluid);
    }}
    div[data-testid="stExpander"] summary {{
        font-weight: 700 !important;
        color: var(--text-primary) !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar Controls (Appearance + Sequential Steps 1 -> 4)
# ---------------------------------------------------------
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="brand-icon">🚑</div>
        <div>
            <div class="brand-text-title">EMS Dispatch Studio</div>
            <div class="brand-text-sub">NYC Golden Period Analytics</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.radio(
    "Theme",
    ["🌙 Dark", "☀️ Light"],
    horizontal=True,
    key="ui_theme",
    on_change=on_theme_change,
    label_visibility="collapsed",
)

st.sidebar.markdown('<span class="step-badge">Step 1 · Location</span>', unsafe_allow_html=True)
location_mode = st.sidebar.radio(
    "Choose how to set location",
    ["Select a Borough", "Auto-Detect Location"],
    label_visibility="collapsed",
)

detected_msg = None
selected_borough = st.session_state["selected_borough"]
user_coords = None

if location_mode == "Auto-Detect Location":
    if HAS_GEOLOC:
        loc = streamlit_geolocation()
        if loc and loc.get("latitude") is not None and loc.get("longitude") is not None:
            lat = float(loc["latitude"])
            lon = float(loc["longitude"])
            user_coords = (lat, lon)
            selected_borough = nearest_nyc_borough(lat, lon, borough_profiles)
            if st.session_state["selected_borough"] != selected_borough:
                st.session_state["selected_borough"] = selected_borough
                st.session_state["last_synced_borough"] = selected_borough
                st.session_state["open_inc_slider"] = int(
                    borough_profiles[selected_borough].get("open_inc_borough", 60)
                )
                request_camera(lat, lon, zoom=12.0)
            detected_msg = (
                f"Detected ({lat:.4f}, {lon:.4f}) → "
                f"**{borough_profiles[selected_borough]['label']}**"
            )
        else:
            st.sidebar.caption("Tap the location button above and allow location permission.")
    else:
        st.sidebar.caption("Location button unavailable; pick a borough or click the map.")

borough_keys = list(DEFAULT_BOROUGHS.keys())
borough_labels = [borough_profiles[k]["label"] for k in borough_keys]
default_idx = borough_keys.index(selected_borough) if selected_borough in borough_keys else 0

chosen_label = st.sidebar.selectbox(
    "Borough (or click any metro area on map)",
    borough_labels,
    index=default_idx,
)
chosen_key = borough_keys[borough_labels.index(chosen_label)]
if chosen_key != st.session_state["selected_borough"]:
    st.session_state["selected_borough"] = chosen_key
    st.session_state["open_inc_slider"] = int(borough_profiles[chosen_key].get("open_inc_borough", 60))
    st.session_state["last_synced_borough"] = chosen_key
    request_camera(
        borough_profiles[chosen_key]["lat"], borough_profiles[chosen_key]["lon"], zoom=BOROUGH_FOCUS_ZOOM
    )
    selected_borough = chosen_key

if detected_msg:
    st.sidebar.success(detected_msg)

st.sidebar.divider()
st.sidebar.markdown('<span class="step-badge">Step 2 · Call & Urgency</span>', unsafe_allow_html=True)
call_choice = st.sidebar.selectbox("Call Type", list(CALL_TYPE_MAP.keys()))
call_code, default_sev = CALL_TYPE_MAP[call_choice]
sev_initial = st.sidebar.slider("Severity (1 = Most Urgent, 8 = Least)", 1, 8, default_sev)

st.sidebar.divider()
st.sidebar.markdown('<span class="step-badge">Step 3 · Time & Weather</span>', unsafe_allow_html=True)
hour_of_day = st.sidebar.slider("Hour of Day", 0, 23, 17)
is_weekend = st.sidebar.toggle("Weekend", value=False)
weather_cond = st.sidebar.selectbox(
    "Weather Condition",
    ["Clear", "Rain", "Snow", "Freezing precip", "Mixed"],
)
wx_adverse = 0 if weather_cond == "Clear" else 1
temperature_c = st.sidebar.slider(
    "Temperature (°C)",
    -12.0,
    38.0,
    4.0 if weather_cond in ["Snow", "Freezing precip"] else 16.0,
    step=0.5,
)

prof = borough_profiles[selected_borough]

st.sidebar.divider()
st.sidebar.markdown('<span class="step-badge">Step 4 · System Load</span>', unsafe_allow_html=True)
open_inc_borough = st.sidebar.slider(
    "Active Open Incidents in Borough",
    5,
    180,
    key="open_inc_slider",
)

# ---------------------------------------------------------
# Compute Live Prediction
# ---------------------------------------------------------
tier_name, target_mins = get_dynamic_target_min(sev_initial)
row_input = {
    "open_inc_borough": open_inc_borough,
    "load_borough_hour": max(1, int(round(open_inc_borough * 0.8))),
    "load_city_hour": int(prof.get("load_city_hour", 215)),
    "sev_initial": sev_initial,
    "hour_of_day": hour_of_day,
    "day_of_week": 5 if is_weekend else 2,
    "is_weekend": int(is_weekend),
    "temperature_c": temperature_c,
    "wx_adverse": wx_adverse,
    "acs_pop_density_per_sqmi": prof.get("acs_pop_density_per_sqmi", 35000),
    "acs_pct_no_vehicle": prof.get("acs_pct_no_vehicle", 50.0),
    "is_q1_income": prof.get("is_q1_income", 0),
}

breach_prob = predict_breach_prob(model, feature_cols, row_input)
if breach_prob >= 0.55:
    risk_label = "High Breach Risk"
    pill_class = "pill-red"
    hero_risk_class = "risk-high"
elif breach_prob >= 0.38:
    risk_label = "Moderate Breach Risk"
    pill_class = "pill-amber"
    hero_risk_class = "risk-mod"
else:
    risk_label = "Lower Breach Risk"
    pill_class = "pill-green"
    hero_risk_class = ""

model_mode_label = "XGBoost Model Active" if model is not None else "Calibrated Heuristic Mode"

# ---------------------------------------------------------
# Top Floating Workspace Bar
# ---------------------------------------------------------
st.markdown(
    f"""
    <div class="top-header-card">
        <div class="top-header-left">
            <div class="brand-icon">🚑</div>
            <div>
                <h1 class="top-header-title">NYC EMS Dispatch Efficiency &amp; Golden Period</h1>
                <p class="top-header-sub">
                    Scroll or pinch to zoom, drag to pan, double-click to zoom in, and click any NYC borough on the map.
                </p>
            </div>
        </div>
        <div class="top-header-pills">
            <span class="pill pill-slate">📍 {prof['label']}</span>
            <span class="pill pill-slate">🕒 {hour_of_day:02d}:00 · {'Weekend' if is_weekend else 'Weekday'}</span>
            <span class="pill pill-slate">🌤 {weather_cond} ({temperature_c:.1f}°C)</span>
            <span class="pill {pill_class}">● {risk_label}</span>
            <span class="pill pill-green">✓ {model_mode_label}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Floating Overlay Grid: Collapsible Left Panel | Open Map | Right KPIs + Zoom
# ---------------------------------------------------------
panel_open = st.session_state["show_layers_panel"]
col_widths = [0.92, 1.85, 0.98] if panel_open else [0.34, 2.43, 0.98]
col_layers, col_open_map, col_kpis = st.columns(col_widths, gap="medium")

with col_layers:
    toggle_label = "✕ Close Panel" if panel_open else "🗺️ Layers"
    st.button(
        toggle_label,
        key="btn_toggle_layers_panel",
        type="secondary",
        use_container_width=True,
        on_click=toggle_layers_panel,
        help="Open or close the left Map Layers panel",
    )

    if panel_open:
        with st.expander("🗺️ Map Layers", expanded=True):
            st.markdown(
                '<div class="saas-card-sub">Configure clickable metro zones, risk contours, and basemap.</div>',
                unsafe_allow_html=True,
            )

            st.checkbox("Clickable NYC Metro Borough Zones", key="chk_metro")

            st.checkbox("Golden Period Breach Contours", key="chk_breach")
            render_legend_bar(
                ["#FEF08A", "#FACC15", "#FB923C", "#EA580C", "#DC2626"],
                "Low Risk",
                "Severe Risk",
            )
            st.slider(
                "Opacity (Breach Contours)",
                0.1,
                1.0,
                step=0.05,
                label_visibility="collapsed",
                key="sl_breach",
            )

            st.checkbox("Borough System Load Intensity", key="chk_load")
            render_legend_bar(
                ["#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8", "#0F172A"],
                "Light Load",
                "Peak Load",
            )
            st.slider(
                "Opacity (System Load)",
                0.1,
                1.0,
                step=0.05,
                label_visibility="collapsed",
                key="sl_load",
            )

            st.checkbox("Neighbourhood Income Equity Gap", key="chk_equity")
            render_legend_bar(
                ["#22C55E", "#A3E635", "#FACC15", "#EC4899", "#9D174D"],
                "Lower Gap",
                "Q1 High Gap",
            )
            st.slider(
                "Opacity (Equity Gap)",
                0.1,
                1.0,
                step=0.05,
                label_visibility="collapsed",
                key="sl_equity",
            )

            st.checkbox("Borough Dispatch Markers & GPS Pin", key="chk_pins")
            st.selectbox("Basemap Style", list(MAP_STYLES.keys()), key="map_basemap")

            b_reset, b_apply = st.columns(2)
            with b_reset:
                st.button(
                    "Reset",
                    type="secondary",
                    use_container_width=True,
                    on_click=reset_map_layers,
                )
            with b_apply:
                if st.button("Apply", type="primary", use_container_width=True):
                    st.toast(f"Viewing {prof['label']} · {st.session_state['map_basemap']}", icon="🗺️")

layer_metro = st.session_state["chk_metro"]
layer_breach = st.session_state["chk_breach"]
op_breach = float(st.session_state["sl_breach"])
layer_load = st.session_state["chk_load"]
op_load = float(st.session_state["sl_load"])
layer_equity = st.session_state["chk_equity"]
op_equity = float(st.session_state["sl_equity"])
layer_pins = st.session_state["chk_pins"]
basemap_choice = st.session_state["map_basemap"]

with col_open_map:
    st.markdown('<div style="height:52vh; pointer-events:none;"></div>', unsafe_allow_html=True)

with col_kpis:
    st.markdown(
        f"""
        <div class="emerald-hero-card {hero_risk_class}">
            <div class="emerald-hero-label">
                <span class="live-dot"></span>
                Live Golden Period Breach Risk · {prof['label']}
            </div>
            <div class="emerald-hero-value">{breach_prob:.1%}</div>
            <div class="emerald-hero-foot">
                {risk_label} for <b>{call_code}</b> (Sev {sev_initial}) under {open_inc_borough} active incidents.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    typical_wait = float(prof.get("median_response_min", 9.3))
    wait_pill = "pill-red" if typical_wait > target_mins else "pill-green"
    wait_diff = typical_wait - target_mins
    wait_tag = f"+{wait_diff:.1f}m over" if wait_diff > 0 else f"{abs(wait_diff):.1f}m under"

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Golden Window Target</span>
                <span class="pill pill-green">Clinical</span>
            </div>
            <div class="kpi-value">{target_mins} min</div>
            <div class="kpi-sub">{tier_name}</div>
            <hr style="border:none; border-top:1px solid var(--divider); margin:0.55rem 0;" />
            <div class="kpi-top">
                <span class="kpi-label">Typical Borough Wait</span>
                <span class="pill {wait_pill}">{wait_tag}</span>
            </div>
            <div class="kpi-value">{typical_wait:.1f} min</div>
            <div class="kpi-sub">Historical median response in {prof['label']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    load_pill = (
        "pill-red" if open_inc_borough >= 85 else ("pill-amber" if open_inc_borough >= 55 else "pill-green")
    )
    load_status = "High Load" if open_inc_borough >= 85 else ("Elevated" if open_inc_borough >= 55 else "Normal")

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Active System Load</span>
                <span class="pill {load_pill}">{load_status}</span>
            </div>
            <div class="kpi-value">{open_inc_borough}</div>
            <div class="kpi-sub">Open incidents · Citywide ~{int(prof.get('load_city_hour', 215))}/hr</div>
            <div class="kpi-note">
                <b style="color:var(--text-primary);">Plain-English Note:</b> Active load ({open_inc_borough}) drives delay risk more strongly than {weather_cond.lower()} weather ({temperature_c:.1f}°C).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# Full-Screen Interactive Map (browser-side camera = Google-Maps-style zoom & pan)
# ---------------------------------------------------------
map_layers = []

if layer_metro:
    metro_rows = []
    for b_key, poly in BOROUGH_POLYGONS.items():
        b_info = borough_profiles[b_key]
        is_sel = b_key == selected_borough
        r_val = breach_prob if is_sel else float(b_info.get("breach_rate_clinical", 0.42))
        metro_rows.append(
            {
                "borough_key": b_key,
                "name": f"{b_info['label']} Metro Area",
                "metric": f"Breach Risk: {r_val:.1%} · Wait: {b_info.get('median_response_min', 9.3):.1f}m",
                "detail": "Selected borough" if is_sel else "Click to select this borough",
                "polygon": poly,
                "fill_color": (
                    [34, 197, 94, 58]
                    if is_sel
                    else ([148, 163, 184, 28] if is_dark else [51, 65, 85, 24])
                ),
                "line_color": (
                    [34, 197, 94, 230]
                    if is_sel
                    else ([148, 163, 184, 130] if is_dark else [71, 85, 105, 130])
                ),
            }
        )
    map_layers.append(
        {
            "kind": "polygon",
            "id": "metro_zones",
            "data": metro_rows,
            "pickable": True,
            "autoHighlight": True,
            "highlightColor": [34, 197, 94, 90],
            "opts": {"stroked": True, "filled": True, "getLineWidth": 120, "lineWidthMinPixels": 2},
        }
    )

if layer_breach:
    contour_rows = []
    scale = 0.85 + 0.65 * breach_prob
    c_lon = user_coords[1] if user_coords else prof["lon"]
    c_lat = user_coords[0] if user_coords else prof["lat"]

    alpha_outer = int(255 * op_breach * 0.48)
    alpha_mid = int(255 * op_breach * 0.64)
    alpha_core = int(255 * op_breach * 0.82)

    contour_specs = [
        ("Outer Risk Zone", 0.048 * scale, 0.028 * scale, [250, 204, 21, alpha_outer], [250, 204, 21, 220]),
        ("Elevated Risk Zone", 0.032 * scale, 0.018 * scale, [249, 115, 22, alpha_mid], [249, 115, 22, 235]),
        ("Core Breach Hotspot", 0.016 * scale, 0.009 * scale, [220, 38, 38, alpha_core], [239, 68, 68, 250]),
    ]
    for zone_name, rx, ry, fill_col, line_col in contour_specs:
        contour_rows.append(
            {
                "borough_key": selected_borough,
                "name": f"{prof['label']} · {zone_name}",
                "metric": f"{breach_prob:.1%} predicted breach risk",
                "detail": f"{open_inc_borough} open incidents · {target_mins}m window",
                "polygon": make_organic_contour(c_lon, c_lat, rx, ry, rotation_deg=24.0),
                "fill_color": fill_col,
                "line_color": line_col,
            }
        )

    map_layers.append(
        {
            "kind": "polygon",
            "id": "risk_contours",
            "data": contour_rows,
            "pickable": True,
            "opts": {"stroked": True, "filled": True, "getLineWidth": 80, "lineWidthMinPixels": 1.5},
        }
    )

if layer_load:
    load_rows = []
    alpha_l = int(255 * op_load * 0.62)
    for b_key, b_info in borough_profiles.items():
        inc_val = open_inc_borough if b_key == selected_borough else int(b_info.get("open_inc_borough", 50))
        intensity = min(1.0, inc_val / 120.0)
        load_rows.append(
            {
                "borough_key": b_key,
                "name": f"{b_info['label']} · System Load",
                "metric": f"{inc_val} active incidents",
                "detail": f"Hourly load: {b_info.get('load_borough_hour', 45)}/hr · Click to select",
                "lon": b_info["lon"],
                "lat": b_info["lat"],
                "radius": 1800 + int(inc_val * 22),
                "color": [
                    int(59 * (1 - intensity) + 15 * intensity),
                    int(130 * (1 - intensity) + 45 * intensity),
                    int(246 * (1 - intensity) + 180 * intensity),
                    alpha_l,
                ],
            }
        )
    map_layers.append(
        {
            "kind": "scatter",
            "id": "load_intensity",
            "data": load_rows,
            "pickable": True,
            "autoHighlight": True,
            "opts": {},
        }
    )

if layer_equity:
    eq_rows = []
    alpha_e = int(255 * op_equity * 0.68)
    for b_key, b_info in borough_profiles.items():
        is_q1 = int(b_info.get("is_q1_income", 0))
        eq_rows.append(
            {
                "borough_key": b_key,
                "name": f"{b_info['label']} · Equity Context",
                "metric": "Lower-Income Q1 Profile" if is_q1 else "Non-Q1 Income Profile",
                "detail": f"No-vehicle households: {b_info.get('acs_pct_no_vehicle', 50):.0f}% · Click to select",
                "lon": b_info["lon"],
                "lat": b_info["lat"],
                "radius": 3200 if is_q1 else 2100,
                "color": [236, 72, 153, alpha_e] if is_q1 else [34, 197, 94, alpha_e],
            }
        )
    map_layers.append(
        {
            "kind": "scatter",
            "id": "equity_gap",
            "data": eq_rows,
            "pickable": True,
            "autoHighlight": True,
            "opts": {
                "stroked": True,
                "getLineColor": [255, 255, 255, 180],
                "lineWidthMinPixels": 1,
            },
        }
    )

if layer_pins:
    pin_rows = []
    for b_key, b_info in borough_profiles.items():
        is_sel = b_key == selected_borough
        r_val = breach_prob if is_sel else float(b_info.get("breach_rate_clinical", 0.42))
        pin_rows.append(
            {
                "borough_key": b_key,
                "name": b_info["label"],
                "metric": f"Breach Risk: {r_val:.1%}",
                "detail": f"Typical Wait: {b_info.get('median_response_min', 9.3):.1f} min · Click to focus",
                "lon": b_info["lon"],
                "lat": b_info["lat"],
                "radius": 950 if is_sel else 680,
                "color": [22, 163, 74, 245] if is_sel else [255, 255, 255, 235],
                "line_color": [255, 255, 255, 255] if is_sel else [15, 23, 42, 220],
            }
        )
    if user_coords:
        pin_rows.append(
            {
                "borough_key": selected_borough,
                "name": "Detected GPS Location",
                "metric": f"Nearest: {prof['label']}",
                "detail": f"({user_coords[0]:.4f}, {user_coords[1]:.4f})",
                "lon": user_coords[1],
                "lat": user_coords[0],
                "radius": 1100,
                "color": [245, 158, 11, 250],
                "line_color": [255, 255, 255, 255],
            }
        )
    map_layers.append(
        {
            "kind": "scatter",
            "id": "borough_pins",
            "data": pin_rows,
            "pickable": True,
            "autoHighlight": True,
            # keep pins visible (not shrinking to a dot) when zoomed far out
            "opts": {"stroked": True, "lineWidthMinPixels": 2.5, "radiusMinPixels": 5},
        }
    )

map_theme = {
    k: T[k]
    for k in (
        "app_bg",
        "glass_strong",
        "glass_border",
        "glass_shadow",
        "text_primary",
        "tooltip_bg",
        "tooltip_fg",
        "tooltip_sub",
    )
}
map_theme["is_dark"] = is_dark

map_home = {
    "lat": float(prof["lat"]),
    "lon": float(prof["lon"]),
    "zoom": BOROUGH_FOCUS_ZOOM,
    "pitch": HOME_PITCH,
}
borough_centers = {k: [float(p["lat"]), float(p["lon"])] for k, p in borough_profiles.items()}

# The component keeps its own camera. Reruns only update layers/theme; the view is moved only when
# st.session_state["cam"]["nonce"] changes, so zoom/pan state is never reset or flickered.
map_event = nyc_map_component(
    layers_json=to_json(map_layers),
    style_url=MAP_STYLES[basemap_choice],
    theme_json=to_json(map_theme),
    cam_json=to_json(st.session_state["cam"]),
    home_json=to_json(map_home),
    centers_json=to_json(borough_centers),
    selected=selected_borough,
    key="nyc_ems_map",
    default=None,
)

# A borough was clicked on the map -> update the selection (the map has already glided there).
if isinstance(map_event, dict) and map_event.get("ts") != st.session_state["last_map_click_ts"]:
    st.session_state["last_map_click_ts"] = map_event.get("ts")
    clicked_borough = map_event.get("borough")
    if clicked_borough in borough_profiles and clicked_borough != st.session_state["selected_borough"]:
        st.session_state["selected_borough"] = clicked_borough
        st.session_state["skip_camera_once"] = True
        st.rerun()

# ---------------------------------------------------------
# Bottom Floating Dock: Reports & Colab Study Insights
# ---------------------------------------------------------
with st.expander("📊 Reports & Colab Study Insights — Click to Expand", expanded=False):
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Golden Period & Data",
            "2. Weather, Demand & Delays",
            "3. Model & Neighbourhood Equity",
            "4. Takeaways & Caveats",
        ]
    )

    with tab1:
        st.markdown("#### Combining Data & Measuring the 'Golden Period'")
        st.markdown(
            "We brought together **3.24 million NYC EMS incidents (2024–2025)**, **hourly weather** (NOAA LaGuardia with ERA5 gap-fills), "
            "and **U.S. Census ACS neighbourhood data** into one integrated dataset (104 columns). "
            "Instead of judging every emergency by one flat 9-minute cutoff, we compared a standard 9-minute target against severity-based clinical targets:"
        )

        t1, t2, t3 = st.columns(3, gap="medium")
        with t1:
            st.markdown(
                """
                <div class="tier-card tier-1">
                    <div class="kpi-top">
                        <span style="font-weight:700; color:var(--text-primary);">Tier 1 · Urgent (Sev 1–2)</span>
                        <span class="pill pill-red">6 min target</span>
                    </div>
                    <div class="kpi-value" style="font-size:1.45rem;">63.7%</div>
                    <div class="kpi-sub">Dynamic Golden Period breach rate for life-threatening calls.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with t2:
            st.markdown(
                """
                <div class="tier-card tier-2">
                    <div class="kpi-top">
                        <span style="font-weight:700; color:var(--text-primary);">Tier 2 · Moderate (Sev 3)</span>
                        <span class="pill pill-amber">9 min target</span>
                    </div>
                    <div class="kpi-value" style="font-size:1.45rem;">32.1%</div>
                    <div class="kpi-sub">Dynamic breach rate aligned with the standard 9-minute benchmark.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with t3:
            st.markdown(
                """
                <div class="tier-card tier-3">
                    <div class="kpi-top">
                        <span style="font-weight:700; color:var(--text-primary);">Tier 3 · Standard (Sev 4+)</span>
                        <span class="pill pill-green">15 min target</span>
                    </div>
                    <div class="kpi-value" style="font-size:1.45rem;">36.7%</div>
                    <div class="kpi-sub">Dynamic breach rate (compared to 64.7% under a flat 9-minute rule).</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown(
            """
            <div class="takeaway-banner">
                <b>Plain-English Takeaway:</b> A single 9-minute benchmark hides how often urgent calls miss a 6-minute window,
                while making lower-urgency calls look slower than their 15-minute clinical target.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        st.markdown("#### Weather vs. Demand, Peak Hours & Where Time Is Spent")
        w1, w2, w3 = st.columns(3, gap="medium")
        w1.metric("Adverse vs. Clear Volume", "177.6 vs 185.8 /hr", "-4.38% in adverse weather")
        w2.metric("Peak Demand Window", "11:00 – 18:00", "Weekday afternoons")
        w3.metric("Primary Delay Component", "Travel > Dispatch", "Across severity tiers")

        st.markdown(
            """
            * **Weather & Call Volume:** Adverse-weather hours averaged **177.6 calls/hr vs. 185.8 calls/hr** in clear weather (**-4.38%**), so bad weather alone did not raise city-wide call volume.
            * **Peak Hours & Load:** Call volume peaks on **weekday afternoons (around 11:00–18:00)**, and breach rates more than double as active open incidents rise.
            * **Dispatch vs. Travel:** Median ambulance travel time is longer than median dispatch queueing time across severity groups, while dispatch time also strongly correlates with total response time.
            """
        )

        if insights:
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                ld_df = pd.DataFrame(insights.get("load_decile", []))
                if not ld_df.empty:
                    st.markdown("**Breach Rate Across System Load Deciles**")
                    piv = ld_df.pivot(index="load_decile", columns="weather_label", values="breach_rate")
                    st.line_chart(piv, use_container_width=True)
            with col_b:
                dl_df = pd.DataFrame(insights.get("delay_by_sev", []))
                if not dl_df.empty:
                    st.markdown("**Median Dispatch vs. Travel Seconds by Severity**")
                    st.bar_chart(dl_df.set_index("severity_group"), use_container_width=True)

            wh_df = pd.DataFrame(insights.get("weekday_hour", []))
            if not wh_df.empty:
                st.markdown("**Weekday × Hour Call Volume Heatmap**")
                wh_piv = wh_df.pivot(index="day_of_week", columns="hour_of_day", values="calls")
                wh_piv.index = [DAY_NAMES.get(int(i), str(i)) for i in wh_piv.index]
                fig, ax = plt.subplots(figsize=(10, 3.2), facecolor=T["mpl_bg"])
                ax.set_facecolor(T["mpl_bg"])
                im = ax.imshow(wh_piv.values, aspect="auto", cmap="YlGn")
                ax.set_yticks(range(len(wh_piv.index)))
                ax.set_yticklabels(wh_piv.index, color=T["mpl_fg"], fontsize=9)
                ax.set_xticks(range(0, 24, 2))
                ax.set_xticklabels([str(h) for h in range(0, 24, 2)], color=T["mpl_fg"], fontsize=9)
                ax.set_xlabel("Hour of Day", color=T["mpl_fg"], fontsize=9, fontweight="bold")
                for spine in ax.spines.values():
                    spine.set_edgecolor(T["mpl_spine"])
                cbar = plt.colorbar(im, ax=ax, label="Calls")
                cbar.ax.yaxis.label.set_color(T["mpl_fg"])
                cbar.ax.tick_params(colors=T["mpl_fg"], labelsize=8)
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        else:
            st.info(
                "Add `artifacts/app_insights.json` to display the full interactive load-decile, "
                "delay-breakdown, and weekday-by-hour heatmap charts."
            )

    with tab3:
        st.markdown("#### Predictive Model, Feature Importance & Neighbourhood Equity")
        m_data = (
            insights["metrics"]
            if insights and "metrics" in insights
            else {"roc_auc": 0.7749, "avg_precision": 0.6950, "f1": 0.6457}
        )
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("XGBoost ROC-AUC", f"{m_data['roc_auc']:.4f}", "Strongest classifier")
        m2.metric("Average Precision", f"{m_data['avg_precision']:.4f}", "Precision-recall")
        m3.metric("F1 Score", f"{m_data['f1']:.4f}", "Precision/recall balance")
        m4.metric("Top 20% Risk Alerts", "~35% of breaches", "~1.75× random baseline")

        st.markdown(
            """
            * **Key Drivers (SHAP):** Reconstructed active open incidents (system load) and initial call severity carry the biggest weight, followed by hour of day and neighbourhood context; adverse weather has a smaller direct impact.
            * **Income Gap:** Lowest-income ZIP areas showed a **+7.31 percentage-point higher** unadjusted breach rate. Model ROC-AUC was similar across income quartiles, though full fairness also checks false-alarm rates and calibration.
            """
        )

        if insights and insights.get("income_equity"):
            inc_df = pd.DataFrame(insights["income_equity"]).dropna(subset=["income_quartile"])
            if not inc_df.empty:
                st.markdown("**Clinical Breach Rate by Neighbourhood Income Quartile**")
                st.bar_chart(inc_df.set_index("income_quartile")["mean"], use_container_width=True)

    with tab4:
        c_rec, c_cav = st.columns(2, gap="medium")
        with c_rec:
            st.markdown(
                '<div class="kpi-top"><span class="saas-card-header">Decision-Support Ideas</span>'
                '<span class="pill pill-green">Actionable</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                1. **Dynamic Unit Staging:** Stage standby ambulances around peak afternoon hours, high active system load, and higher-risk borough windows.
                2. **Human-in-the-Loop Alerts:** Flag high-risk incoming calls for supervisor attention while keeping human clinical judgment central.
                3. **Equity-Focused Coverage:** Review standby coverage in lower-income ZIP areas with higher observed Golden Period breach rates.
                """
            )
        with c_cav:
            st.markdown(
                '<div class="kpi-top"><span class="saas-card-header">Important Caveats</span>'
                '<span class="pill pill-amber">Limitations</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                * **Exploratory & Retrospective:** Uses a random split and reconstructed open-incident counts incorporating later closure timestamps—not yet validated for live real-time dispatch.
                * **Missing Operational Context:** Some response times are missing/provisional, and live traffic, exact ambulance availability, and staffing were unavailable.
                * **Observational Associations:** Findings reflect statistical associations in historical data rather than proven causation.
                """
            )