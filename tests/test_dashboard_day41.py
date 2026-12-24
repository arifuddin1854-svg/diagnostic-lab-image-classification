"""Frontend Dashboard Ergonomics & Workstation Controls Tests (Day 41)

Verifies purely dashboard-level UI features added to frontend/:
1. #queueSearchInput for live filename / SHA-256 filtering in Ward Batch Triage Queue.
2. #pacsPresetSelect & PACS_WL_PRESETS (Default, Lung Soft, Infiltrate Boost, Mediastinum).
3. #scanShaBadge live SHA-256 scan fingerprint badge in Triage Card header.
4. #btnCopyTriageSummary clipboard clinical summary formatter.
"""

from pathlib import Path

from starlette.testclient import TestClient

import backend.main as backend_main

BASE_DIR = Path(__file__).resolve().parent.parent


def test_dashboard_day41_html_css_js_contracts():
    """Verify HTML, CSS, and JS expose queue search, W/L presets, SHA badge, and copy note."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (BASE_DIR / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    # HTML controls
    assert 'id="queueSearchInput"' in html
    assert 'id="pacsPresetSelect"' in html
    assert 'value="lung"' in html
    assert 'value="infiltrate"' in html
    assert 'value="mediastinum"' in html
    assert 'id="scanShaBadge"' in html
    assert 'id="btnCopyTriageSummary"' in html

    # CSS classes
    assert ".queue-search-input" in css
    assert ".sha-badge" in css
    assert ".pacs-preset-select" in css

    # JS handlers and state wiring
    assert "queueSearchTerm" in js
    assert "queueSearchInput" in js
    assert "PACS_WL_PRESETS" in js
    assert "pacsPresetSelect" in js
    assert "scanShaBadge" in js
    assert "btnCopyTriageSummary" in js
    assert "RADIOLOGY TRIAGE NOTE" in js


def test_dashboard_served_via_fastapi_app():
    """Verify FastAPI /app/ serves updated Day 41 dashboard HTML and JS assets."""
    with TestClient(backend_main.app) as client:
        html_resp = client.get("/app/")
        assert html_resp.status_code == 200
        assert 'id="pacsPresetSelect"' in html_resp.text
        assert 'id="btnCopyTriageSummary"' in html_resp.text

        js_resp = client.get("/app/script.js")
        assert js_resp.status_code == 200
        assert "PACS_WL_PRESETS" in js_resp.text
