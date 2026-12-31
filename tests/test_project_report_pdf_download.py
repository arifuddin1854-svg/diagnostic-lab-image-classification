"""Tests for Technical Project Report PDF Generation & Download Endpoint"""

from pathlib import Path

from starlette.testclient import TestClient

import backend.main as backend_main

BASE_DIR = Path(__file__).resolve().parent.parent


def test_project_report_pdf_exists_and_serves_download():
    """Verify GET /report/project-pdf streams valid PDF attachment and UI exposes download link."""
    pdf_file = BASE_DIR / "reports" / "comprehensive_project_report.pdf"
    assert pdf_file.exists()
    assert pdf_file.read_bytes().startswith(b"%PDF-")

    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="btnDownloadProjectPdf"' in html
    assert 'href="/report/project-pdf"' in html

    with TestClient(backend_main.app) as client:
        resp = client.get("/report/project-pdf")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/pdf")
        assert "Axlero_Diagnostic_Lab_Project_Report.pdf" in resp.headers.get("content-disposition", "")
        assert resp.content.startswith(b"%PDF-")
