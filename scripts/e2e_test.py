"""End-to-end test of both projects: start the real backend API with the real models,
build the React frontend (../frontend) against it, serve the two on different ports (a
real cross-origin setup, as in production), drive the API over HTTP and the frontend in a
headless browser, and save a report plus screenshots.

    uv run python scripts/e2e_test.py                  # results in ../snapshots/e2e_<timestamp>/
    uv run python scripts/e2e_test.py --browser edge --out D:/somewhere
    uv run python scripts/e2e_test.py --frontend D:/code/frontend --browser none

Exit code 0 only if every check passed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from evals.build_dataset import GENERATED, build  # noqa: E402
from pdfsum.config import get_settings  # noqa: E402

FORBIDDEN = ["New Delhi", "PlanetSpark.com", "The CEP is"]


class Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, passed: bool, detail: str = "") -> bool:
        self.items.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}{' - ' + detail if detail else ''}", flush=True)
        return passed

    @property
    def ok(self) -> bool:
        return all(i["passed"] for i in self.items)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port: int, log_path: Path, frontend_origin: str) -> subprocess.Popen:
    env = {**os.environ, "DJANGO_DEBUG": "True", "PYTHONUNBUFFERED": "1", "GEMINI_API_KEY": "",
           "FRONTEND_ORIGINS": frontend_origin}
    subprocess.run([sys.executable, "manage.py", "migrate", "--noinput"], cwd=PROJECT, env=env, check=True,
                   stdout=subprocess.DEVNULL)
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "manage.py", "runserver", f"127.0.0.1:{port}", "--noreload"],
        cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{port}/api/health", timeout=2).status_code == 200:
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early; see {log_path}")
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("Server did not start in time")


def build_frontend(frontend: Path, api_base: str, log_path: Path) -> Path:
    """npm run build with the API's address baked in, as a production build would have.
    The build goes next to the report, so the frontend's own dist/ is left alone."""
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm is None:
        raise RuntimeError("npm is not installed: it is needed to build the frontend")
    env = {**os.environ, "VITE_API_URL": api_base}
    with log_path.open("w", encoding="utf-8") as log:
        if not (frontend / "node_modules").is_dir():
            subprocess.run([npm, "ci"], cwd=frontend, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        dist = log_path.parent / "frontend_dist"
        subprocess.run([npm, "run", "build", "--", "--outDir", str(dist), "--emptyOutDir"], cwd=frontend, env=env,
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    return dist


class SpaHandler(SimpleHTTPRequestHandler):
    """Static files, with index.html for app routes such as /summary/<id> (like nginx try_files)."""

    def send_head(self):
        path = Path(self.translate_path(self.path))
        if not path.exists():
            self.path = "/index.html"
        return super().send_head()

    def log_message(self, *args):
        pass


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # Chrome drops keep-alive sockets on quit
            super().handle_error(request, client_address)


def serve_frontend(dist: Path, port: int) -> ThreadingHTTPServer:
    server = QuietServer(("127.0.0.1", port), partial(SpaHandler, directory=str(dist)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Api:
    """The backend API as one browser sees it: every call carries that browser's client key."""

    def __init__(self, base: str, key: str | None = None):
        self.base = base + "/api/"
        self.session = requests.Session()
        self.session.headers["X-Client-Key"] = key or secrets.token_hex(32)

    def get(self, path: str) -> requests.Response:
        return self.session.get(self.base + path)

    def post(self, path: str, **kwargs) -> requests.Response:
        return self.session.post(self.base + path, **kwargs)

    def upload(self, pdf: Path, length: str = "medium") -> requests.Response:
        with pdf.open("rb") as fh:
            return self.post("summaries", data={"length": length}, files={"file": (pdf.name, fh, "application/pdf")})

    def wait_done(self, summary_id: str, timeout: int) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            data = self.get(f"summaries/{summary_id}").json()
            if data.get("finished"):
                return data
            time.sleep(2)
        return {"status": "timeout"}

    def ask(self, summary_id: str, question: str) -> requests.Response:
        return self.post(f"summaries/{summary_id}/ask", json={"question": question})


def summary_text(data: dict) -> str:
    return " ".join(s["text"] for s in data.get("sentences") or []) or data.get("summary", "")


def http_checks(base: str, frontend_base: str, checks: Checks, timeout: int, out: Path) -> None:
    samples = PROJECT / "sample_documents"
    api = Api(base)

    checks.add("API health and config respond", api.get("health").json() == {"status": "ok"}
               and "lengths" in api.get("config").json())
    checks.add("API refuses calls without a client key", requests.get(base + "/api/summaries").status_code == 401)
    preflight = requests.options(base + "/api/summaries", headers={
        "Origin": frontend_base, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-client-key"})
    checks.add("CORS allows the frontend's origin", preflight.headers.get("Access-Control-Allow-Origin") == frontend_base)
    stranger_origin = requests.get(base + "/api/config", headers={"Origin": "https://evil.example"})
    checks.add("CORS refuses other origins", "Access-Control-Allow-Origin" not in stranger_origin.headers)

    # 1. Long real native PDF (35 pages).
    response = api.upload(samples / "sample_native.pdf")
    first_id = response.json().get("id", "")
    checks.add("native PDF upload accepted", response.status_code == 201, first_id)
    started = time.time()
    data = api.wait_done(first_id, timeout)
    checks.add("native PDF summarized", data.get("status") == "done", f"{time.time() - started:.0f}s")
    text = summary_text(data)
    (out / "summary_sample_native.txt").write_text(text, encoding="utf-8")
    words = len(text.split())
    checks.add("native summary is concise", 20 <= words <= 250, f"{words} words")
    hits = [f for f in FORBIDDEN if f.lower() in text.lower()]
    checks.add("no previously hallucinated phrases", not hits, ", ".join(hits))
    download = api.get(f"summaries/{first_id}/download")
    checks.add(
        "download returns the summary as .txt",
        download.status_code == 200 and 'filename="sample_native_summary.txt"' in download.headers.get("Content-Disposition", ""),
    )
    cited = [n for s in data.get("sentences") or [] for n in s.get("pages") or []]
    checks.add("summary sentences carry page citations", len(cited) >= 1, f"{len(cited)} citations")
    checks.add("fact-check results are returned", (data.get("verification") or {}).get("checked", 0) >= 1)
    checks.add("download includes page citations", "[p. " in download.text)
    if cited:
        page_json = api.get(f"summaries/{first_id}/pages/{cited[0]}").json()
        checks.add("cited page text is served", len(page_json.get("text", "")) > 50, f"page {cited[0]}")

    # Q&A on the same document.
    started = time.time()
    answer = api.ask(first_id, "What does PlanetSpark teach?").json()
    checks.add("Q&A answers with a page citation", answer.get("answerable") and answer.get("citations"),
               f"{answer.get('answer', '')[:80]!r} p.{[c['page'] for c in answer.get('citations', [])]} "
               f"({time.time() - started:.0f}s incl. model load)")
    declined = api.ask(first_id, "What is the boiling point of liquid nitrogen in kelvin?").json()
    checks.add("Q&A declines a question the PDF cannot answer", declined.get("answerable") is False,
               declined.get("reason", ""))
    (out / "qa_sample_native.json").write_text(json.dumps([answer, declined], indent=2, ensure_ascii=False),
                                               encoding="utf-8")

    # 2. French PDF -> translated.
    data = api.wait_done(api.upload(GENERATED / "bibliotheque_fr.pdf", length="short").json()["id"], timeout)
    checks.add("French PDF summarized", data.get("status") == "done")
    checks.add("French PDF translated to English", data.get("translated") is True)
    (out / "summary_french.txt").write_text(summary_text(data), encoding="utf-8")

    # 3. Scanned PDF -> OCR (or a clear message when Tesseract is missing).
    data = api.wait_done(api.upload(GENERATED / "bikeshare_report_scanned.pdf").json()["id"], timeout)
    if get_settings().tesseract_cmd:
        checks.add("scanned PDF summarized with OCR", data.get("status") == "done" and bool(data.get("ocr_pages")))
        (out / "summary_scanned.txt").write_text(summary_text(data), encoding="utf-8")
    else:
        checks.add("scanned PDF without Tesseract fails with a clear message",
                   data.get("status") == "failed" and "Tesseract is not installed" in data["error"]["message"])

    # 4. Encrypted PDF -> clear error.
    data = api.wait_done(api.upload(GENERATED / "encrypted.pdf").json()["id"], 60)
    message = (data.get("error") or {}).get("message", "")
    checks.add("encrypted PDF reports password protection", "password-protected" in message)
    checks.add("error message names the uploaded file, not the storage name",
               "'encrypted.pdf'" in message and not re.search(r"[0-9a-f]{32}\.pdf", message))

    # 5. Not a PDF.
    response = api.upload(GENERATED / "not_a_pdf.pdf")
    checks.add("non-PDF file rejected", response.status_code == 400 and "not a valid PDF" in response.json()["error"])

    # 6. Gemini endpoints: a clear JSON 503 without a key.
    expand = api.post(f"summaries/{first_id}/expand")
    checks.add("Gemini endpoint without key returns JSON 503",
               expand.status_code == 503 and "GEMINI_API_KEY" in expand.json().get("error", ""))

    # 7. Privacy: another browser (another client key) cannot open the summary or see the history.
    other = Api(base)
    checks.add("other browsers get 404", other.get(f"summaries/{first_id}").status_code == 404
               and other.get("summaries").json()["results"] == [])


def browser_checks(base: str, checks: Checks, out: Path, browser: str, timeout: int) -> None:
    """base is the frontend's address: everything here goes through the React app."""
    os.environ.setdefault("SE_CACHE_PATH", str(get_settings().var_dir / "cache" / "selenium"))
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as ec
    from selenium.webdriver.support.ui import WebDriverWait

    if browser == "edge":
        options = webdriver.EdgeOptions()
        options.add_argument("--headless=new")
        driver = webdriver.Edge(options=options)
    else:
        options = webdriver.ChromeOptions()
        options.add_argument("--headless=new")
        driver = webdriver.Chrome(options=options)

    def shot(name: str) -> None:
        height = driver.execute_script("return document.documentElement.scrollHeight")
        driver.set_window_size(1100, max(700, min(height + 40, 2400)))
        driver.save_screenshot(str(out / f"{name}.png"))

    try:
        driver.set_window_size(1100, 800)
        driver.get(base + "/")
        shot("01_upload_page")
        driver.find_element(By.ID, "pdf_file").send_keys(str(GENERATED / "city_digest.pdf"))
        driver.find_element(By.ID, "submit-button").click()
        WebDriverWait(driver, 60).until(ec.url_contains("/summary/"))
        if driver.find_elements(By.ID, "progress-text"):
            shot("02_processing_page")
        WebDriverWait(driver, timeout).until(ec.presence_of_element_located((By.ID, "summary-text")))
        shot("03_summary_page")
        text = driver.find_element(By.ID, "summary-text").text
        checks.add("browser: upload -> summary page shows a summary", len(text.split()) > 10, f"{len(text.split())} words")
        chips = driver.find_elements(By.CSS_SELECTOR, "#summary-text .cite")
        pages = sorted({c.get_attribute("data-page") for c in chips})
        checks.add("browser: 4-page digest summary cites several pages", len(pages) >= 2, f"pages {', '.join(pages)}")

        if chips:
            chips[0].click()
            WebDriverWait(driver, 30).until(ec.visibility_of_element_located((By.ID, "page-viewer")))
            WebDriverWait(driver, 30).until(lambda d: d.find_element(By.ID, "page-viewer-text").text != "Loading…")
            marks = driver.find_elements(By.CSS_SELECTOR, "#page-viewer-text mark")
            shot("03b_citation_viewer")
            checks.add("browser: clicking a citation opens the page with the evidence highlighted", len(marks) >= 1,
                       f"{len(marks)} highlighted passage(s)")

        box = driver.find_element(By.ID, "ask-input")
        box.send_keys("How many students took part in the sleep study?")
        driver.find_element(By.ID, "ask-button").click()
        WebDriverWait(driver, 300).until(ec.presence_of_element_located((By.CSS_SELECTOR, "#ask-answer .answer")))
        answer = driver.find_element(By.CSS_SELECTOR, "#ask-answer .answer")
        answer_pages = [c.get_attribute("data-page") for c in answer.find_elements(By.CSS_SELECTOR, ".cite")]
        shot("03c_question_answer")
        checks.add("browser: Q&A answers from the right page", "312" in answer.text and "3" in answer_pages,
                   f"{answer.text[:90]!r} pages {answer_pages}")

        checks.add("browser: Gemini buttons disabled without a key",
                   driver.find_element(By.CSS_SELECTOR, "button.ai").get_attribute("disabled") is not None)

        driver.get(base + "/")
        driver.find_element(By.ID, "pdf_file").send_keys(str(GENERATED / "encrypted.pdf"))
        driver.find_element(By.ID, "submit-button").click()
        WebDriverWait(driver, 60).until(ec.presence_of_element_located((By.ID, "error-message")))
        shot("04_error_page")
        checks.add("browser: encrypted PDF shows an error page",
                   "password" in driver.find_element(By.ID, "error-message").text)

        driver.get(base + "/")
        WebDriverWait(driver, 30).until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".history li")) >= 2)
        shot("05_history")
        checks.add("browser: history lists both uploads", len(driver.find_elements(By.CSS_SELECTOR, ".history li")) >= 2)
    finally:
        driver.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--browser", choices=["chrome", "edge", "none"], default="chrome")
    parser.add_argument("--frontend", type=Path, default=PROJECT.parent / "frontend",
                        help="the React frontend project (default: ../frontend)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds to wait for one summary")
    args = parser.parse_args()

    out = args.out or PROJECT.parent / "snapshots" / f"e2e_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Results folder: {out}")
    build()

    api_port, web_port = free_port(), free_port()
    base, frontend_base = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{web_port}"
    checks = Checks()
    started = time.time()
    web = None
    server = start_server(api_port, out / "server.log", frontend_base)
    try:
        print("HTTP checks (API):")
        http_checks(base, frontend_base, checks, args.timeout, out)
        if args.browser != "none":
            print("Browser checks (React frontend):")
            try:
                dist = build_frontend(args.frontend, base, out / "frontend_build.log")
                web = serve_frontend(dist, web_port)
                browser_checks(frontend_base, checks, out, args.browser, args.timeout)
            except Exception as exc:
                checks.add("browser checks ran", False, f"{exc.__class__.__name__}: {str(exc)[:200]}")
    finally:
        if web is not None:
            web.shutdown()
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()

    report = {
        "passed": checks.ok,
        "seconds": round(time.time() - started, 1),
        "tesseract": get_settings().tesseract_cmd,
        "checks": checks.items,
    }
    (out / "e2e_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"# End-to-end test: {'PASSED' if checks.ok else 'FAILED'}", "",
             f"Run time: {report['seconds']} s. Tesseract: {report['tesseract'] or 'not installed'}", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {i['check']} | {'pass' if i['passed'] else 'FAIL'} | {i['detail']} |" for i in checks.items]
    (out / "e2e_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{'ALL CHECKS PASSED' if checks.ok else 'SOME CHECKS FAILED'} - report in {out}")
    return 0 if checks.ok else 1


if __name__ == "__main__":
    sys.exit(main())
