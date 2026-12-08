"""End-to-end test: start the real Django server with the real models, drive it over
HTTP and in a headless browser, and save a report plus screenshots.

    python scripts/e2e_test.py                      # results in ../snapshots/e2e_<timestamp>/
    python scripts/e2e_test.py --browser edge --out D:/somewhere

Exit code 0 only if every check passed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime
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


def start_server(port: int, log_path: Path) -> subprocess.Popen:
    env = {**os.environ, "DJANGO_DEBUG": "True", "PYTHONUNBUFFERED": "1", "GEMINI_API_KEY": ""}
    subprocess.run([sys.executable, "manage.py", "migrate", "--noinput"], cwd=PROJECT, env=env, check=True,
                   stdout=subprocess.DEVNULL)
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "manage.py", "runserver", f"127.0.0.1:{port}", "--noreload"],
        cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{port}/", timeout=2).status_code == 200:
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early; see {log_path}")
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("Server did not start in time")


def csrf(session: requests.Session, base: str) -> str:
    session.get(base + "/")
    return session.cookies["csrftoken"]


def upload(session: requests.Session, base: str, pdf: Path, length: str = "medium") -> requests.Response:
    token = csrf(session, base)
    with pdf.open("rb") as fh:
        return session.post(
            base + "/",
            data={"csrfmiddlewaretoken": token, "length": length},
            files={"pdf_file": (pdf.name, fh, "application/pdf")},
            headers={"Referer": base + "/"},
            allow_redirects=False,
        )


def wait_done(session: requests.Session, url: str, timeout: int) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = session.get(url + "status/").json()
        if data["finished"]:
            return data
        time.sleep(2)
    return {"status": "timeout"}


def summary_text(html: str) -> str:
    """The summary sentences, without the page-citation chips."""
    match = re.search(r'<div class="summary-text" id="summary-text">(.*?)</div>', html, re.S)
    if not match:
        return ""
    body = re.sub(r"<button[^>]*>.*?</button>", "", match.group(1), flags=re.S)
    return " ".join(re.sub(r"<[^>]+>", " ", body).split())


def ask(session: requests.Session, base: str, url: str, question: str) -> requests.Response:
    return session.post(url + "ask/", data={"question": question},
                        headers={"X-CSRFToken": session.cookies["csrftoken"], "Referer": base + "/"})


def http_checks(base: str, checks: Checks, timeout: int, out: Path) -> None:
    samples = PROJECT / "sample_documents"
    session = requests.Session()

    checks.add("upload page loads", session.get(base + "/").status_code == 200)

    # 1. Long real native PDF (35 pages).
    response = upload(session, base, samples / "sample_native.pdf")
    url = base + response.headers.get("Location", "")
    checks.add("native PDF upload redirects to summary", response.status_code == 302, url)
    started = time.time()
    status = wait_done(session, url, timeout)
    checks.add("native PDF summarized", status.get("status") == "done", f"{time.time() - started:.0f}s")
    page = session.get(url).text
    text = summary_text(page)
    (out / "summary_sample_native.txt").write_text(text, encoding="utf-8")
    words = len(text.split())
    checks.add("native summary is concise", 20 <= words <= 250, f"{words} words")
    hits = [f for f in FORBIDDEN if f.lower() in text.lower()]
    checks.add("no previously hallucinated phrases", not hits, ", ".join(hits))
    download = session.get(url + "download/")
    checks.add(
        "download returns the summary as .txt",
        download.status_code == 200 and 'filename="sample_native_summary.txt"' in download.headers.get("Content-Disposition", ""),
    )
    checks.add("summary sentences carry page citations", page.count('class="cite"') >= 1,
               f"{page.count('class=\"cite\"')} citation chips")
    checks.add("fact-check summary is shown", "Fact-check:" in page)
    checks.add("download includes page citations", "[p. " in download.text)
    cited = re.search(r'class="cite" data-page="(\d+)"', page)
    if cited:
        page_json = session.get(url + f"page/{cited.group(1)}/").json()
        checks.add("cited page text is served", len(page_json.get("text", "")) > 50, f"page {cited.group(1)}")

    # Q&A on the same document.
    started = time.time()
    answer = ask(session, base, url, "What does PlanetSpark teach?").json()
    checks.add("Q&A answers with a page citation", answer.get("answerable") and answer.get("citations"),
               f"{answer.get('answer', '')[:80]!r} p.{[c['page'] for c in answer.get('citations', [])]} "
               f"({time.time() - started:.0f}s incl. model load)")
    declined = ask(session, base, url, "What is the boiling point of liquid nitrogen in kelvin?").json()
    checks.add("Q&A declines a question the PDF cannot answer", declined.get("answerable") is False,
               declined.get("reason", ""))
    (out / "qa_sample_native.json").write_text(json.dumps([answer, declined], indent=2, ensure_ascii=False),
                                               encoding="utf-8")

    # 2. French PDF -> translated.
    response = upload(session, base, GENERATED / "bibliotheque_fr.pdf", length="short")
    url = base + response.headers["Location"]
    status = wait_done(session, url, timeout)
    page = session.get(url).text
    checks.add("French PDF summarized", status.get("status") == "done")
    checks.add("French PDF translated to English", "translated to English" in page)
    (out / "summary_french.txt").write_text(summary_text(page), encoding="utf-8")

    # 3. Scanned PDF -> OCR (or a clear message when Tesseract is missing).
    response = upload(session, base, GENERATED / "bikeshare_report_scanned.pdf")
    url = base + response.headers["Location"]
    status = wait_done(session, url, timeout)
    page = session.get(url).text
    if get_settings().tesseract_cmd:
        checks.add("scanned PDF summarized with OCR", status.get("status") == "done" and "OCR on page" in page)
        (out / "summary_scanned.txt").write_text(summary_text(page), encoding="utf-8")
    else:
        checks.add("scanned PDF without Tesseract fails with a clear message",
                   status.get("status") == "failed" and "Tesseract is not installed" in page)

    # 4. Encrypted PDF -> clear error.
    response = upload(session, base, GENERATED / "encrypted.pdf")
    url = base + response.headers["Location"]
    wait_done(session, url, 60)
    page = session.get(url).text
    checks.add("encrypted PDF reports password protection", "password-protected" in page)
    checks.add("error message names the uploaded file, not the storage name",
               "&#x27;encrypted.pdf&#x27;" in page and not re.search(r"[0-9a-f]{32}\.pdf", page))

    # 5. Not a PDF.
    response = upload(session, base, GENERATED / "not_a_pdf.pdf")
    checks.add("non-PDF file rejected", response.status_code == 400 and "not a valid PDF" in response.text)

    # 6. Gemini endpoints: CSRF required, clear 503 without a key.
    first_url = base + "/summary/" + re.search(r"/summary/([0-9a-f-]+)/", download.url).group(1) + "/"
    no_token = session.post(first_url + "expand/")
    checks.add("Gemini endpoint requires CSRF token", no_token.status_code == 403)
    with_token = session.post(first_url + "expand/", headers={"X-CSRFToken": session.cookies["csrftoken"], "Referer": base + "/"})
    checks.add("Gemini endpoint without key returns JSON 503",
               with_token.status_code == 503 and "GEMINI_API_KEY" in with_token.json().get("error", ""))

    # 7. Privacy: another browser session cannot open the summary.
    checks.add("other sessions get 404", requests.get(first_url).status_code == 404)


def browser_checks(base: str, checks: Checks, out: Path, browser: str, timeout: int) -> None:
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
        WebDriverWait(driver, 30).until(ec.url_contains("/summary/"))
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
        shot("05_history")
        checks.add("browser: history lists both uploads", len(driver.find_elements(By.CSS_SELECTOR, ".history li")) >= 2)
    finally:
        driver.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--browser", choices=["chrome", "edge", "none"], default="chrome")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds to wait for one summary")
    args = parser.parse_args()

    out = args.out or PROJECT.parent / "snapshots" / f"e2e_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Results folder: {out}")
    build()

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    checks = Checks()
    started = time.time()
    server = start_server(port, out / "server.log")
    try:
        print("HTTP checks:")
        http_checks(base, checks, args.timeout, out)
        if args.browser != "none":
            print("Browser checks:")
            try:
                browser_checks(base, checks, out, args.browser, args.timeout)
            except Exception as exc:
                checks.add("browser checks ran", False, f"{exc.__class__.__name__}: {str(exc)[:200]}")
    finally:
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
