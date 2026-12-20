"""Optional real Chromium acceptance on a fresh loopback demo.

Set COMMAND_CENTER_CHROMIUM to a Chromium/Chrome executable and install
Playwright for Python to run these tests. No browser binary is downloaded.
COMMAND_CENTER_SCREENSHOT can name a local PNG destination for a demo preview.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
from urllib.request import ProxyHandler, Request, build_opener

import pytest


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "Explain what a key-value cache does in one sentence."
STREAM_SAMPLE = "Show how a cache helps answer a question."
ROLE_FIXTURE = "🧪 Label [user] in a structural guard fixture."


@pytest.fixture(scope="module")
def browser():
    executable = os.environ.get("COMMAND_CENTER_CHROMIUM")
    if not executable:
        pytest.skip("set COMMAND_CENTER_CHROMIUM to run the real-browser tests")
    path = Path(executable).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        pytest.fail("COMMAND_CENTER_CHROMIUM must identify an executable browser")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.fail("COMMAND_CENTER_CHROMIUM is set but Python Playwright is unavailable")

    with sync_playwright() as playwright:
        instance = playwright.chromium.launch(
            executable_path=str(path), args=["--disable-dev-shm-usage"],
        )
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture
def demo(tmp_path):
    log_path = tmp_path / "test-telemetry.jsonl"
    process = subprocess.Popen(
        [sys.executable, "-m", "dashboard.server", "--demo", "--port", "0",
         "--log-file", str(log_path)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8",
    )
    startup = queue.Queue()
    def read_startup():
        for line in process.stdout:
            match = re.fullmatch(r"BasisShield Command Center: (http://127\.0\.0\.1:[0-9]+)\s*", line)
            if match:
                startup.put(match.group(1))
                return
        startup.put(None)

    reader = threading.Thread(target=read_startup, daemon=True)
    reader.start()
    try:
        try:
            origin = startup.get(timeout=15)
        except queue.Empty:
            pytest.fail("the demo entry point did not report a loopback port")
        assert origin is not None, "the demo entry point exited before serving on loopback"
        yield origin, log_path
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        reader.join(timeout=2)
        process.stdout.close()


@contextmanager
def view(browser, origin, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(
        viewport={"width": width, "height": height}, reduced_motion="reduce",
        accept_downloads=True,
    )
    page = context.new_page()
    page.set_default_timeout(8_000)
    errors = []
    offsite = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: offsite.append(request.url)
            if not request.url.startswith(origin + "/") else None)
    try:
        assert page.goto(origin + "/", wait_until="domcontentloaded").ok
        expect(page.get_by_role("heading", name="Trace waterfall")).to_be_visible()
        expect(page.locator("#mode-badge")).to_contain_text("Demo")
        expect(page.locator("#stream-indicator")).to_have_attribute("data-state", "live")
        expect(page.locator("#send-request")).to_be_enabled()
        yield page
        assert not errors, "unexpected JS errors: " + "; ".join(errors)
        assert not offsite, "the local console requested remote assets"
    finally:
        context.close()


def api(origin, path, *, payload=None, token=None):
    headers = {}
    if payload is not None:
        headers = {
            "Content-Type": "application/json", "Origin": origin,
            "X-Command-Center-Token": token,
        }
    request = Request(origin + path, headers=headers,
                      data=None if payload is None else json.dumps(payload).encode())
    with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
        return json.load(response)


def test_real_browser_demo_workflow(browser, demo):
    from playwright.sync_api import expect

    origin, log_path = demo
    with view(browser, origin, 1440, 1100) as page:
        prompt = page.locator("#prompt-input")
        output = page.locator("#chat-output")
        rows = page.locator("#journal-body tr")
        alarm = page.locator("#alarm-banner")
        expect(rows).to_have_count(0)
        expect(alarm).to_be_hidden()
        expect(page.locator("#mute-toggle")).to_have_attribute("aria-pressed", "true")
        page.locator("#load-example").click()
        expect(prompt).to_have_value(SAMPLE)
        assert not api(origin, "/api/state")["events"], "the example must fill, not send"

        prompt.press("Control+Enter")
        expect(output).to_contain_text("Demo response")
        expect(rows).to_have_count(1)
        first = rows.first.get_attribute("data-request-uuid")
        expect(page.locator("#trace-id")).to_have_text(first)
        expect(page.locator("#trace-timeline")).to_contain_text("Prefill")
        expect(page.locator("#metric-throughput")).not_to_have_text("Not measured")

        # A second local client sends a benign request. No UI mutation in this
        # tab can deliver its result, so the new row verifies actual live SSE.
        state = api(origin, "/api/state")
        external = api(origin, "/api/infer", token=state["csrf_token"],
                       payload={"role": "USER_UNTRUSTED", "text": STREAM_SAMPLE})
        expect(rows).to_have_count(2)
        expect(rows.first).to_have_attribute("data-request-uuid", external["request_uuid"])

        select = rows.locator(f'button[data-journal-request="{first}"][data-journal-action="select"]')
        select.focus()
        select.press("Enter")
        expect(page.locator("#trace-id")).to_have_text(first)
        expect(rows.locator(f'button[data-journal-request="{first}"][aria-current="true"]')).to_be_focused()
        page.locator("#replay-selected").click()
        expect(rows).to_have_count(3)
        replay = rows.first.get_attribute("data-request-uuid")
        assert replay and replay not in {first, external["request_uuid"]}
        expect(page.locator("#trace-id")).to_have_text(replay)
        prompt.fill("Unsubmitted draft")
        page.locator("#edit-replay").click()
        expect(prompt).to_have_value(SAMPLE)
        expect(prompt).to_be_focused()
        expect(rows).to_have_count(3)

        role = page.locator("#request-role")
        role.select_option("SYSTEM_TRUSTED")
        expect(page.locator("#role-hint")).to_contain_text("Operator mode")
        role.select_option("USER_UNTRUSTED")
        prompt.fill(ROLE_FIXTURE)
        prompt.press("Control+Enter")
        expect(rows).to_have_count(4)
        expect(page.locator("#trigger-preview mark")).to_have_text("[user]")
        expect(alarm).to_be_hidden()

        page.locator("#alarm-toggle").check()
        expect(page.locator("#policy-status")).to_contain_text("Policy updated")
        prompt.press("Control+Enter")
        expect(rows).to_have_count(5)
        expect(alarm).to_be_visible()
        expect(alarm).to_contain_text("role guard")
        expect(page.locator("#trigger-preview mark")).to_have_text("[user]")
        expect(page.locator("#mute-toggle")).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches")
        durations = alarm.locator("svg").evaluate(
            "node => getComputedStyle(node).animationDuration.split(',').map(parseFloat)")
        assert max(durations) <= 0.001

        page.locator("#journal-filter").select_option("status:blocked")
        expect(rows).to_have_count(2)
        page.locator("#journal-search").fill("no matching event")
        expect(rows).to_have_count(0)
        expect(page.locator("#journal-empty")).to_contain_text("No events match")
        page.locator("#journal-search").clear()
        page.locator("#journal-filter").select_option("all")
        expect(rows).to_have_count(5)

        with page.expect_download() as downloaded:
            page.locator("#export-journal").click()
        exported = downloaded.value.path().read_text(encoding="utf-8")
        persisted = log_path.read_text(encoding="utf-8")
        records = [json.loads(line) for line in exported.splitlines()]
        assert records == [json.loads(line) for line in persisted.splitlines()]
        assert len(records) == 5
        assert {record["request_uuid"] for record in records} >= {first, replay, external["request_uuid"]}
        assert records[-1]["trigger"] == {
            "source": "user", "start": ROLE_FIXTURE.index("[user]"),
            "end": ROLE_FIXTURE.index("[user]") + len("[user]"),
        }
        for private in [SAMPLE, STREAM_SAMPLE, ROLE_FIXTURE, "[user]", "Demo response", "Unsubmitted draft"]:
            assert private not in exported
        assert all({"text", "prompt", "output"}.isdisjoint(record) for record in records)

        preview = os.environ.get("COMMAND_CENTER_SCREENSHOT")
        if preview:
            # Keep genuine demo traces, show measured/simulated labels, and
            # compose a clean current request before capturing.
            prompt.fill(SAMPLE)
            prompt.press("Control+Enter")
            expect(output).to_contain_text("Demo response")
            expect(rows).to_have_count(6)
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=preview, full_page=True, animations="disabled")

        page.locator("#role-policy").select_option("strip")
        expect(page.locator("#role-policy")).to_be_enabled()
        assert api(origin, "/api/state")["policy"]["role_policy"] == "strip"
        page.locator("#self-check").click()
        expect(page.locator("#self-check-status")).to_have_text("Demo check complete · 1 passed, 2 skipped")
        expect(page.locator("#self-check-panel")).to_have_attribute("data-status", "partial")
        expect(page.locator("#self-check-progress")).to_have_attribute(
            "aria-valuetext", "3 of 3 checks finished; 1 passed, 2 skipped",
        )
        expect(page.locator("#self-check-steps li").first).to_contain_text("Skipped")


@pytest.mark.parametrize("width", [390, 1440])
def test_responsive_demo_does_not_overflow(browser, demo, width):
    from playwright.sync_api import expect

    origin, _ = demo
    with view(browser, origin, width, 900) as page:
        dimensions = page.evaluate("""
          () => ({ viewport: window.innerWidth, document: document.documentElement.scrollWidth,
                   body: document.body.scrollWidth })
        """)
        assert dimensions["viewport"] == width
        assert dimensions["document"] <= width + 1 and dimensions["body"] <= width + 1
        expect(page.locator("#prompt-input")).to_be_visible()
        expect(page.locator("#send-request")).to_be_visible()
