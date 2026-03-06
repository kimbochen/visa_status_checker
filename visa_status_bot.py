#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "selenium>=4.15.0",
#     "anthropic>=0.40.0",
#     "httpx>=0.25.0",
# ]
# ///
"""
Visa Status Check Bot
Checks CEAC visa application status with AI-powered captcha solving.

Usage:
    uv run visa_status_bot.py            # Interactive: opens browser, shows result in terminal
    uv run visa_status_bot.py --serve    # Service: Telegram bot with auto-checks every 6 hours
"""

import argparse
import base64
import json
import os
import sys
import time
import threading
from datetime import datetime
from pathlib import Path

import anthropic
import httpx
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import TimeoutException, NoSuchElementException

# Configuration
def _load_config():
    config_file = Path(__file__).parent / "config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            return json.load(f)
    print("Error: config.json not found. Copy config.example.json and fill in your details.")
    sys.exit(1)

CONFIG = _load_config()

RESULTS_FILE = Path(__file__).parent / "status_history.json"

# Model for captcha solving
CAPTCHA_MODEL = "claude-opus-4-5-20251101"
MAX_CAPTCHA_RETRIES = 10

# Scheduled check times (24h format)
SCHEDULED_CHECK_HOURS = [9, 13, 17]  # 9am, 1pm, 5pm

# Bot state
COOLDOWN_SECONDS = 300  # 5 minutes between user-triggered checks
LAST_CHECK_TIME = None
CHECK_IN_PROGRESS = False
CHECK_LOCK = threading.Lock()


# --- API & Config Loading ---

def _load_api_key():
    if key := os.environ.get("ANTHROPIC_API_KEY"):
        return key
    key_file = Path(__file__).parent / "api_key.txt"
    if key_file.exists():
        return key_file.read_text().strip()
    return None

API_KEY = _load_api_key()


def _load_telegram_config():
    config_file = Path(__file__).parent / "telegram_config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            return json.load(f)
    return None

TELEGRAM_CONFIG = _load_telegram_config()


# --- Telegram ---

def send_telegram_notification(message: str) -> bool:
    """Send a message via Telegram bot. Returns True if successful."""
    if not TELEGRAM_CONFIG:
        print("Telegram not configured. Create telegram_config.json with bot_token and chat_id.")
        return False

    bot_token = TELEGRAM_CONFIG.get("bot_token")
    chat_id = TELEGRAM_CONFIG.get("chat_id")

    if not bot_token or not chat_id:
        print("Telegram config missing bot_token or chat_id.")
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    try:
        response = httpx.post(url, json={
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "HTML"
        }, timeout=30)

        if response.status_code == 200:
            print("Telegram notification sent successfully.")
            return True
        else:
            print(f"Telegram error: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"Failed to send Telegram notification: {e}")
        return False


def get_telegram_updates(offset: int = 0, timeout: int = 30) -> list | None:
    """Poll Telegram for new messages. Returns None on network error."""
    if not TELEGRAM_CONFIG:
        return []

    bot_token = TELEGRAM_CONFIG.get("bot_token")
    if not bot_token:
        return []

    url = f"https://api.telegram.org/bot{bot_token}/getUpdates"

    try:
        response = httpx.get(url, params={
            "offset": offset,
            "timeout": timeout,
            "allowed_updates": ["message"]
        }, timeout=timeout + 10)

        if response.status_code == 200:
            data = response.json()
            if data.get("ok"):
                return data.get("result", [])
        else:
            print(f"getUpdates error: {response.status_code} - {response.text}")
            return []
    except Exception as e:
        print(f"Failed to get updates: {e}")
        return None


def is_user_allowed(user_id: str | int) -> bool:
    """Check if user is in the whitelist."""
    if not TELEGRAM_CONFIG:
        return False
    allowed_users = TELEGRAM_CONFIG.get("allowed_users", [])
    return str(user_id) in allowed_users


# --- Captcha Solving ---

def solve_captcha_with_vision_from_png(captcha_png: bytes) -> str | None:
    """Use Claude's vision API to solve a captcha from raw PNG bytes."""
    try:
        captcha_b64 = base64.standard_b64encode(captcha_png).decode("utf-8")

        print(f"Sending captcha to {CAPTCHA_MODEL}...")
        client = anthropic.Anthropic(api_key=API_KEY)

        message = client.messages.create(
            model=CAPTCHA_MODEL,
            max_tokens=100,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": captcha_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Read the captcha text in this image. Reply with ONLY the characters you see, nothing else. No explanation, no quotes, just the exact characters.",
                        },
                    ],
                }
            ],
        )

        captcha_text = message.content[0].text.strip()
        print(f"Claude's answer: {captcha_text}")
        return captcha_text

    except Exception as e:
        print(f"Vision API error: {e}")
        return None


def solve_captcha_with_vision(driver, captcha_img_element) -> str | None:
    """Use Claude's vision API to solve the captcha from a Selenium element."""
    return solve_captcha_with_vision_from_png(captcha_img_element.screenshot_as_png)


# --- Status Helpers ---

def save_result(status: str):
    """Save the status result to history."""
    history = []
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r") as f:
            history = json.load(f)

    history.append({
        "timestamp": datetime.now().isoformat(),
        "status": status,
        "application_id": CONFIG["application_id"]
    })

    with open(RESULTS_FILE, "w") as f:
        json.dump(history, f, indent=2)


def reformat_date(date_str: str) -> str:
    """Convert '15-Jan-2026' to '2026-01-15'."""
    try:
        dt = datetime.strptime(date_str, "%d-%b-%Y")
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return date_str


def status_emoji(status_word: str) -> str:
    """Return emoji based on status text."""
    s = status_word.lower()
    if "refused" in s:
        return "🔴"
    elif "issued" in s or "approved" in s or "ready" in s:
        return "🟢"
    elif "administrative" in s or "transit" in s:
        return "🟡"
    return "⚪"


def format_result_message(status: str) -> str:
    """Format a status check result into a Telegram message."""
    status_lines = status.strip().split('\n')
    status_word = status_lines[0] if status_lines else "Unknown"

    case_updated = ""
    for line in status_lines[1:]:
        if line.startswith("Case Last Updated:"):
            case_updated = reformat_date(line.replace("Case Last Updated:", "").strip())

    start_date = datetime.fromisoformat(CONFIG.get("start_date", datetime.now().isoformat()))
    days_waited = (datetime.now() - start_date).days

    msg = f"🔄 Last Updated: {case_updated}\n" if case_updated else ""
    msg += f"{status_emoji(status_word)} Status: {status_word}\n"
    msg += f"⏳ Waited: {days_waited} days"
    return msg


# --- Browser & Check ---

def setup_driver(headless: bool = False) -> webdriver.Chrome:
    """Set up Chrome WebDriver."""
    print(f"Starting Chrome {'(headless)' if headless else ''}...")
    options = Options()
    options.add_argument("--window-size=1200,800")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    user_agent = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    options.add_argument(f"--user-agent={user_agent}")

    if headless:
        options.add_argument("--headless=new")
        options.add_argument("--disable-gpu")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")

    service = Service()
    driver = webdriver.Chrome(service=service, options=options)

    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": """
            Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
            Object.defineProperty(navigator, 'plugins', {get: () => [1, 2, 3, 4, 5]});
            Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
            window.chrome = {runtime: {}};
        """
    })

    print("Chrome started successfully")
    return driver


def check_visa_status(headless: bool = False) -> str:
    """
    Navigate to CEAC website and check visa status.
    Returns the status text or error message.
    """
    driver = setup_driver(headless=headless)

    try:
        print(f"Navigating to {CONFIG['url']}...")
        driver.get(CONFIG["url"])

        wait = WebDriverWait(driver, 15)

        print("Waiting for page to load...")
        time.sleep(2)

        # Select visa type
        print("Selecting visa type (NIV)...")
        visa_type_dropdown = wait.until(EC.presence_of_element_located(
            (By.ID, "Visa_Application_Type")
        ))
        select = Select(visa_type_dropdown)
        if CONFIG["visa_type"] == "NIV":
            select.select_by_visible_text("NONIMMIGRANT VISA (NIV)")
        else:
            select.select_by_visible_text("IMMIGRANT VISA (IV)")
        print("Selected visa type")

        time.sleep(2)

        # Screenshot captcha and send to Claude async before filling rest of form
        captcha_future = None
        captcha_img_selectors = [
            (By.CSS_SELECTOR, "img[id*='captcha' i]"),
            (By.CSS_SELECTOR, "img[src*='captcha' i]"),
            (By.CSS_SELECTOR, "img[alt*='captcha' i]"),
            (By.CSS_SELECTOR, ".captcha img"),
            (By.CSS_SELECTOR, "#captcha img"),
            (By.XPATH, "//img[contains(@id, 'captcha') or contains(@id, 'Captcha')]"),
            (By.XPATH, "//img[contains(@src, 'captcha') or contains(@src, 'Captcha')]"),
        ]

        captcha_img = None
        for selector_type, selector_value in captcha_img_selectors:
            try:
                captcha_img = driver.find_element(selector_type, selector_value)
                if captcha_img:
                    print(f"Found captcha image: {selector_value}")
                    break
            except NoSuchElementException:
                continue

        if captcha_img:
            captcha_png = captcha_img.screenshot_as_png
            captcha_future = {"result": None, "done": False}

            def solve_async(png_data, future):
                future["result"] = solve_captcha_with_vision_from_png(png_data)
                future["done"] = True

            solver_thread = threading.Thread(target=solve_async, args=(captcha_png, captcha_future))
            solver_thread.start()
            print("Captcha sent to Claude (async), filling form...")

        # Select location
        print(f"Selecting location: {CONFIG['location']}...")
        location_dropdown = None
        location_selectors = [
            (By.ID, "Location_Dropdown"),
            (By.ID, "Post_Dropdown"),
            (By.CSS_SELECTOR, "select[id*='Location']"),
            (By.CSS_SELECTOR, "select[id*='Post']"),
            (By.XPATH, "//select[contains(@id, 'Location') or contains(@id, 'Post')]"),
        ]
        for selector_type, selector_value in location_selectors:
            try:
                location_dropdown = WebDriverWait(driver, 5).until(
                    EC.presence_of_element_located((selector_type, selector_value))
                )
                if location_dropdown:
                    print(f"Found location dropdown: {selector_value}")
                    break
            except TimeoutException:
                continue

        if location_dropdown:
            select = Select(location_dropdown)
            try:
                select.select_by_visible_text(CONFIG["location"])
            except NoSuchElementException:
                for option in select.options:
                    if "taipei" in option.text.lower():
                        select.select_by_visible_text(option.text)
                        print(f"Selected: {option.text}")
                        break
            print("Selected location")
        else:
            print("WARNING: Could not find location dropdown")

        time.sleep(2)

        # Enter application ID
        print(f"Entering application ID: {CONFIG['application_id']}...")
        app_id_input = wait.until(EC.presence_of_element_located(
            (By.ID, "Visa_Case_Number")
        ))
        app_id_input.clear()
        app_id_input.send_keys(CONFIG["application_id"])

        # Enter passport number
        print("Entering passport number...")
        passport_input = wait.until(EC.presence_of_element_located(
            (By.ID, "Passport_Number")
        ))
        passport_input.clear()
        passport_input.send_keys(CONFIG["passport_number"])

        # Enter surname
        print(f"Entering surname: {CONFIG['surname_5']}...")
        surname_input = wait.until(EC.presence_of_element_located(
            (By.ID, "Surname")
        ))
        surname_input.clear()
        surname_input.send_keys(CONFIG["surname_5"])

        # Handle CAPTCHA
        captcha_success = False

        submit_selectors = [
            (By.CSS_SELECTOR, "img[src*='btn_submit']"),
            (By.CSS_SELECTOR, "input[src*='btn_submit']"),
            (By.CSS_SELECTOR, "[onclick*='btnSubmit']"),
            (By.XPATH, "//img[contains(@src, 'submit')]"),
            (By.XPATH, "//*[contains(@onclick, 'btnSubmit')]"),
            (By.ID, "btnSubmit"),
            (By.CSS_SELECTOR, "input[id*='Submit']"),
        ]

        for attempt in range(MAX_CAPTCHA_RETRIES):
            print("\n" + "=" * 50)
            print(f"SOLVING CAPTCHA (Attempt {attempt + 1}/{MAX_CAPTCHA_RETRIES})...")
            print("=" * 50)

            captcha_input = wait.until(EC.presence_of_element_located(
                (By.ID, "Captcha")
            ))

            captcha_code = None

            # First attempt: use async result from earlier
            if attempt == 0 and captcha_future is not None:
                print("Waiting for async captcha result...")
                solver_thread.join()
                captcha_code = captcha_future["result"]
            else:
                # Subsequent attempts: solve synchronously with fresh captcha
                captcha_img = None
                for selector_type, selector_value in captcha_img_selectors:
                    try:
                        captcha_img = driver.find_element(selector_type, selector_value)
                        if captcha_img:
                            break
                    except NoSuchElementException:
                        continue

                if captcha_img:
                    captcha_code = solve_captcha_with_vision(driver, captcha_img)

            if not captcha_code:
                print("AI solving failed for this attempt.")
                if attempt < MAX_CAPTCHA_RETRIES - 1:
                    try:
                        refresh_btn = driver.find_element(By.CSS_SELECTOR, "[id*='ReloadIcon'], [alt*='refresh'], [title*='refresh'], .captcha-refresh")
                        refresh_btn.click()
                        time.sleep(2)
                    except NoSuchElementException:
                        pass
                continue

            captcha_input.clear()
            captcha_input.send_keys(captcha_code)

            # Submit
            print("Submitting form...")
            submit_btn = None
            for selector_type, selector_value in submit_selectors:
                try:
                    submit_btn = driver.find_element(selector_type, selector_value)
                    if submit_btn:
                        print(f"Found submit button: {selector_value}")
                        break
                except NoSuchElementException:
                    continue

            if submit_btn:
                driver.execute_script("arguments[0].click();", submit_btn)
            else:
                print("WARNING: Could not find submit button")

            print("Waiting for results...")
            time.sleep(2)

            # Check if captcha failed
            try:
                still_on_form = driver.find_element(By.ID, "Captcha").is_displayed()
                error_msgs = driver.find_elements(By.CSS_SELECTOR, "[class*='error'], [class*='Error'], [id*='error'], [id*='Error']")
                has_error = any(e.is_displayed() and e.text.strip() for e in error_msgs)

                if still_on_form and has_error:
                    print("Captcha failed. Retrying...")
                    time.sleep(2)
                    continue
                else:
                    captcha_success = True
                    break
            except NoSuchElementException:
                captcha_success = True
                break

        if not captcha_success:
            return f"Error: AI captcha solving failed after {MAX_CAPTCHA_RETRIES} attempts"

        # Find status result
        status = None
        status_selectors = [
            (By.ID, "ctl00_ContentPlaceHolder1_lblStatus"),
            (By.CSS_SELECTOR, "[id*='Status']"),
            (By.CSS_SELECTOR, ".status"),
            (By.CSS_SELECTOR, ".case-status"),
            (By.XPATH, "//*[contains(@id, 'Status')]"),
            (By.XPATH, "//*[contains(@class, 'status')]"),
        ]

        for selector_type, selector_value in status_selectors:
            try:
                status_element = driver.find_element(selector_type, selector_value)
                if status_element and status_element.text.strip():
                    status = status_element.text.strip()
                    print(f"Found status using: {selector_value}")
                    break
            except NoSuchElementException:
                continue

        if not status:
            try:
                body_text = driver.find_element(By.TAG_NAME, "body").text
                if "refused" in body_text.lower() or "issued" in body_text.lower() or "administrative" in body_text.lower():
                    lines = body_text.split('\n')
                    for i, line in enumerate(lines):
                        if any(word in line.lower() for word in ['refused', 'issued', 'administrative', 'status']):
                            status = '\n'.join(lines[max(0, i-2):i+3])
                            break
            except Exception:
                pass

        if not status:
            status = "Could not find status element."
            print("\nCould not automatically detect status.")
            if not headless:
                print("Please check the browser window for results.")
                input("Press Enter when done viewing...")

        # Trim status
        if status:
            lines = status.split('\n')
            trimmed_lines = []
            skip_patterns = [
                "U.S. Department of State",
                "VISA APPLICATION",
                "Application ID or Case Number:",
            ]
            for line in lines:
                if any(pattern in line for pattern in skip_patterns):
                    continue
                trimmed_lines.append(line)
                if line.strip().startswith("Case Last Updated:"):
                    break
            status = '\n'.join(trimmed_lines)

        return status

    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            screenshot_path = Path(__file__).parent / "logs" / f"error_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            screenshot_path.parent.mkdir(exist_ok=True)
            driver.save_screenshot(str(screenshot_path))
            print(f"Debug screenshot saved to: {screenshot_path}")
        except Exception:
            pass
        return f"Error: {str(e)}"

    finally:
        print("\nClosing browser in 2 seconds...")
        time.sleep(2)
        driver.quit()


# --- Service Mode ---

def run_check_and_notify():
    """Run a headless check and send result via Telegram."""
    global LAST_CHECK_TIME, CHECK_IN_PROGRESS

    with CHECK_LOCK:
        if CHECK_IN_PROGRESS:
            return
        CHECK_IN_PROGRESS = True

    try:
        status = check_visa_status(headless=True)

        with CHECK_LOCK:
            LAST_CHECK_TIME = datetime.now()

        if status.startswith("Error:"):
            send_telegram_notification(
                f"❌ Visa status check failed\n\n"
                f"Error:\n{status}\n\n"
                f"To check manually (Case ID: {CONFIG['application_id']}):\n"
                f"{CONFIG['url']}"
            )
        else:
            save_result(status)
            send_telegram_notification(format_result_message(status))

    except Exception as e:
        send_telegram_notification(f"❌ Check failed with error: {e}")
    finally:
        with CHECK_LOCK:
            CHECK_IN_PROGRESS = False


def handle_check_command():
    """Handle a user-triggered /check command with rate limiting."""
    global LAST_CHECK_TIME

    with CHECK_LOCK:
        if CHECK_IN_PROGRESS:
            send_telegram_notification("⏳ A check is already in progress. Please wait.")
            return

        if LAST_CHECK_TIME:
            elapsed = (datetime.now() - LAST_CHECK_TIME).total_seconds()
            remaining = COOLDOWN_SECONDS - elapsed
            if remaining > 0:
                mins = int(remaining // 60)
                secs = int(remaining % 60)
                send_telegram_notification(f"⏳ Rate limited. Please wait {mins}m {secs}s before next check.")
                return

    send_telegram_notification("🔍 Checking visa status...")
    run_check_and_notify()


def handle_command(update: dict) -> None:
    """Process incoming Telegram commands."""
    message = update.get("message", {})
    text = message.get("text", "")
    chat_id = message.get("chat", {}).get("id")
    user_id = message.get("from", {}).get("id")

    if not text or not chat_id:
        return

    if not is_user_allowed(user_id):
        print(f"Unauthorized user {user_id} attempted command: {text}")
        return

    if text.startswith("/check"):
        handle_check_command()


def auto_check_timer(stop_event: threading.Event):
    """Run checks at scheduled times (9am, 1pm, 5pm)."""
    now = datetime.now()
    today = now.date()

    # Pre-populate with already-passed hours so we don't fire them on startup
    checked_today = {(today, h) for h in SCHEDULED_CHECK_HOURS if now.hour >= h}

    while not stop_event.is_set():
        now = datetime.now()
        today = now.date()

        # Reset tracked checks at midnight
        if checked_today and next(iter(checked_today))[0] != today:
            checked_today.clear()

        for hour in SCHEDULED_CHECK_HOURS:
            key = (today, hour)
            if key not in checked_today and now.hour >= hour:
                checked_today.add(key)
                print(f"\n[{now.strftime('%Y-%m-%d %H:%M:%S')}] Running scheduled check ({hour}:00)...")
                run_check_and_notify()

        stop_event.wait(60)  # Check every minute


def run_service() -> None:
    """Service mode: Telegram bot with auto-checks and auto-shutdown."""
    if not TELEGRAM_CONFIG:
        print("Error: Telegram not configured. Create telegram_config.json")
        sys.exit(1)

    stop_event = threading.Event()

    print("=" * 60)
    print("Visa Status Bot - Service Mode")
    print("=" * 60)
    print(f"Scheduled checks: {', '.join(f'{h}:00' for h in SCHEDULED_CHECK_HOURS)}")
    print(f"Allowed users: {TELEGRAM_CONFIG.get('allowed_users', [])}")
    print("=" * 60)

    # Start auto-check timer
    timer_thread = threading.Thread(target=auto_check_timer, args=(stop_event,), daemon=True)
    timer_thread.start()

    print("\nListening for commands... (Ctrl+C to stop)")

    offset = 0

    try:
        last_error_time = None
        error_count = 0
        while True:
            updates = get_telegram_updates(offset=offset, timeout=30)

            if updates is None:
                now = time.time()
                # Reset error count if last error was more than 10 minutes ago
                if last_error_time and (now - last_error_time) > 600:
                    error_count = 0
                error_count += 1
                last_error_time = now
                backoff = min(error_count * 30, 300)  # Max 5 minutes
                print(f"Network error, backing off for {backoff}s (error #{error_count})")
                time.sleep(backoff)
                continue

            # Only reset after 3 consecutive successes worth of time (stable connection)
            if last_error_time and (time.time() - last_error_time) > 120:
                error_count = 0
                last_error_time = None

            for update in updates:
                offset = update["update_id"] + 1
                handle_command(update)

    except KeyboardInterrupt:
        print("\nBot stopped.")
    finally:
        stop_event.set()


# --- Interactive Mode ---

def run_interactive():
    """Interactive mode: run a single check with browser GUI."""
    print("=" * 60)
    print("CEAC Visa Status Check")
    print("=" * 60)
    print(f"Application ID: {CONFIG['application_id']}")
    print(f"Location: {CONFIG['location']}")
    print("=" * 60)

    print("\nStarting status check...")
    status = check_visa_status(headless=False)

    if status.startswith("Error:"):
        print("\n" + "=" * 60)
        print("STATUS CHECK FAILED:")
        print("=" * 60)
        print(status)
        print("=" * 60)
        sys.exit(1)

    save_result(status)

    print("\n" + "=" * 60)
    print("STATUS RESULT:")
    print("=" * 60)
    print(status)
    print("=" * 60)
    print(f"\nResult saved to: {RESULTS_FILE}")


# --- Entry Point ---

def main():
    parser = argparse.ArgumentParser(description="CEAC Visa Status Check Bot")
    parser.add_argument(
        "--serve", "-s",
        action="store_true",
        help="Service mode: Telegram bot with auto-checks every 6 hours, stops after 24 hours"
    )
    args = parser.parse_args()

    if args.serve:
        run_service()
    else:
        run_interactive()


if __name__ == "__main__":
    main()
