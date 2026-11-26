import asyncio
import base64
import json
import os
import re
import threading
from dotenv import load_dotenv
from groq import Groq
from playwright.async_api import async_playwright
import pyttsx3
import speech_recognition as sr

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EDUBRISK_EMAIL = os.getenv("EDUBRISK_EMAIL")
EDUBRISK_PASSWORD = os.getenv("EDUBRISK_PASSWORD")

if not GROQ_API_KEY or not EDUBRISK_EMAIL or not EDUBRISK_PASSWORD:
    raise ValueError(
        "Missing credentials in .env file! Ensure GROQ_API_KEY, EDUBRISK_EMAIL, and EDUBRISK_PASSWORD are set."
    )

groq_client = Groq(api_key=GROQ_API_KEY)


def speak(text):
    """Speaks text out loud every single time by re-initializing the engine."""
    print(f"🗣️ [Boss Voice]: {text}")
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"Speech error: {e}")


def wait_for_start_trigger(announcement):
    """Wait until the user selects a test and presses ENTER."""
    print(f"\n{announcement}")
    input("Press ENTER after selecting a test... ")


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False, args=["--start-maximized"])
        context = await browser.new_context(no_viewport=True)
        page = await context.new_page()

        # Auto-login
        await page.goto("https://app.edubrisk.com/sign-in", timeout=60000)
        await page.wait_for_selector("input[placeholder*='mail']", timeout=10000)
        await page.fill("input[placeholder*='mail']", EDUBRISK_EMAIL)
        await page.fill("input[type='password']", EDUBRISK_PASSWORD)
        await page.click("button[type='submit']")
        await page.wait_for_load_state("networkidle")
        await asyncio.sleep(2)

        await navigate_to_chapter_tests(page)
        first_test = True

        while True:
            if first_test:
                wait_for_start_trigger("Select a test, Boss.")
                first_test = False

            # Find the currently selected test tab.
            await page.wait_for_timeout(500)
            test_page = next(
                (tab for tab in context.pages
                 if "test-attend" in tab.url or "check-answers" in tab.url),
                None,
            )
            if test_page is None:
                test_page = context.pages[-1]

            page = test_page
            await page.bring_to_front()
            score_text = await solve_test_loop(page)

            # Return directly to the test menu; no yes/no confirmation step.
            await page.goto("https://app.edubrisk.com/user/study-room", timeout=60000)
            await page.wait_for_load_state("networkidle")
            await navigate_to_chapter_tests(page)

            score_label = score_text if score_text else "unavailable"
            speak(
                f"Boss it's done at {score_label}, "
            )
            wait_for_start_trigger("Select another test in the browser, Boss.")

        await browser.close()


async def navigate_to_chapter_tests(page):
    """Handles sidebar opening and clicking Chapter Level Tests."""
    try:
        test_module_icon = page.locator(".test-module, .side-icon").first
        await test_module_icon.wait_for(state="attached", timeout=10000)
        await test_module_icon.click(force=True)
        await page.wait_for_timeout(1000)

        test_module_link = page.locator("text='Test Module'").first
        await test_module_link.click(force=True)
        await page.wait_for_load_state("networkidle")
        await page.wait_for_timeout(2000)
    except Exception as e:
        print(f"Sidebar navigation failed ({e}). Navigating via direct URL...")
        await page.goto("https://app.edubrisk.com/user/take-test-home", timeout=60000)
        await page.wait_for_load_state("networkidle")

    try:
        pkg_btn = page.locator("text='NCERT 10 with CBQ'").first
        await pkg_btn.wait_for(state="visible", timeout=5000)
        await pkg_btn.click(force=True)
        await page.wait_for_load_state("networkidle")
        await page.wait_for_timeout(1000)

        chapter_tab = page.locator("text='Chapter Level Tests'").first
        if await chapter_tab.is_visible():
            await chapter_tab.click(force=True)
            await page.wait_for_load_state("networkidle")
    except Exception as e:
        print(f"Notice during tab selection: {e}")


async def solve_test_loop(page):
    question_counter = 1
    max_retries = 3

    while True:
        print(f"\n--- Processing Question #{question_counter} ---")

        # Retry mechanism for loading question content safely
        question_el = None
        for attempt in range(max_retries):
            try:
                await page.wait_for_selector(".question-content", timeout=8000)
                question_el = await page.query_selector(".question-content")
                if question_el:
                    break
            except Exception:
                print(f"Retrying question load ({attempt + 1}/{max_retries})...")
                await asyncio.sleep(2)

        if not question_el:
            speak("Could not load question content. Pausing instead of submitting prematurely.")
            print("⚠️ Safety pause: Check your browser window. Press Enter in terminal when ready to continue or submit manually.")
            input()
            break

        try:
            # Read text first. Capture a screenshot only when the question appears
            # to depend on a diagram/image/graph or the text extraction is inadequate.
            question_text = (await question_el.inner_text()).strip()

            # Extract Options
            options_els = await page.query_selector_all("ul.options > li")
            options_text = []
            for idx, opt in enumerate(options_els):
                txt = await opt.inner_text()
                options_text.append(f"Option Index {idx}: {txt.strip()}")

            if not options_els:
                speak("No options found for this question.")
                break

            # query_selector_all works with Playwright ElementHandle; locator() does not.
            visual_elements = await question_el.query_selector_all("img, svg, canvas, video")
            visual_count = len(visual_elements)
            visual_cues = re.search(
                r"\b(figure|diagram|shown below|shown above|given graph|graph below|image|pictured|look at the figure|from the diagram|refer to the figure)\b",
                question_text,
                re.IGNORECASE,
            )
            needs_vision = visual_count > 0 or bool(visual_cues) or len(question_text) < 20
            image_data_url = None
            if needs_vision:
                screenshot_bytes = await question_el.screenshot()
                base64_image = base64.b64encode(screenshot_bytes).decode("utf-8")
                image_data_url = f"data:image/png;base64,{base64_image}"
                print("Question appears visual; using vision model.")
            else:
                print("Question is readable as text; skipping vision model.")

            # AI inference chooses text or vision based on the question content.
            option_index = get_ai_answer_hybrid(question_text, image_data_url, options_text)
            print(f"AI Selected Option Index: {option_index}")

            # Click Answer Option
            if 0 <= option_index < len(options_els):
                await options_els[option_index].click()
                await page.wait_for_timeout(400)
            else:
                await options_els[0].click()

            # Handle Next Button safely
            next_btn = await page.query_selector("#nextBtn")
            if next_btn and await next_btn.is_visible():
                is_disabled = await next_btn.get_attribute("disabled")
                parent_li = await page.query_selector("li#nextBtn")
                parent_class = (
                    await parent_li.get_attribute("class") if parent_li else ""
                )

                if is_disabled or "disabled" in parent_class:
                    break

                await next_btn.click()
                await page.wait_for_timeout(1200)
                question_counter += 1
            else:
                print("Next button not immediately visible. Checking if test finished...")
                await page.wait_for_timeout(1000)
                break

        except Exception as e:
            print(f"Error during test solving on question #{question_counter}: {e}")
            speak("Encountered an error. Pausing solver for safety.")
            input("Press Enter in the terminal to resume or submit...")
            break

    # SUBMIT AND CONFIRM MODAL
    submit_btn = await page.query_selector(
        ".take-test-footer button, button:has-text('Submit Test'), .btn-submit"
    )
    if submit_btn:
        await submit_btn.click()
        await page.wait_for_timeout(1500)

        try:
            ok_button = page.get_by_role("button", name="OK", exact=True)
            if await ok_button.is_visible():
                await ok_button.click()
                print("Clicked 'OK'! Test submitted successfully!")
            else:
                fallback_ok = await page.query_selector("button:has-text('OK')")
                if fallback_ok:
                    await fallback_ok.click()
                    print("Clicked 'OK' (fallback)! Test submitted successfully!")
        except Exception as e:
            print(f"Error clicking confirmation modal: {e}")

    # ROBUST SCORE EXTRACTION FROM SUMMARY PAGE
    score_text = None
    try:
        print("Waiting for test summary page to load score...")
        await page.wait_for_selector("text=/Your Score/i", timeout=15000)
        await asyncio.sleep(1.5)  # Allow elements to fully render
        page_text = await page.locator("body").inner_text()
        
        match = re.search(r"Your Score\s*([0-9]+\s*/\s*[0-9]+)", page_text, re.IGNORECASE)
        if match:
            score_text = match.group(1).replace(" ", "")
        else:
            match_fallback = re.search(r"([0-9]+\s*/\s*[0-9]+)", page_text)
            if match_fallback:
                score_text = match_fallback.group(1).replace(" ", "")

        print(f"Extracted Score: {score_text}")
    except Exception as e:
        print(f"Could not automatically extract score text: {e}")

    await page.wait_for_timeout(2000)
    return score_text


def get_ai_answer_hybrid(question_text: str, image_data_url: str | None, options: list) -> int:
    """Use the text model for ordinary questions and vision only when needed."""
    system_instruction = (
        "You are an expert tutor for the Indian CBSE Class 10 curriculum. "
        "Solve the multiple-choice question using the supplied question and choices. "
        "Return ONLY JSON in this format: {\"option_index\": <0-based integer index>}"
    )

    def parse_index(raw_content):
        data = json.loads(raw_content.strip())
        index = int(data.get("option_index", 0))
        return index if 0 <= index < len(options) else 0

    # Vision is called only if the caller identified visual content as necessary.
    if image_data_url:
        try:
            vision_prompt = (
                f"Solve the question using the screenshot, including any visual information.\n"
                f"QUESTION TEXT:\n{question_text}\n\nCHOICES:\n{chr(10).join(options)}"
            )
            response = groq_client.chat.completions.create(
                model="qwen/qwen3.6-27b",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": [
                        {"type": "text", "text": vision_prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ]},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return parse_index(response.choices[0].message.content)
        except Exception as vision_err:
            print(f"[Vision Model Error]: {vision_err}. Trying text model...")

    # Text-first path for non-visual questions, and fallback if vision fails.
    try:
        text_prompt = (
            f"Solve this multiple-choice question.\n\nQUESTION:\n{question_text}"
            f"\n\nCHOICES:\n{chr(10).join(options)}"
        )
        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": text_prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        return parse_index(response.choices[0].message.content)
    except Exception as text_err:
        print(f"[Text Model Error]: {text_err}. Defaulting to option index 0.")
        return 0


if __name__ == "__main__":
    asyncio.run(main())