
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import types


# ------------------------------------------------------------
# ODDLY INFINITE — 60-SECOND PHYSIOTHERAPY SCRIPT ENGINE
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = PROJECT_ROOT / "output" / "research"
SCRIPT_DIR = PROJECT_ROOT / "output" / "scripts"

MODEL_NAME = "gemini-3.8-flash"
REQUEST_TIMEOUT_MS = 180000

MIN_SCENES = 6
MAX_SCENES = 8
TARGET_DURATION = 60


def make_slug(text):
    """Convert a condition name into a safe filename."""
    slug = text.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    return slug.strip("_")


def load_research_report(topic_id=None, input_path=None):
    """Load the relevant research JSON report."""

    if input_path:
        path = Path(input_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        if not path.exists():
            raise FileNotFoundError(
                f"Research report not found: {path}"
            )

        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)

    if not RESEARCH_DIR.exists():
        raise FileNotFoundError(
            f"Research folder does not exist: {RESEARCH_DIR}"
        )

    reports = list(RESEARCH_DIR.glob("*.json"))

    if not reports:
        raise FileNotFoundError(
            "No research JSON reports were found. "
            "Run research.py first."
        )

    if topic_id is not None:
        matching_reports = []

        for path in reports:
            try:
                with path.open("r", encoding="utf-8-sig") as file:
                    report = json.load(file)

                if str(report.get("topic_id", "")) == str(topic_id):
                    matching_reports.append((path, report))

            except (json.JSONDecodeError, OSError):
                continue

        if not matching_reports:
            raise FileNotFoundError(
                f"No research report found for topic ID {topic_id}."
            )

        if len(matching_reports) > 1:
            raise ValueError(
                f"Multiple reports found for topic ID {topic_id}. "
                "Use --input to select the correct report."
            )

        return matching_reports[0][1]

    if len(reports) == 1:
        with reports[0].open("r", encoding="utf-8-sig") as file:
            return json.load(file)

    raise ValueError(
        "More than one research report exists. "
        "Specify --topic-id or --input."
    )


def validate_research(report):
    """Check that the research report contains the information needed."""

    if not isinstance(report, dict):
        raise ValueError("Research report must be a JSON object.")

    condition = report.get("condition")
    sections = report.get("sections")

    if not condition:
        raise ValueError("Research report is missing 'condition'.")

    if not isinstance(sections, dict):
        raise ValueError("Research report is missing its sections.")

    required_sections = [
        "overview",
        "anatomy",
        "pathophysiology",
        "symptoms",
        "physiotherapy_management",
        "red_flags",
    ]

    missing = [
        section
        for section in required_sections
        if section not in sections
    ]

    if missing:
        raise ValueError(
            "Research report is missing required sections: "
            + ", ".join(missing)
        )


def build_prompt(report):
    """Create the clinical and creative instructions for Gemini."""

    research_text = json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    )

    return f"""
You are the senior medical education scriptwriter for ODDLY INFINITE,
a cinematic 3D physiotherapy education channel.

Your task is to convert the supplied clinical research report into
one accurate, engaging, patient-friendly Instagram Reel script.

VIDEO REQUIREMENTS
- Total runtime: exactly 60 seconds.
- Audience: general patients and the public.
- Style: cinematic, visually rich, scientifically grounded 3D anatomy.
- Narration: clear, natural, easy to understand.
- Target narration length: approximately 110–130 words.
- Use 6 to 8 scenes.
- Every scene must have a precise start time, end time and duration.
- Scene durations must add up to exactly 60 seconds.
- Scenes must run continuously from 0 to 60 with no gaps or overlaps.

ODDLY INFINITE VISUAL IDENTITY
A tiny blue cartoon guide named Pip travels through the body.
Pip is a visual guide, not a clinician and not a source of medical advice.
Use Pip to help viewers understand anatomy and biological processes.
Keep Pip visually consistent throughout the video.
Do not let Pip obscure important anatomical structures.

STORY STRUCTURE
Build a coherent story with:
1. A strong opening hook.
2. A brief explanation of normal anatomy.
3. What changes in the condition.
4. How those changes may produce symptoms.
5. What physiotherapy and recovery may involve.
6. Relevant warning signs, explained calmly and accurately.
7. A concise closing message and educational disclaimer.

CLINICAL ACCURACY RULES
- Use the supplied research report as the primary source.
- Do not invent facts, statistics, research findings, diagnoses or treatments.
- Do not turn associations into proven cause-and-effect relationships.
- Do not imply that every patient experiences the same symptoms.
- Do not imply that imaging findings always explain pain.
- Do not make absolute claims where the research describes uncertainty.
- Do not promise a cure, a recovery timeline or a guaranteed outcome.
- Do not suggest that one exercise or movement is appropriate for everyone.
- Do not prescribe a personalised treatment plan.
- Describe physiotherapy in general educational terms.
- Do not claim that exercise physically repairs or realigns anatomy unless
  the supplied evidence clearly supports that exact statement.
- Do not portray normal movement as inherently damaging.
- Do not simplify immune or inflammatory processes into misleading claims.
- Do not invent red flags. Use only warning signs supported by the report.
- Present urgent warning signs clearly without sensationalising them.
- If the report is uncertain or incomplete, use cautious language or omit
  the unsupported detail.

IMPORTANT CLINICAL GUARDRAILS
For lumbar disc herniation and similar spinal conditions:
- Do not claim that bending or flexion automatically causes a herniation.
- Do not imply every herniation compresses a nerve.
- Do not imply that all back pain is caused by a disc.
- Do not prescribe repeated extension or any directional exercise to everyone.
- Do not claim that physiotherapy restores spinal alignment.
- Explain that symptoms and recovery vary between individuals.

VOICEOVER
- Write narration that can realistically be spoken within 60 seconds.
- Prefer short, natural sentences.
- Avoid unnecessary medical jargon.
- Explain essential medical terms in plain language.
- Do not put production directions inside the spoken narration.
- Keep the entire narration approximately 110–130 words.
- Do not pad the script with repeated information.

VISUAL DIRECTION
Every scene must describe:
- What the viewer sees.
- Which anatomical structures are visible.
- Which labels appear on screen.
- Camera movement.
- How the scene transitions.
- What Pip is doing.

Use cinematic 3D visuals, realistic tissue textures, clear anatomical
relationships, controlled lighting and purposeful camera movement.
Labels must identify structures accurately and must not clutter the frame.

OUTPUT FORMAT
Return ONLY valid JSON. Do not use Markdown fences or explanatory text.

Use exactly this structure:

{{
  "condition": "Condition name",
  "channel": "ODDLY INFINITE",
  "audience": "Patients and general public",
  "video_duration_seconds": 60,
  "visual_style": "Cinematic 3D medical animation",
  "guide_character": "Pip",
  "hook": "Opening hook",
  "voiceover_word_count": 0,
  "estimated_voiceover_seconds": 0,
  "scenes": [
    {{
      "scene_number": 1,
      "start_time": 0,
      "end_time": 8,
      "duration_seconds": 8,
      "scene_purpose": "Purpose of this scene",
      "voiceover": "Exact words spoken by the narrator.",
      "visual_description": "Detailed visual description.",
      "anatomical_structures_shown": [
        "Structure name"
      ],
      "labels": [
        "Accurate anatomical label"
      ],
      "on_screen_text": "Short text shown to the viewer",
      "camera_movement": "Camera direction and movement",
      "pip_action": "What Pip does in this scene",
      "transition": "Transition into the next scene"
    }}
  ],
  "closing_message": "Final educational message",
  "disclaimer": "General educational information only; not a substitute for individual assessment.",
  "clinical_review_required": true,
  "clinical_review_notes": [],
  "source_references": [],
  "source_verification_status": "References are inherited from the research report and have not been independently verified."
}}

JSON RULES
- Use 6–8 scenes.
- Use numeric values for all timestamps and durations.
- The first scene starts at 0 seconds.
- The final scene ends at 60 seconds.
- All scenes must be continuous, with no gaps or overlaps.
- Each scene's duration_seconds must equal end_time minus start_time.
- voiceover_word_count must equal the actual total narration word count.
- estimated_voiceover_seconds should be a reasonable estimate.
- Include the research report's references in source_references.
- Include clinical uncertainties or publication warnings in clinical_review_notes.
- Set clinical_review_required to true.
- Do not invent reference details.
- Do not add fields outside the requested JSON structure.

CLINICAL RESEARCH REPORT:
{research_text}
"""


def count_words(scenes):
    """Count spoken narration words across all scenes."""
    narration = " ".join(
        scene.get("voiceover", "")
        for scene in scenes
    )

    return len(re.findall(r"\b[\w'-]+\b", narration))


def validate_script(script):
    """Validate script structure, scene timing and narration length."""

    errors = []

    if not isinstance(script, dict):
        return ["The generated script is not a JSON object."]

    required_fields = [
        "condition",
        "video_duration_seconds",
        "hook",
        "voiceover_word_count",
        "scenes",
        "clinical_review_required",
        "source_references",
    ]

    for field in required_fields:
        if field not in script:
            errors.append(f"Missing top-level field: {field}")

    scenes = script.get("scenes")

    if not isinstance(scenes, list):
        return errors + ["'scenes' must be a list."]

    if not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        errors.append(
            f"Script must contain {MIN_SCENES}–{MAX_SCENES} scenes."
        )

    expected_start = 0

    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            errors.append(f"Scene {index + 1} is not an object.")
            continue

        required_scene_fields = [
            "scene_number",
            "start_time",
            "end_time",
            "duration_seconds",
            "voiceover",
            "visual_description",
            "anatomical_structures_shown",
            "labels",
            "on_screen_text",
            "camera_movement",
            "pip_action",
            "transition",
        ]

        for field in required_scene_fields:
            if field not in scene:
                errors.append(
                    f"Scene {index + 1} is missing '{field}'."
                )

        try:
            start = float(scene["start_time"])
            end = float(scene["end_time"])
            duration = float(scene["duration_seconds"])

            if start != expected_start:
                errors.append(
                    f"Scene {index + 1} must start at "
                    f"{expected_start} seconds, not {start}."
                )

            if end - start != duration:
                errors.append(
                    f"Scene {index + 1} has an incorrect duration."
                )

            if end <= start:
                errors.append(
                    f"Scene {index + 1} has an invalid time range."
                )

            expected_start = end

        except (KeyError, TypeError, ValueError):
            errors.append(
                f"Scene {index + 1} has invalid timing values."
            )

    if scenes and expected_start != TARGET_DURATION:
        errors.append(
            f"Final scene must end at {TARGET_DURATION} seconds; "
            f"it currently ends at {expected_start}."
        )

    actual_word_count = count_words(scenes)

    if not 90 <= actual_word_count <= 140:
        errors.append(
            f"Narration contains {actual_word_count} words. "
            "Aim for 90–140 words."
        )

    if script.get("voiceover_word_count") != actual_word_count:
        errors.append(
            "voiceover_word_count does not match the actual narration."
        )

    if script.get("video_duration_seconds") != TARGET_DURATION:
        errors.append("Video duration must be exactly 60 seconds.")

    if script.get("clinical_review_required") is not True:
        errors.append("clinical_review_required must be true.")

    if not isinstance(script.get("source_references"), list):
        errors.append("source_references must be a list.")

    return errors


def generate_script(report):
    """Generate the video script using Gemini."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY was not found. "
            "Set your API key in PowerShell before running this script."
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS
        )
    )

    prompt = build_prompt(report)

    print("\nConnecting to Gemini...")
    print(f"Model: {MODEL_NAME}")
    print("Generating the 60-second video script...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.35,
        ),
    )

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    try:
        script = json.loads(response.text)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Gemini did not return valid JSON."
        ) from error

    # Calculate the actual narration word count.
    if isinstance(script.get("scenes"), list):
        actual_count = count_words(script["scenes"])
        script["voiceover_word_count"] = actual_count

    script["estimated_voiceover_seconds"] = round(
        count_words(script.get("scenes", [])) / 130 * 60,
        1
    )

    return script


def save_script(script):
    """Save the generated script as a JSON file."""

    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    condition = script.get("condition", "unknown_condition")
    filename = make_slug(condition) + "_script.json"
    output_path = SCRIPT_DIR / filename

    script["generated_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            script,
            file,
            ensure_ascii=False,
            indent=2
        )

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate a 60-second ODDLY INFINITE video script."
    )

    parser.add_argument(
        "--topic-id",
        type=str,
        help="Topic ID from topics.csv and the research report."
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Optional path to a specific research JSON file."
    )

    args = parser.parse_args()

    try:
        print("=" * 60)
        print("ODDLY INFINITE — SCRIPT GENERATION ENGINE")
        print("=" * 60)

        report = load_research_report(
            topic_id=args.topic_id,
            input_path=args.input
        )

        validate_research(report)

        print(f"\nCondition: {report['condition']}")
        print("Research report loaded successfully.")

        script = generate_script(report)

        errors = validate_script(script)

        if errors:
            print("\nSCRIPT VALIDATION FAILED:")
            for error in errors:
                print(f"- {error}")

            raise ValueError(
                "The generated script did not pass validation. "
                "No script file was saved."
            )

        output_path = save_script(script)

        print("\n" + "=" * 60)
        print("SCRIPT GENERATED SUCCESSFULLY")
        print("=" * 60)
        print(f"Condition: {script['condition']}")
        print(f"Scenes: {len(script['scenes'])}")
        print(f"Duration: {script['video_duration_seconds']} seconds")
        print(f"Narration words: {script['voiceover_word_count']}")
        print(f"Saved file: {output_path}")

        print("\nIMPORTANT:")
        print("The script requires clinical review before publication.")
        print("Research references have not been independently verified.")

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
