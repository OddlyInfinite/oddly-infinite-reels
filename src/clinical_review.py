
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
# ODDLY INFINITE — CLINICAL QUALITY CONTROL ENGINE
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_ROOT / "output" / "scripts"
REVIEW_DIR = PROJECT_ROOT / "output" / "clinical_reviews"

MODEL_NAME = "gemini-3.8-flash"
REQUEST_TIMEOUT_MS = 180000


def make_slug(text):
    """Create a safe filename."""
    slug = text.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    return slug.strip("_")


def load_script(input_path=None, topic_id=None):
    """Load a generated script."""

    if input_path:
        path = Path(input_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        if not path.exists():
            raise FileNotFoundError(
                f"Script not found: {path}"
            )

        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)

    if not SCRIPT_DIR.exists():
        raise FileNotFoundError(
            f"Script folder does not exist: {SCRIPT_DIR}"
        )

    scripts = list(SCRIPT_DIR.glob("*_script.json"))

    if not scripts:
        raise FileNotFoundError(
            "No generated scripts were found."
        )

    if topic_id is not None:
        research_dir = PROJECT_ROOT / "output" / "research"

        matches = []

        for path in scripts:
            try:
                with path.open("r", encoding="utf-8-sig") as file:
                    script = json.load(file)

                if str(script.get("topic_id", "")) == str(topic_id):
                    matches.append(script)

            except (json.JSONDecodeError, OSError):
                continue

        # The current script generator does not add topic_id.
        # If there is only one script, use it.
        if not matches and len(scripts) == 1:
            with scripts[0].open("r", encoding="utf-8-sig") as file:
                return json.load(file)

        if len(matches) == 1:
            return matches[0]

        raise ValueError(
            "Could not uniquely identify the script using topic ID. "
            "Use --input with the exact script path."
        )

    if len(scripts) == 1:
        with scripts[0].open("r", encoding="utf-8-sig") as file:
            return json.load(file)

    raise ValueError(
        "Multiple scripts found. Use --input to select one."
    )


def validate_script_structure(script):
    """Check basic structural and timing requirements."""

    errors = []

    if not isinstance(script, dict):
        return ["Script must be a JSON object."]

    if not script.get("condition"):
        errors.append("Condition name is missing.")

    scenes = script.get("scenes")

    if not isinstance(scenes, list) or not scenes:
        return errors + ["Script has no valid scene list."]

    if not 6 <= len(scenes) <= 8:
        errors.append("Script must contain between 6 and 8 scenes.")

    expected_start = 0

    for index, scene in enumerate(scenes):
        try:
            start = float(scene["start_time"])
            end = float(scene["end_time"])
            duration = float(scene["duration_seconds"])

            if start != expected_start:
                errors.append(
                    f"Scene {index + 1}: timing gap or overlap."
                )

            if end - start != duration:
                errors.append(
                    f"Scene {index + 1}: duration mismatch."
                )

            if end <= start:
                errors.append(
                    f"Scene {index + 1}: invalid time range."
                )

            expected_start = end

        except (KeyError, TypeError, ValueError):
            errors.append(
                f"Scene {index + 1}: missing or invalid timing."
            )

    if expected_start != 60:
        errors.append(
            f"Final scene ends at {expected_start}, not 60 seconds."
        )

    narration = " ".join(
        str(scene.get("voiceover", ""))
        for scene in scenes
    )

    word_count = len(
        re.findall(r"\b[\w'-]+\b", narration)
    )

    if not 90 <= word_count <= 140:
        errors.append(
            f"Narration has {word_count} words; target is 90–140."
        )

    return errors


def build_review_prompt(script):
    """Build a detailed clinical review prompt."""

    script_text = json.dumps(
        script,
        ensure_ascii=False,
        indent=2
    )

    return f"""
You are an independent senior clinical quality reviewer for ODDLY INFINITE,
a physiotherapy and patient education video production studio.

You are reviewing a 60-second patient education video script.

Your task is to identify clinical inaccuracies, misleading explanations,
safety concerns, anatomical errors and unsupported claims.

IMPORTANT:
You are a quality-control assistant, not a licensed clinician.
Your output must not be treated as final medical approval.
A qualified physiotherapist or appropriate clinician must review the script.

REVIEW THE FOLLOWING AREAS:

1. CLINICAL ACCURACY
- Are the explanations medically reasonable?
- Are cause-and-effect statements justified?
- Are uncertain mechanisms described cautiously?
- Are symptoms presented as variable rather than universal?
- Are recovery claims supported and appropriately qualified?

2. ANATOMICAL ACCURACY
- Are structures correctly named?
- Are their anatomical relationships correct?
- Are nerve roots, discs, muscles and surrounding structures
  represented appropriately?
- Are any visual descriptions likely to produce misleading anatomy?

3. PATHOPHYSIOLOGY
- Is the disease or injury mechanism explained correctly?
- Are biological processes oversimplified?
- Are inflammation, tissue changes and nerve irritation described
  without unsupported certainty?

4. PHYSIOTHERAPY MANAGEMENT
- Are treatment recommendations individualized?
- Are exercises presented as universally suitable?
- Are unsupported treatment promises present?
- Does the script distinguish general education from personal advice?

5. PATIENT SAFETY
- Are urgent warning signs sufficiently clear?
- Are emergency instructions appropriate?
- Could a viewer be encouraged to delay necessary assessment?
- Are there any dangerous or misleading statements?

For lumbar disc herniation, pay special attention to:
- Disc herniation does not always cause symptoms.
- Imaging findings do not automatically explain pain.
- Herniation does not always produce nerve compression.
- Normal spinal movement should not be portrayed as inherently damaging.
- Flexion or extension exercises must not be prescribed universally.
- Cauda equina warning signs must be communicated accurately.
- New saddle sensory changes and new bladder or bowel dysfunction
  require urgent medical assessment.
- Spontaneous disc regression can occur but is not guaranteed.
- Physiotherapy can support function and recovery but must not be
  described as guaranteed anatomical repair.

6. COMMUNICATION QUALITY
- Is the script understandable to the general public?
- Is the medical terminology explained?
- Is the tone reassuring without making false promises?
- Is the message suitable for a 60-second educational Reel?

7. REFERENCES
- Identify references that appear incomplete, suspicious or potentially
  mismatched to the claims.
- Do not claim that you have verified a DOI or publication unless
  verification is actually available.
- Distinguish bibliographic concerns from clinical concerns.

SEVERITY LEVELS:

CRITICAL:
Potentially dangerous patient advice, major safety omissions,
or serious clinical misinformation.

HIGH:
Significant clinical or anatomical inaccuracies that should be corrected
before production.

MODERATE:
Meaningful oversimplification, unsupported claims or unclear explanations.

LOW:
Minor wording, presentation or educational improvements.

OUTPUT RULES:
Return ONLY valid JSON.
Do not use Markdown fences.
Do not invent references or clinical evidence.

Use this exact structure:

{{
  "condition": "Condition name",
  "review_type": "Independent AI clinical quality review",
  "overall_status": "REQUIRES_CLINICAL_REVIEW",
  "production_recommendation": "DO_NOT_PRODUCE_UNTIL_REVIEWED",
  "risk_summary": "Short summary",
  "scores": {{
    "clinical_accuracy": 0,
    "anatomical_accuracy": 0,
    "patient_safety": 0,
    "patient_communication": 0,
    "visual_accuracy": 0
  }},
  "findings": [
    {{
      "finding_id": "F001",
      "scene_number": 1,
      "severity": "HIGH",
      "category": "Clinical accuracy",
      "original_content": "Exact problematic wording or visual description",
      "problem": "Why this is concerning",
      "recommended_correction": "Specific improvement",
      "reasoning": "Clinical reasoning behind the recommendation"
    }}
  ],
  "missing_information": [],
  "red_flag_review": {{
    "status": "REQUIRES_CLINICAL_REVIEW",
    "identified_concerns": [],
    "recommended_improvements": []
  }},
  "reference_review": {{
    "status": "NOT_INDEPENDENTLY_VERIFIED",
    "concerns": []
  }},
  "scene_reviews": [
    {{
      "scene_number": 1,
      "status": "REVIEW_REQUIRED",
      "comments": []
    }}
  ],
  "recommended_changes": [],
  "human_clinical_signoff_required": true,
  "review_limitations": [
    "AI review cannot replace qualified clinical review.",
    "References have not been independently verified."
  ]
}}

SCORING:
Give each score from 0 to 100.
Scores are screening estimates, not validated clinical measurements.
Do not use high scores to approve publication automatically.

STATUS RULES:
- overall_status must remain REQUIRES_CLINICAL_REVIEW.
- human_clinical_signoff_required must always be true.
- production_recommendation must not indicate final clinical approval.
- If serious problems exist, explicitly recommend corrections before production.

SCRIPT TO REVIEW:

{script_text}
"""


def review_with_gemini(script):
    """Send the script to Gemini for independent quality review."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY was not found in the environment."
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS
        )
    )

    print("\nConnecting to Gemini clinical reviewer...")
    print(f"Model: {MODEL_NAME}")
    print("Reviewing clinical accuracy and patient safety...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=build_review_prompt(script),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty clinical review."
        )

    try:
        review = json.loads(response.text)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Gemini did not return valid review JSON."
        ) from error

    return review


def validate_review(review):
    """Ensure the review follows required safety rules."""

    errors = []

    if not isinstance(review, dict):
        return ["Review must be a JSON object."]

    if review.get("overall_status") != "REQUIRES_CLINICAL_REVIEW":
        errors.append(
            "Review status must remain REQUIRES_CLINICAL_REVIEW."
        )

    if review.get("human_clinical_signoff_required") is not True:
        errors.append(
            "Human clinical sign-off must remain required."
        )

    scores = review.get("scores")

    required_scores = [
        "clinical_accuracy",
        "anatomical_accuracy",
        "patient_safety",
        "patient_communication",
        "visual_accuracy",
    ]

    if not isinstance(scores, dict):
        errors.append("Review scores are missing.")
    else:
        for key in required_scores:
            value = scores.get(key)

            if not isinstance(value, (int, float)):
                errors.append(f"Invalid score: {key}")
            elif not 0 <= value <= 100:
                errors.append(f"Score out of range: {key}")

    if not isinstance(review.get("findings"), list):
        errors.append("Findings must be a list.")

    if not isinstance(review.get("scene_reviews"), list):
        errors.append("Scene reviews must be a list.")

    return errors


def save_review(review):
    """Save review JSON separately from the original script."""

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    condition = review.get("condition", "unknown_condition")
    filename = make_slug(condition) + "_clinical_review.json"
    output_path = REVIEW_DIR / filename

    review["generated_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            review,
            file,
            ensure_ascii=False,
            indent=2
        )

    return output_path


def print_summary(review, output_path):
    """Display a concise review summary."""

    print("\n" + "=" * 60)
    print("CLINICAL QUALITY REVIEW COMPLETED")
    print("=" * 60)

    print(f"Condition: {review.get('condition')}")
    print(f"Status: {review.get('overall_status')}")
    print(
        f"Recommendation: "
        f"{review.get('production_recommendation')}"
    )

    scores = review.get("scores", {})

    print("\nQUALITY SCREENING SCORES:")

    for name, score in scores.items():
        print(f"{name.replace('_', ' ').title()}: {score}/100")

    findings = review.get("findings", [])

    print(f"\nTotal findings: {len(findings)}")

    for severity in ["CRITICAL", "HIGH", "MODERATE", "LOW"]:
        count = sum(
            1
            for finding in findings
            if finding.get("severity") == severity
        )

        print(f"{severity}: {count}")

    print(f"\nSaved review: {output_path}")

    print("\nIMPORTANT:")
    print("This AI review is not clinical sign-off.")
    print("A qualified clinician must review the final content.")


def main():
    parser = argparse.ArgumentParser(
        description="ODDLY INFINITE clinical quality review."
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Path to a specific generated script JSON."
    )

    parser.add_argument(
        "--topic-id",
        type=str,
        help="Optional topic ID."
    )

    args = parser.parse_args()

    try:
        print("=" * 60)
        print("ODDLY INFINITE — CLINICAL QUALITY CONTROL")
        print("=" * 60)

        script = load_script(
            input_path=args.input,
            topic_id=args.topic_id
        )

        print(f"\nCondition: {script.get('condition')}")
        print("Script loaded successfully.")

        structural_errors = validate_script_structure(script)

        if structural_errors:
            print("\nSTRUCTURAL VALIDATION WARNINGS:")

            for error in structural_errors:
                print(f"- {error}")

            raise ValueError(
                "Script structure must be corrected before review."
            )

        print("Script structure and timing passed.")

        review = review_with_gemini(script)

        review_errors = validate_review(review)

        if review_errors:
            print("\nREVIEW VALIDATION ERRORS:")

            for error in review_errors:
                print(f"- {error}")

            raise ValueError(
                "Clinical review output failed validation."
            )

        output_path = save_review(review)

        print_summary(review, output_path)

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
