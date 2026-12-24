
"""
ODDLY INFINITE — Clinical Research Engine
Free-tier compatible version (no Google Search grounding).

Reads topics.csv, researches a physiotherapy condition using
Gemini, validates the JSON report, and saves it locally.
"""

import argparse
import csv
import json
import os
import re
import sys

from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import types


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent

TOPICS_FILE = ROOT_DIR / "topics.csv"
OUTPUT_DIR = ROOT_DIR / "output" / "research"

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

REQUEST_TIMEOUT_MS = 180000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. GEMINI CONNECTION
# ==================================================

def create_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Check your environment variable."
        )

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS
        )
    )


# ==================================================
# 3. LOAD TOPICS
# ==================================================

def load_topics():

    if not TOPICS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find topics.csv: {TOPICS_FILE}"
        )

    with TOPICS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        # Ignore blank lines, including blank lines before the header.
        reader = csv.DictReader(
            line for line in file if line.strip()
        )

        if not reader.fieldnames:
            raise ValueError(
                "topics.csv has no valid header."
            )

        columns = {
            name.strip().lower()
            for name in reader.fieldnames
            if name
        }

        current_format = {
            "topic",
            "body_region",
            "series",
            "priority",
            "status"
        }

        older_format = {
            "topic_id",
            "condition",
            "body_region",
            "audience",
            "priority"
        }

        if current_format.issubset(columns):
            csv_format = "current"

        elif older_format.issubset(columns):
            csv_format = "older"

        else:
            raise ValueError(
                "Unsupported topics.csv format. "
                "Expected topic,body_region,series,priority,status."
            )

        topics = []

        for row in reader:

            row = {
                key.strip().lower(): (
                    value.strip() if value else ""
                )
                for key, value in row.items()
                if key
            }

            if csv_format == "current":

                topic_id = row.get("priority", "")

                topic = {
                    "topic_id": topic_id,
                    "condition": row.get("topic", ""),
                    "body_region": row.get("body_region", ""),
                    "audience": "Patients",
                    "series": row.get("series", ""),
                    "status": row.get("status", ""),
                    "priority": topic_id
                }

            else:

                topic = {
                    "topic_id": row.get("topic_id", ""),
                    "condition": row.get("condition", ""),
                    "body_region": row.get("body_region", ""),
                    "audience": row.get("audience", "Patients") or "Patients",
                    "series": row.get("series", ""),
                    "status": row.get("status", ""),
                    "priority": row.get("priority", "")
                }

            if not topic["condition"]:
                continue

            if not topic["topic_id"]:
                raise ValueError(
                    f"Missing topic ID for {topic['condition']}."
                )

            if not topic["body_region"]:
                raise ValueError(
                    f"Missing body region for {topic['condition']}."
                )

            topics.append(topic)

    if not topics:
        raise ValueError(
            "No valid topics were found in topics.csv."
        )

    return topics


def get_topic(topic_name=None, topic_id=None):

    topics = load_topics()

    if topic_id is not None:

        for topic in topics:

            if str(topic["topic_id"]) == str(topic_id):
                return topic

        raise ValueError(
            f"Topic ID '{topic_id}' was not found."
        )

    if topic_name:

        for topic in topics:

            if (
                topic["condition"].casefold()
                == topic_name.casefold()
            ):
                return topic

        raise ValueError(
            f"Topic '{topic_name}' was not found."
        )

    raise ValueError(
        "Provide a topic name or topic ID."
    )


# ==================================================
# 4. CLINICAL RESEARCH PROMPT
# ==================================================

def build_research_prompt(topic):

    return f"""
You are a multidisciplinary clinical research assistant
working for ODDLY INFINITE, a physiotherapy education studio.

Your task is to research a physiotherapy condition in depth
and produce a scientifically responsible report.

CONDITION: {topic['condition']}
BODY REGION: {topic['body_region']}
AUDIENCE: {topic['audience']}
CONTENT SERIES: {topic['series']}

The final report will be used by a physiotherapist,
scriptwriter, and 3D anatomy animation artist.

IMPORTANT CLINICAL RULES:

1. Prioritize established medical and scientific knowledge.
2. Never invent scientific studies, authors, journals, DOIs,
   publication dates, or URLs.
3. Do not present uncertain mechanisms as established facts.
4. Distinguish correlation from causation.
5. Explain medical terminology in patient-friendly language.
6. Avoid exaggerated claims about treatments or recovery.
7. Avoid suggesting that all patients have identical symptoms.
8. Identify important limitations in the available evidence.
9. Include appropriate safety warnings.
10. This report requires review by a licensed physiotherapist.

RESEARCH SECTIONS:

A. OVERVIEW

Explain:
- What the condition is.
- Which anatomical structures are involved.
- How it develops.
- Common patient presentations.
- Relevant epidemiology where known.

B. ANATOMY

Explain:
- Relevant bones and joints.
- Muscles and tendons.
- Ligaments and connective tissues.
- Nerves and blood vessels where relevant.
- Anatomical relationships.
- Important anatomical landmarks.
- Structures that should be visible in 3D animation.

C. NORMAL BIOMECHANICS

Explain:
- Normal joint movement.
- Muscle function.
- Force transmission.
- Loading and movement mechanics.
- Normal tissue function.
- Relevant functional movements.

D. PATHOPHYSIOLOGY

Explain in detail:
- What happens inside the affected tissue.
- Biological and mechanical mechanisms.
- Inflammatory processes where relevant.
- Tissue degeneration or injury where relevant.
- Nerve involvement where relevant.
- Progression of pathological changes.
- Why symptoms develop.
- Which mechanisms remain uncertain.

Explain the process step by step.

E. SYMPTOMS

Explain:
- Common symptoms.
- Less common symptoms.
- Pain characteristics.
- Functional limitations.
- Symptom mechanisms.
- Factors that aggravate or relieve symptoms.
- Differences between patients.

F. DIAGNOSTIC CONSIDERATIONS

Explain:
- Patient history.
- Clinical examination.
- Relevant physical tests.
- Neurological assessment where appropriate.
- Imaging and investigations.
- Differential diagnoses.
- Diagnostic limitations.

Do not imply that imaging findings always explain symptoms.

G. PHYSIOTHERAPY MANAGEMENT

Explain:
- Patient education.
- Exercise therapy.
- Strengthening.
- Mobility and flexibility.
- Progressive loading.
- Functional rehabilitation.
- Activity modification.
- Relevant manual therapy.
- Other evidence-informed interventions.
- Treatment progression.
- Factors influencing recovery.

Explain the purpose of each intervention.

Do not prescribe one universal protocol for every patient.

H. RED FLAGS

Explain:
- Serious symptoms requiring urgent assessment.
- Emergency warning signs.
- Neurological warning signs where relevant.
- When medical referral is necessary.

I. ANIMATION BLUEPRINT

Design a cinematic 60-second educational animation.

Include approximately 6–10 scenes.

For every scene provide:

- Scene number.
- Start time.
- End time.
- Duration.
- Visual description.
- Anatomical structures shown.
- Camera movement.
- Labels.
- On-screen text.
- Voiceover.
- Transition.

The animation should be anatomically accurate.

Include a tiny cartoon anatomical guide character travelling
inside the relevant body region where appropriate.

The guide character should help patients understand anatomy
without obscuring important structures.

Use cinematic camera movements and realistic 3D anatomy.

J. EVIDENCE QUALITY

Explain:
- Which findings are strongly supported.
- Which findings have limited evidence.
- Areas of scientific disagreement.
- Important research limitations.
- Clinical uncertainties.

Do not invent formal evidence grades.

OUTPUT REQUIREMENTS:

Return ONLY valid JSON.

Do not use Markdown code fences.
Do not add introductory or concluding commentary.

Use this structure:

{{
  "condition": "{topic['condition']}",
  "body_region": "{topic['body_region']}",
  "research_date": "",
  "clinical_review_required": true,

  "sections": {{

    "overview": {{
      "summary": "",
      "key_points": []
    }},

    "anatomy": {{
      "structures": [],
      "anatomical_relationships": [],
      "animation_notes": []
    }},

    "normal_biomechanics": {{
      "explanation": "",
      "key_mechanics": []
    }},

    "pathophysiology": {{
      "explanation": "",
      "stages_or_processes": [],
      "evidence_uncertainties": []
    }},

    "symptoms": {{
      "common_symptoms": [],
      "symptom_mechanisms": [],
      "variations": []
    }},

    "diagnostic_considerations": {{
      "clinical_assessment": [],
      "investigations": [],
      "differential_diagnoses": [],
      "limitations": []
    }},

    "physiotherapy_management": {{
      "principles": [],
      "interventions": [],
      "progression": [],
      "patient_education": []
    }},

    "red_flags": {{
      "urgent_findings": [],
      "emergency_findings": []
    }},

    "animation_blueprint": {{
      "total_duration_seconds": 60,
      "scenes": []
    }},

    "evidence_quality": []
  }},

  "references": [],
  "uncertainties": [],
  "publication_warnings": []
}}

REFERENCE REQUIREMENTS:

Each reference should contain:

- title
- authors
- publication_year
- journal_or_organization
- doi_or_url
- evidence_type

Only include references identifiable with reasonable confidence.

If exact bibliographic information is uncertain, do not
fabricate it. Mention the uncertainty in the report.

ANIMATION REQUIREMENTS:

The animation should total approximately 60 seconds.

The report must be detailed enough to guide:
1. A clinical scriptwriter.
2. A physiotherapist reviewing scientific accuracy.
3. A 3D anatomy artist.
4. A video production system.

Make the explanations detailed, structured, and scientifically
responsible rather than superficial.
"""


# ==================================================
# 5. EXTRACT JSON
# ==================================================

def extract_json(response_text):

    if not response_text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    text = response_text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    try:

        report = json.loads(text)

    except json.JSONDecodeError:

        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1:
            raise ValueError(
                "Gemini did not return valid JSON."
            )

        report = json.loads(
            text[start:end + 1]
        )

    if not isinstance(report, dict):
        raise ValueError(
            "Research report must be a JSON object."
        )

    return report


# ==================================================
# 6. VALIDATE REPORT
# ==================================================

def validate_report(report, topic):

    required_sections = [
        "overview",
        "anatomy",
        "normal_biomechanics",
        "pathophysiology",
        "symptoms",
        "diagnostic_considerations",
        "physiotherapy_management",
        "red_flags",
        "animation_blueprint",
        "evidence_quality"
    ]

    condition = report.get("condition", "")

    if condition.casefold() != topic["condition"].casefold():
        raise ValueError(
            "The returned condition does not match the selected topic."
        )

    sections = report.get("sections")

    if not isinstance(sections, dict):
        raise ValueError(
            "The report is missing its sections object."
        )

    missing = [
        section
        for section in required_sections
        if section not in sections
    ]

    if missing:
        raise ValueError(
            "Missing research sections: "
            + ", ".join(missing)
        )

    for section in required_sections:

        if not isinstance(
            sections[section],
            (dict, list)
        ):
            raise ValueError(
                f"Invalid section format: {section}"
            )

    for field in [
        "references",
        "uncertainties",
        "publication_warnings"
    ]:

        if not isinstance(report.get(field, []), list):
            raise ValueError(
                f"{field} must be a list."
            )

    report["clinical_review_required"] = True

    return report


# ==================================================
# 7. RUN CLINICAL RESEARCH
# ==================================================

def research_condition(topic):

    print("\n" + "=" * 60)
    print("ODDLY INFINITE - CLINICAL RESEARCH")
    print("=" * 60)

    print(f"Topic ID: {topic['topic_id']}")
    print(f"Condition: {topic['condition']}")
    print(f"Body region: {topic['body_region']}")
    print(f"Series: {topic['series']}")
    print(f"Audience: {topic['audience']}")
    print(f"Model: {MODEL_NAME}")

    print("\nResearch mode: Gemini without Google Search grounding.")

    client = create_gemini_client()

    prompt = build_research_prompt(topic)

    print("\nSending clinical research request to Gemini...")
    print("This may take a few minutes.")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json"
        )
    )

    response_text = response.text

    if not response_text:
        raise RuntimeError(
            "Gemini did not produce a text research report."
        )

    print("\nResearch response received.")
    print("Extracting JSON...")
    print("Validating research sections...")

    report = extract_json(response_text)

    report = validate_report(
        report,
        topic
    )

    # Add project metadata.

    report["topic_id"] = topic["topic_id"]
    report["series"] = topic["series"]
    report["status"] = topic["status"]
    report["priority"] = topic["priority"]
    report["audience"] = topic["audience"]

    report["research_date"] = datetime.now(
        timezone.utc
    ).date().isoformat()

    report["model_used"] = MODEL_NAME

    report["online_search_enabled"] = False

    report["source_verification_status"] = (
        "References are AI-generated research suggestions. "
        "Independently verify all references and clinical claims "
        "before publication."
    )

    return report


# ==================================================
# 8. SAVE RESEARCH REPORT
# ==================================================

def save_report(report, topic):

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        topic["condition"].lower()
    ).strip("_")

    output_file = (
        OUTPUT_DIR / f"{safe_name}_research.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return output_file


# ==================================================
# 9. COMMAND LINE INTERFACE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="ODDLY INFINITE Clinical Research Engine"
    )

    parser.add_argument(
        "--topic",
        type=str,
        help="Condition name from topics.csv"
    )

    parser.add_argument(
        "--topic-id",
        type=str,
        help="Topic priority/ID from topics.csv"
    )

    args = parser.parse_args()

    if not args.topic and not args.topic_id:
        parser.error(
            "Provide either --topic or --topic-id."
        )

    if args.topic and args.topic_id:
        parser.error(
            "Provide either --topic or --topic-id, not both."
        )

    try:

        topic = get_topic(
            topic_name=args.topic,
            topic_id=args.topic_id
        )

        report = research_condition(topic)

        output_file = save_report(
            report,
            topic
        )

        print("\n" + "=" * 60)
        print("RESEARCH COMPLETED SUCCESSFULLY")
        print("=" * 60)

        print(f"\nCondition: {topic['condition']}")
        print(f"Topic ID: {topic['topic_id']}")
        print(f"Saved report: {output_file}")

        print(
            "References generated: "
            f"{len(report['references'])}"
        )

        print(
            "\nIMPORTANT: This is an AI-generated research draft. "
            "Verify references, clinical claims, and treatment "
            "recommendations before using it for patient education."
        )

    except Exception as error:

        error_text = str(error)

        print("\nRESEARCH FAILED")
        print(f"Reason: {error_text}")

        if (
            "429" in error_text
            or "RESOURCE_EXHAUSTED" in error_text
        ):
            print(
                "\nGemini API quota was exceeded. "
                "Check your Google AI Studio usage and rate limits."
            )

        elif (
            "401" in error_text
            or "403" in error_text
            or "API_KEY" in error_text.upper()
        ):
            print(
                "\nCheck your Gemini API key and project permissions."
            )

        sys.exit(1)


if __name__ == "__main__":
    main()
