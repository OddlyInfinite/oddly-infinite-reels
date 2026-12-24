
"""
ODDLY INFINITE — Clinical Research Engine

Reads topics.csv, researches a physiotherapy condition using Gemini
with Google Search grounding, validates the JSON report, and saves it.

Current topics.csv format:
topic,body_region,series,priority,status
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


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
TOPICS_FILE = ROOT_DIR / "topics.csv"
OUTPUT_DIR = ROOT_DIR / "output" / "research"

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
REQUEST_TIMEOUT_MS = 180000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. GEMINI CONNECTION
# --------------------------------------------------

def create_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Set your Gemini API key as an environment variable."
        )

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS
        )
    )


# --------------------------------------------------
# 3. LOAD TOPICS
# --------------------------------------------------

def load_topics():
    if not TOPICS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find topics.csv at: {TOPICS_FILE}"
        )

    with TOPICS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("topics.csv is empty.")

        columns = {
            name.strip().lower()
            for name in reader.fieldnames
            if name
        }

        topics = []

        # Support the current CSV format.
        current_format = {
            "topic",
            "body_region",
            "series",
            "priority",
            "status"
        }

        # Also support the older CSV format.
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
                "topics.csv has an unsupported format. "
                "Expected either:\n"
                "topic,body_region,series,priority,status\n"
                "or:\n"
                "topic_id,condition,body_region,audience,priority"
            )

        for row in reader:

            row = {
                key.strip().lower(): (
                    value.strip() if value else ""
                )
                for key, value in row.items()
                if key
            }

            if csv_format == "current":

                condition = row.get("topic", "")
                topic_id = row.get("priority", "")

                topic = {
                    "topic_id": topic_id,
                    "condition": condition,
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
                    f"Topic '{topic['condition']}' has no topic ID or priority."
                )

            if not topic["body_region"]:
                raise ValueError(
                    f"Topic '{topic['condition']}' has no body region."
                )

            topics.append(topic)

    if not topics:
        raise ValueError("No valid topics were found in topics.csv.")

    return topics


def get_topic(topic_name=None, topic_id=None):

    topics = load_topics()

    if topic_id is not None:

        for topic in topics:
            if str(topic["topic_id"]) == str(topic_id):
                return topic

        available = ", ".join(
            str(topic["topic_id"]) + ": " + topic["condition"]
            for topic in topics
        )

        raise ValueError(
            f"Topic ID '{topic_id}' was not found. "
            f"Available topics: {available}"
        )

    if topic_name:

        for topic in topics:
            if topic["condition"].casefold() == topic_name.casefold():
                return topic

        raise ValueError(
            f"Topic '{topic_name}' was not found in topics.csv."
        )

    raise ValueError("Provide a topic name or topic ID.")


# --------------------------------------------------
# 4. BUILD CLINICAL RESEARCH PROMPT
# --------------------------------------------------

def build_research_prompt(topic):

    return f"""
You are a multidisciplinary clinical research assistant
supporting ODDLY INFINITE, a physiotherapy education studio.

Your task is to create a detailed, evidence-informed clinical
research report for a patient-facing educational video.

CONDITION: {topic['condition']}
BODY REGION: {topic['body_region']}
TARGET AUDIENCE: {topic['audience']}
CONTENT SERIES: {topic['series']}
TOPIC STATUS: {topic['status']}

IMPORTANT CLINICAL INSTRUCTIONS:

1. Use reliable and current medical evidence.
2. Prioritize systematic reviews, clinical practice guidelines,
   peer-reviewed research, and reputable medical organizations.
3. Use Google Search to investigate the condition.
4. Do not invent studies, authors, journals, publication dates,
   DOI numbers, or URLs.
5. Clearly distinguish established evidence from uncertain or
   emerging evidence.
6. Explain medical terminology in patient-friendly language.
7. Do not make unsupported claims about causes, recovery times,
   or treatment effectiveness.
8. Do not imply that every patient has the same symptoms or
   requires the same treatment.
9. Include appropriate clinical caveats.
10. This report will require review by a licensed physiotherapist
    before publication.

RESEARCH REQUIREMENTS:

A. OVERVIEW
Explain what the condition is, what structure or structures
are involved, how common it is when reliable evidence exists,
and why patients may develop it.

B. ANATOMY
Explain the relevant anatomy in detail.
Identify bones, joints, muscles, tendons, ligaments, nerves,
discs, and other relevant structures.
Explain their anatomical relationships.
Describe the structures that should appear in a 3D animation.

C. NORMAL BIOMECHANICS
Explain how the body region normally functions.
Describe relevant joint movement, muscle function, loading,
force transmission, and movement mechanics.

D. PATHOPHYSIOLOGY
Explain what happens in the body during this condition.
Describe the biological and mechanical processes involved.
Explain the sequence of tissue changes where established.
Distinguish confirmed mechanisms from proposed mechanisms.

E. SYMPTOMS
Explain common symptoms, their possible mechanisms,
typical patterns, and relevant variations.
Explain why symptoms may differ between patients.

F. DIAGNOSTIC CONSIDERATIONS
Explain how clinicians assess the condition.
Include relevant history, physical examination findings,
and investigations when appropriate.
Discuss differential diagnoses.
Explain the limitations of diagnostic tests and imaging.
Do not present an imaging finding as proof of symptoms
without appropriate clinical context.

G. PHYSIOTHERAPY MANAGEMENT
Explain evidence-informed conservative management.
Include education, exercise therapy, progressive loading,
mobility, strengthening, functional rehabilitation,
and other relevant interventions.
Explain the purpose of each intervention.
Discuss progression and factors that influence recovery.
Avoid prescribing one universal treatment protocol.

H. RED FLAGS
Identify symptoms or clinical findings that require
urgent medical assessment.
Explain why they matter.
Distinguish emergency symptoms from findings that require
routine medical referral.

I. ANIMATION BLUEPRINT
Create a detailed visual plan for a 60-second cinematic
educational video.

Include:
- Scene number
- Approximate time range
- Visual description
- Anatomical structures shown
- Camera movement
- Labels and on-screen text
- Voiceover explanation
- Transition to the next scene

The animation should be scientifically accurate.
Include a tiny cartoon anatomical guide character travelling
inside the relevant body region where appropriate.
The character must not obscure important anatomy.

J. EVIDENCE QUALITY
Identify the strength and limitations of the available evidence.
Explain where findings are consistent, conflicting, or uncertain.
Do not assign formal evidence grades unless they are justified.

OUTPUT FORMAT:

Return ONLY valid JSON.
Do not include Markdown code fences or commentary.

Use this exact structure:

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

Only include references that you can identify with reasonable
confidence. Do not fabricate missing bibliographic information.

For the animation blueprint, provide approximately 6–10 scenes
that together cover 60 seconds.

The final report must be detailed enough to guide a clinical
educational scriptwriter and a 3D anatomy animation artist.
"""


# --------------------------------------------------
# 5. EXTRACT JSON
# --------------------------------------------------

def extract_json(response_text):

    if not response_text:
        raise ValueError("Gemini returned an empty response.")

    text = response_text.strip()

    # Remove Markdown code fences if Gemini includes them.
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

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "Gemini response did not contain valid JSON."
            )

        report = json.loads(text[start:end + 1])

    if not isinstance(report, dict):
        raise ValueError("The research report must be a JSON object.")

    return report


# --------------------------------------------------
# 6. VALIDATE REPORT
# --------------------------------------------------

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

    if report.get("condition", "").casefold() != topic["condition"].casefold():
        raise ValueError(
            "The condition in Gemini's report does not match the selected topic."
        )

    if not isinstance(report.get("sections"), dict):
        raise ValueError("The report is missing its sections object.")

    missing = [
        section
        for section in required_sections
        if section not in report["sections"]
    ]

    if missing:
        raise ValueError(
            "Missing research sections: " + ", ".join(missing)
        )

    for section in required_sections:

        if not isinstance(report["sections"][section], (dict, list)):
            raise ValueError(
                f"Research section '{section}' has an invalid format."
            )

    if not isinstance(report.get("references"), list):
        raise ValueError("References must be a list.")

    if not isinstance(report.get("uncertainties", []), list):
        raise ValueError("Uncertainties must be a list.")

    if not isinstance(report.get("publication_warnings", []), list):
        raise ValueError("Publication warnings must be a list.")

    report["clinical_review_required"] = True

    return report


# --------------------------------------------------
# 7. EXTRACT GOOGLE SEARCH GROUNDING SOURCES
# --------------------------------------------------

def extract_grounding_sources(response):

    sources = []
    search_queries = []

    candidates = getattr(response, "candidates", None) or []

    for candidate in candidates:

        metadata = getattr(
            candidate,
            "grounding_metadata",
            None
        )

        if metadata is None:
            continue

        queries = getattr(
            metadata,
            "web_search_queries",
            None
        ) or []

        for query in queries:
            if query not in search_queries:
                search_queries.append(query)

        chunks = getattr(
            metadata,
            "grounding_chunks",
            None
        ) or []

        for chunk in chunks:

            web_source = getattr(chunk, "web", None)

            if web_source is None:
                continue

            url = getattr(web_source, "uri", None)

            if not url:
                continue

            source = {
                "title": getattr(
                    web_source,
                    "title",
                    None
                ) or "Untitled source",
                "url": url
            }

            if source not in sources:
                sources.append(source)

    return sources, search_queries


# --------------------------------------------------
# 8. RUN CLINICAL RESEARCH
# --------------------------------------------------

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

    client = create_gemini_client()
    prompt = build_research_prompt(topic)

    print("\nSending clinical research request to Gemini...")
    print("Google Search grounding is enabled.")
    print("This may take a few minutes.")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ],
            temperature=0.2
        )
    )

    response_text = response.text

    if not response_text:
        raise RuntimeError(
            "Gemini did not produce a text research report."
        )

    print("\nResearch response received.")
    print("Extracting Google Search grounding sources...")
    print("Validating JSON structure...")

    report = extract_json(response_text)
    report = validate_report(report, topic)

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

    grounding_sources, search_queries = (
        extract_grounding_sources(response)
    )

    report["google_search_grounding"] = {
        "enabled": True,
        "sources": grounding_sources,
        "search_queries": search_queries
    }

    report["source_verification_status"] = (
        "AI-generated references and Google Search sources "
        "require independent clinical verification."
    )

    return report


# --------------------------------------------------
# 9. SAVE RESEARCH REPORT
# --------------------------------------------------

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


# --------------------------------------------------
# 10. COMMAND LINE INTERFACE
# --------------------------------------------------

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
            "Google Search grounding sources: "
            f"{len(report['google_search_grounding']['sources'])}"
        )

        print(
            "\nIMPORTANT: This is an AI-generated research draft. "
            "Verify all references, clinical claims, and "
            "recommendations before using it for patient education."
        )

    except Exception as error:

        print("\nRESEARCH FAILED")
        print(f"Reason: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
