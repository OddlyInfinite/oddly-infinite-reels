
"""
ODDLY INFINITE — Clinical Research Engine

Purpose:
Research physiotherapy conditions using Gemini and Google Search.
Save structured clinical research reports as JSON.

Python: 3.12
SDK: google-genai
API key: GEMINI_API_KEY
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
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

# Supports research.py in either the project root or src/.
FILE_DIR = Path(__file__).resolve().parent

if (FILE_DIR / "topics.csv").exists():
    ROOT_DIR = FILE_DIR
else:
    ROOT_DIR = FILE_DIR.parent

TOPICS_FILE = ROOT_DIR / "topics.csv"
OUTPUT_DIR = ROOT_DIR / "output" / "research"

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

# Allow longer responses for detailed clinical research.
REQUEST_TIMEOUT_MS = 180000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. GEMINI CONNECTION
# --------------------------------------------------

def create_gemini_client():
    """Connect to Gemini using the local environment or GitHub Secret."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Set it in your local environment or GitHub Secrets."
        )

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS
        )
    )


# --------------------------------------------------
# 3. LOAD PHYSIOTHERAPY TOPICS
# --------------------------------------------------

def load_topics():
    """Read all conditions from the root topics.csv file."""

    if not TOPICS_FILE.exists():
        raise FileNotFoundError(
            f"Topics database not found: {TOPICS_FILE}"
        )

    with TOPICS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "topic_id",
            "condition",
            "body_region",
            "audience",
            "priority"
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "topics.csv is missing required columns: "
                + ", ".join(sorted(required_columns))
            )

        topics = list(reader)

    if not topics:
        raise ValueError(
            "topics.csv contains no conditions."
        )

    return topics


def get_topic(topic_name=None, topic_id=None):
    """Find a condition by its name or topic ID."""

    topics = load_topics()

    if topic_id is not None:
        for topic in topics:
            if topic["topic_id"].strip() == str(topic_id):
                return topic

    if topic_name:
        for topic in topics:
            if (
                topic["condition"].strip().lower()
                == topic_name.strip().lower()
            ):
                return topic

    available = ", ".join(
        topic["condition"] for topic in topics
    )

    raise ValueError(
        "Condition not found. Available topics: "
        + available
    )


# --------------------------------------------------
# 4. CLINICAL RESEARCH INSTRUCTIONS
# --------------------------------------------------

def build_research_prompt(topic):
    """Build a detailed clinical research prompt."""

    condition = topic["condition"]
    body_region = topic["body_region"]
    audience = topic["audience"]

    return f"""
You are the clinical research assistant for ODDLY INFINITE,
a professional physiotherapy education studio.

RESEARCH TOPIC:
{condition}

BODY REGION:
{body_region}

TARGET AUDIENCE:
{audience}

PURPOSE:
Create a detailed, medically accurate research dossier
that will later be used to produce a cinematic 3D
physiotherapy educational video.

IMPORTANT CLINICAL RULES:

1. Never invent scientific facts, statistics, references,
   study results, or clinical recommendations.

2. Distinguish established evidence from hypotheses,
   emerging research, and areas of uncertainty.

3. Prioritize reputable medical sources, clinical guidelines,
   systematic reviews, and peer-reviewed research.

4. Prefer sources such as:
   - PubMed
   - Cochrane Library
   - NICE
   - WHO
   - Government health agencies
   - Recognized professional clinical guidelines

5. Use Google Search to find relevant current sources.

6. Include publication years and direct source URLs
   whenever available.

7. Do not fabricate DOI numbers, authors, publication dates,
   journal names, or study citations.

8. Do not assume that an anatomical abnormality is
   necessarily the cause of a patient's symptoms.

9. Explain clinical concepts accurately but make the
   explanations understandable to patients.

10. Identify emergency red flags and situations requiring
    urgent medical assessment.

11. Physiotherapy recommendations must reflect current
    evidence and individual clinical assessment.

12. Distinguish between:
    - Established scientific knowledge
    - Evidence-supported clinical recommendations
    - Emerging or uncertain research
    - Information requiring further verification

13. Never present an AI-generated reference as verified
    merely because it appears in the response.

RESEARCH THE FOLLOWING SECTIONS:

SECTION 1 — CONDITION OVERVIEW

- Definition
- Classification and types
- Prevalence, where reliable data exists
- Common risk factors
- Natural history and prognosis

SECTION 2 — DETAILED ANATOMY

- Relevant bones
- Joints
- Muscles
- Ligaments
- Tendons
- Nerves
- Blood supply, where relevant
- Anatomical relationships
- Important anatomical landmarks

SECTION 3 — NORMAL PHYSIOLOGY AND BIOMECHANICS

- How the structures normally function
- Normal movement mechanics
- Forces and loading
- Relevant tissue physiology

SECTION 4 — PATHOPHYSIOLOGY

Explain step by step:

- What initially happens?
- Which tissue or structure is affected?
- What changes occur at cellular and tissue levels?
- What mechanical changes occur?
- Is inflammation involved?
- Are nerves affected?
- How does the condition progress?
- What causes symptoms?

SECTION 5 — PATIENT PRESENTATION

- Common symptoms
- Pain characteristics
- Functional limitations
- Typical clinical findings
- Relevant differential diagnoses

SECTION 6 — DIAGNOSTIC CONSIDERATIONS

- Relevant subjective assessment
- Physical examination
- Special tests and their limitations
- Imaging considerations
- Diagnostic accuracy where evidence exists

SECTION 7 — PHYSIOTHERAPY MANAGEMENT

- Patient education
- Exercise therapy
- Mobility and strengthening
- Neuromuscular rehabilitation
- Activity modification
- Other appropriate interventions
- Progression and return to activity
- Outcome measures

SECTION 8 — RED FLAGS AND SAFETY

- Emergency symptoms
- Urgent referral criteria
- Contraindications and precautions
- When physiotherapy alone is inappropriate

SECTION 9 — 3D ANIMATION BLUEPRINT

Provide detailed visual instructions for:

- Anatomical structures to model
- Anatomical structures to label
- Normal anatomy demonstration
- Pathological anatomy demonstration
- Tissue-level changes
- Nerve involvement, if relevant
- Movements and camera angles
- What the viewer should see at each stage

SECTION 10 — REFERENCES

Provide a list of actual sources used.

For each source include:

- Title
- Organization or authors, if available
- Publication year
- Source type
- Direct URL
- Which research claims it supports

SECTION 11 — EVIDENCE QUALITY

For important clinical claims, provide:

- Claim
- Supporting evidence
- Evidence type
- Limitations
- Confidence level: high, moderate, low, or uncertain

FINAL OUTPUT REQUIREMENTS:

Return ONLY one valid JSON object.

Use this exact top-level structure:

{{
    "condition": "{condition}",
    "body_region": "{body_region}",
    "research_date": "YYYY-MM-DD",
    "clinical_review_required": true,
    "sections": {{
        "overview": {{}},
        "anatomy": {{}},
        "normal_biomechanics": {{}},
        "pathophysiology": {{}},
        "symptoms": {{}},
        "diagnostic_considerations": {{}},
        "physiotherapy_management": {{}},
        "red_flags": {{}},
        "animation_blueprint": {{}},
        "evidence_quality": []
    }},
    "references": [],
    "uncertainties": [],
    "publication_warnings": []
}}

IMPORTANT:

- Every section must contain meaningful information.
- Do not leave required sections empty.
- Use arrays for lists of items.
- Use objects for structured explanations.
- Return valid JSON with double-quoted keys and strings.
- Do not include Markdown code fences.
- Do not add commentary outside the JSON object.
- Do not create fictional references.
- If information cannot be verified, explicitly state
  that it requires further verification.
"""


# --------------------------------------------------
# 5. CLEAN AND VALIDATE GEMINI RESPONSE
# --------------------------------------------------

def extract_json(response_text):
    """Extract a JSON object from Gemini's response."""

    if not response_text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    cleaned = response_text.strip()

    # Remove optional Markdown code fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned
    )

    try:
        report = json.loads(cleaned)

        if isinstance(report, dict):
            return report

    except json.JSONDecodeError:
        pass

    # Attempt to locate a JSON object in the response.
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError(
            "Gemini did not return a valid JSON object."
        )

    try:
        report = json.loads(cleaned[start:end + 1])

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Gemini returned malformed JSON: {error}"
        ) from error

    if not isinstance(report, dict):
        raise ValueError(
            "Research report must be a JSON object."
        )

    return report


def validate_report(report, topic):
    """Check that the research report has the expected structure."""

    if not isinstance(report, dict):
        raise ValueError(
            "Research report must be a JSON object."
        )

    if report.get("condition") != topic["condition"]:
        raise ValueError(
            "Report condition does not match the requested topic."
        )

    if not isinstance(report.get("sections"), dict):
        raise ValueError(
            "Research report is missing its sections object."
        )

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

    missing = [
        section
        for section in required_sections
        if section not in report["sections"]
    ]

    if missing:
        raise ValueError(
            "Missing research sections: "
            + ", ".join(missing)
        )

    if not isinstance(report.get("references"), list):
        raise ValueError(
            "References must be a list."
        )

    if not isinstance(
        report.get("uncertainties", []), list
    ):
        raise ValueError(
            "Uncertainties must be a list."
        )

    if not isinstance(
        report.get("publication_warnings", []), list
    ):
        raise ValueError(
            "Publication warnings must be a list."
        )

    report["clinical_review_required"] = True

    return report


# --------------------------------------------------
# 6. EXTRACT GOOGLE SEARCH GROUNDING SOURCES
# --------------------------------------------------

def extract_grounding_sources(response):
    """
    Extract source information actually returned through
    Google's Search grounding metadata.

    These sources are separate from references generated
    by the model and still require clinical verification.
    """

    sources = []
    search_queries = []

    candidates = getattr(
        response,
        "candidates",
        None
    ) or []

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

            web_source = getattr(
                chunk,
                "web",
                None
            )

            if web_source is None:
                continue

            title = getattr(
                web_source,
                "title",
                None
            )

            url = getattr(
                web_source,
                "uri",
                None
            )

            if not url:
                continue

            source = {
                "title": title or "Untitled source",
                "url": url
            }

            if source not in sources:
                sources.append(source)

    return sources, search_queries


# --------------------------------------------------
# 7. RUN CLINICAL RESEARCH
# --------------------------------------------------

def research_condition(topic):
    """Generate a clinical research report using Gemini."""

    print("\n" + "=" * 60)
    print("ODDLY INFINITE — CLINICAL RESEARCH")
    print("=" * 60)

    print(f"Condition: {topic['condition']}")
    print(f"Body region: {topic['body_region']}")
    print(f"Model: {MODEL_NAME}")

    client = create_gemini_client()

    prompt = build_research_prompt(topic)

    print("\nSending clinical research request to Gemini...")
    print("Google Search grounding is enabled.")
    print("This may take a few minutes.")

    # Use the standard generate_content API.
    # This is the endpoint verified by the local connection test.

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

    report = validate_report(
        report,
        topic
    )

    # Add the actual research date.
    report["research_date"] = datetime.now(
        timezone.utc
    ).date().isoformat()

    report["model_used"] = MODEL_NAME

    # Keep model-generated references separate from
    # the sources returned in Google's grounding metadata.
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
# 8. SAVE RESEARCH REPORT
# --------------------------------------------------

def save_report(report, topic):
    """Save the completed research report as a JSON file."""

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
# 9. COMMAND LINE INTERFACE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="ODDLY INFINITE Clinical Research Engine"
    )

    parser.add_argument(
        "--topic",
        type=str,
        help=(
            "Condition name, for example "
            "Lumbar Disc Herniation"
        )
    )

    parser.add_argument(
        "--topic-id",
        type=str,
        help="Condition ID from topics.csv"
    )

    args = parser.parse_args()

    if not args.topic and not args.topic_id:
        parser.error(
            "Provide either --topic or --topic-id."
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
