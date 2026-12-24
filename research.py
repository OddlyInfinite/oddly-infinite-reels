
"""
ODDLY INFINITE — Clinical Research Engine

Reads conditions from topics.csv, researches them with Gemini
and Google Search grounding, validates the report structure,
and saves a JSON research draft.

All generated clinical content and references require review
by a qualified clinician before publication.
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

ROOT_DIR = Path(__file__).resolve().parent

TOPICS_FILE = ROOT_DIR / "topics.csv"
OUTPUT_DIR = ROOT_DIR / "output" / "research"

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

REQUEST_TIMEOUT_MS = 180000

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. REQUIRED RESEARCH SECTIONS
# --------------------------------------------------

REQUIRED_SECTIONS = [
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


# --------------------------------------------------
# 3. GEMINI CONNECTION
# --------------------------------------------------

def create_gemini_client():
    """Create an authenticated Gemini client."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Set it in your environment before running research."
        )

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS
        )
    )


# --------------------------------------------------
# 4. LOAD TOPICS FROM CSV
# --------------------------------------------------

def load_topics():
    """
    Read topics.csv.

    Supports the current format:
        topic,body_region,series,priority,status

    Also supports the older format:
        topic_id,condition,body_region,audience,priority
    """

    if not TOPICS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find topics.csv at: {TOPICS_FILE}"
        )

    topics = []

    with TOPICS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        current_format = {
            "topic",
            "body_region",
            "series",
            "priority",
            "status"
        }

        legacy_format = {
            "topic_id",
            "condition",
            "body_region",
            "audience",
            "priority"
        }

        if current_format.issubset(columns):

            for row in reader:

                condition = (row.get("topic") or "").strip()

                if not condition:
                    continue

                priority = (row.get("priority") or "").strip()

                if not priority:
                    raise ValueError(
                        f"Topic '{condition}' has no priority value."
                    )

                topics.append({
                    "topic_id": priority,
                    "condition": condition,
                    "body_region": (
                        row.get("body_region") or "Not specified"
                    ).strip(),
                    "audience": "Patients",
                    "priority": priority,
                    "series": (
                        row.get("series") or "Unassigned"
                    ).strip(),
                    "status": (
                        row.get("status") or "READY"
                    ).strip()
                })

        elif legacy_format.issubset(columns):

            for row in reader:

                condition = (row.get("condition") or "").strip()

                if not condition:
                    continue

                topics.append({
                    "topic_id": (
                        row.get("topic_id") or ""
                    ).strip(),
                    "condition": condition,
                    "body_region": (
                        row.get("body_region") or "Not specified"
                    ).strip(),
                    "audience": (
                        row.get("audience") or "Patients"
                    ).strip(),
                    "priority": (
                        row.get("priority") or ""
                    ).strip(),
                    "series": "Unassigned",
                    "status": "READY"
                })

        else:
            raise ValueError(
                "topics.csv does not match a supported format.\n"
                "Expected either:\n"
                "topic,body_region,series,priority,status\n"
                "or:\n"
                "topic_id,condition,body_region,audience,priority"
            )

    if not topics:
        raise ValueError(
            "No valid topics were found in topics.csv."
        )

    return topics


# --------------------------------------------------
# 5. SELECT A TOPIC
# --------------------------------------------------

def get_topic(topic_name=None, topic_id=None):
    """Find a topic by its priority ID or condition name."""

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
            f"No topic found with ID {topic_id}.\n"
            f"Available topics: {available}"
        )

    if topic_name is not None:

        requested_name = topic_name.strip().casefold()

        for topic in topics:

            if topic["condition"].casefold() == requested_name:
                return topic

        raise ValueError(
            f"Topic '{topic_name}' was not found in topics.csv."
        )

    raise ValueError(
        "Provide either a topic name or topic ID."
    )


# --------------------------------------------------
# 6. BUILD CLINICAL RESEARCH PROMPT
# --------------------------------------------------

def build_research_prompt(topic):
    """Build a detailed patient-education research prompt."""

    condition = topic["condition"]
    body_region = topic["body_region"]
    audience = topic["audience"]

    series = topic.get("series", "Unassigned")
    status = topic.get("status", "READY")

    prompt = f"""
You are the clinical research assistant for ODDLY INFINITE,
a high-quality physiotherapy and anatomy education channel.

Your task is to produce a detailed, evidence-informed research
document for the following condition.

CONDITION: {condition}
BODY REGION: {body_region}
CONTENT SERIES: {series}
WORKFLOW STATUS: {status}
TARGET AUDIENCE: {audience}

IMPORTANT CLINICAL REQUIREMENTS

1. Accuracy is more important than entertainment.
2. Use current, credible medical and physiotherapy evidence.
3. Prefer clinical practice guidelines, systematic reviews,
   meta-analyses, consensus statements and high-quality studies.
4. Use Google Search to investigate the condition and evidence.
5. Never invent journal articles, authors, publication dates,
   DOIs, statistics or URLs.
6. Clearly distinguish established evidence from uncertainty.
7. Do not present every patient as having the same symptoms.
8. Explain complex medical concepts in language patients can
   understand without sacrificing scientific accuracy.
9. Do not imply that imaging findings always explain pain.
10. Do not make a diagnosis of an individual patient.
11. Include appropriate safety information and red flags.
12. Explain where evidence is limited or controversial.

RESEARCH REQUIREMENTS

A. OVERVIEW

Explain:
- What the condition is.
- Which structures are involved.
- How common it is, if reliable prevalence evidence exists.
- Typical patient presentation.
- Common misconceptions.
- Natural history and prognosis.

B. ANATOMY

Explain the relevant anatomy in detail:
- Bones.
- Joints.
- Muscles.
- Tendons.
- Ligaments.
- Nerves.
- Blood supply, where relevant.
- Important anatomical relationships.
- Relevant tissue layers.

For each important structure, explain its function and
relationship to the condition.

C. NORMAL BIOMECHANICS

Explain:
- Normal joint movement.
- Muscle function.
- Tendon and ligament function.
- Load distribution.
- Relevant forces and mechanical principles.
- Normal movement during everyday activities.
- Relevant movement during sport, if applicable.

D. PATHOPHYSIOLOGY

Explain the biological and mechanical processes involved.

Where relevant, discuss:
- Tissue injury or degeneration.
- Inflammation and immune response.
- Cellular changes.
- Collagen and extracellular matrix changes.
- Neural mechanisms.
- Pain mechanisms.
- Mechanical loading.
- Tissue healing and adaptation.
- Acute versus chronic changes.

Explain the sequence of events clearly.

Do not describe all pain as inflammation. Distinguish
nociception, peripheral sensitisation and central sensitisation
where clinically relevant.

E. SYMPTOMS

Explain:
- Common symptoms.
- Pain location and possible referral patterns.
- Aggravating activities.
- Relieving factors.
- Functional limitations.
- Symptom variation.
- Differences between typical and atypical presentations.

F. DIAGNOSTIC CONSIDERATIONS

Explain:
- Relevant subjective assessment questions.
- Relevant physical examination findings.
- Useful clinical tests and their limitations.
- Differential diagnoses.
- When imaging may be considered.
- Limitations of imaging.
- When medical assessment or referral is appropriate.

Do not claim a clinical test is definitive unless evidence
supports that conclusion.

G. PHYSIOTHERAPY MANAGEMENT

Explain evidence-informed management, including:
- Patient education.
- Activity modification.
- Exercise therapy.
- Strengthening and mobility.
- Progressive loading.
- Functional rehabilitation.
- Manual therapy, where appropriate.
- Return-to-work or return-to-sport considerations.
- Monitoring progress.
- Factors affecting prognosis.

For exercises, explain the intended rehabilitation goal.
Do not invent a universal dosage or guarantee outcomes.
Where dosage is discussed, explain that it depends on the
patient's presentation and clinical assessment.

H. RED FLAGS

Identify warning signs requiring urgent medical assessment
or emergency care.

Distinguish:
- Emergency warning signs.
- Prompt medical referral indicators.
- Symptoms that may require further investigation.

Avoid unnecessary alarm. Explain why each warning sign matters.

I. ANIMATION BLUEPRINT

This section is especially important for ODDLY INFINITE.

Design a cinematic 3D educational animation that can be used
to explain the condition to patients.

Include:

1. Opening scene:
   A clear visual introduction to the affected body region.

2. Anatomical scene:
   Show relevant anatomy in 3D with clear labels.

3. Healthy function:
   Demonstrate normal movement and tissue behaviour.

4. Condition development:
   Show what changes in the affected structures.

5. Microscopic exploration:
   Where appropriate, travel inside the tissue using a small
   cartoon guide as a visual narrator.

6. Pathophysiology:
   Show the biological processes in a scientifically accurate
   way. Do not invent microscopic events.

7. Symptoms:
   Explain how the changes may contribute to symptoms.
   Do not depict pain as a directly visible substance.

8. Physiotherapy:
   Show how appropriate rehabilitation can influence function,
   strength, loading tolerance or movement.

9. Closing scene:
   Finish with a clear patient-friendly takeaway.

For every scene provide:
- Scene number.
- Visual description.
- Anatomical structures.
- Camera movement.
- Animation movement.
- On-screen labels.
- Narration idea.
- Clinical accuracy notes.

J. EVIDENCE QUALITY

Assess the strength and limitations of the evidence used.
Distinguish high-quality evidence from preliminary findings.
Identify areas where further research is needed.

OUTPUT FORMAT

Return ONLY valid JSON.

Do not use Markdown code fences.
Do not add explanatory text before or after the JSON.

Use exactly this top-level structure:

{{
  "condition": "{condition}",
  "body_region": "{body_region}",
  "research_date": "",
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

CONTENT EXPECTATIONS

- Make every section detailed and useful.
- Use structured objects, arrays and descriptive fields.
- Include references with title, authors where available,
  year, journal or organisation, DOI where verified,
  and URL where available.
- Never fabricate missing reference information.
- Include a clear explanation of evidence limitations.
- Keep patient-facing explanations understandable.
- Keep technical detail sufficient for clinical review.
- The animation blueprint must be practical for a 3D artist.
"""

    return prompt


# --------------------------------------------------
# 7. EXTRACT JSON FROM GEMINI RESPONSE
# --------------------------------------------------

def extract_json(response_text):
    """Extract and parse the JSON object returned by Gemini."""

    if not response_text:
        raise ValueError("Gemini returned an empty response.")

    cleaned = response_text.strip()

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
        return json.loads(cleaned)

    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError(
            "Gemini's response did not contain a valid JSON object."
        )

    try:
        return json.loads(cleaned[start:end + 1])

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Could not parse Gemini JSON response: {error}"
        ) from error


# --------------------------------------------------
# 8. VALIDATE RESEARCH REPORT
# --------------------------------------------------

def validate_report(report, topic):
    """Check that the report contains all required sections."""

    if not isinstance(report, dict):
        raise ValueError("Research report must be a JSON object.")

    returned_condition = str(
        report.get("condition", "")
    ).strip()

    if returned_condition.casefold() != topic["condition"].casefold():
        raise ValueError(
            "The condition name in the report does not match "
            "the selected topic."
        )

    sections = report.get("sections")

    if not isinstance(sections, dict):
        raise ValueError(
            "Research report is missing its sections object."
        )

    missing = [
        section
        for section in REQUIRED_SECTIONS
        if section not in sections
    ]

    if missing:
        raise ValueError(
            "Missing research sections: "
            + ", ".join(missing)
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
# 9. EXTRACT GOOGLE SEARCH GROUNDING SOURCES
# --------------------------------------------------

def extract_grounding_sources(response):
    """Extract sources returned through Google Search grounding."""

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

            title = getattr(web_source, "title", None)
            url = getattr(web_source, "uri", None)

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
# 10. RUN CLINICAL RESEARCH
# --------------------------------------------------

def research_condition(topic):
    """Generate a clinical research report using Gemini."""

    print("\n" + "=" * 60)
    print("ODDLY INFINITE - CLINICAL RESEARCH")
    print("=" * 60)

    print(f"Condition: {topic['condition']}")
    print(f"Body region: {topic['body_region']}")
    print(f"Series: {topic.get('series', 'Unassigned')}")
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

    report = validate_report(
        report,
        topic
    )

    report["research_date"] = datetime.now(
        timezone.utc
    ).date().isoformat()

    report["model_used"] = MODEL_NAME

    # Preserve the CSV metadata in the research output.
    report["topic_id"] = topic["topic_id"]
    report["series"] = topic.get("series", "Unassigned")
    report["status"] = topic.get("status", "READY")
    report["priority"] = topic.get("priority", "")
    report["audience"] = topic["audience"]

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
# 11. SAVE RESEARCH REPORT
# --------------------------------------------------

def save_report(report, topic):
    """Save the research report as a JSON file."""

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
# 12. COMMAND LINE INTERFACE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="ODDLY INFINITE Clinical Research Engine"
    )

    selection = parser.add_mutually_exclusive_group(
        required=True
    )

    selection.add_argument(
        "--topic",
        type=str,
        help="Condition name from topics.csv"
    )

    selection.add_argument(
        "--topic-id",
        type=str,
        help="Priority ID from topics.csv"
    )

    args = parser.parse_args()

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
        print(f"Series: {topic.get('series', 'Unassigned')}")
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
            "Verify all references, clinical claims and "
            "recommendations before using it for patient education."
        )

    except Exception as error:

        print("\nRESEARCH FAILED")
        print(f"Reason: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
