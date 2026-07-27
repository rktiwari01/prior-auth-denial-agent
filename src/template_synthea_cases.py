"""
Templates real Synthea-generated structured patient data (conditions,
procedures, devices — all fully synthetic, MIT-licensed, zero copyright/
privacy risk) into note-style prose matching the format extraction_agent.py
already expects.

This is a SECOND, independent data source alongside the hand-authored
cases in data/synthetic_cases/cases.json. Cases produced here are tagged
source="synthea_templated" so provenance is always traceable — see
data/synthetic_cases/cases_synthea.json.

Why this exists / what changed from the original plan:
    MTSamples (real de-identified transcribed clinical notes) was the
    other option considered. It was NOT used here because MTSamples
    content is copyrighted and not licensed for bulk redistribution —
    bundling scraped MTSamples text into this repo would mean
    redistributing copyrighted material, which this project avoids on
    principle. If you want MTSamples-style note *prose style* for
    variety, the right way is to run your own scrape against
    mtsamples.com locally (not via this repo) and keep that data
    out of version control / out of anything you redistribute publicly.

    Synthea was used instead because: (1) it's MIT-licensed and fully
    synthetic, so redistribution is unambiguously fine, (2) it runs
    entirely offline once the jar is downloaded, so it isn't blocked by
    network restrictions the way live scraping or embedding-model
    downloads were, and (3) at a big enough population size it produces
    genuine instances of the exact conditions/procedures/devices this
    project's 3 categories need (confirmed: chronic low back pain +
    dated PT procedure sequences, and spinal cord paralysis + wheelchair
    device records, both showed up in a 300-patient run).

No changes were needed in schemas.py, retrieval.py, or extraction_agent.py
to support this — they all take plain "clinical_note" text as input
regardless of where it came from. That's the payoff of having built those
as data-source-agnostic in the first place.

Usage (regenerating from a fresh Synthea run):
    java -jar synthea-with-dependencies.jar -p 300 \
        --exporter.csv.export true --exporter.baseDirectory ./synthea_output/ \
        Massachusetts
    python3 src/template_synthea_cases.py ./synthea_output/csv/
"""
import csv
import json
import sys
from pathlib import Path
from datetime import datetime


def load_csv(csv_dir: Path, name: str) -> list[dict]:
    with open(csv_dir / name) as f:
        return list(csv.DictReader(f))


def age_at(birthdate: str, ref_date: str) -> int:
    b = datetime.strptime(birthdate, "%Y-%m-%d")
    r = datetime.strptime(ref_date[:10], "%Y-%m-%d")
    return r.year - b.year - ((r.month, r.day) < (b.month, b.day))


def template_lumbar_mri_case(patient, conditions, pt_procedures, case_id) -> dict:
    """Patient with chronic low back pain + a documented PT procedure course."""
    onset = next(c["START"] for c in conditions if "Chronic low back pain" in c["DESCRIPTION"])
    pt_dates = sorted(p["START"][:10] for p in pt_procedures)
    n_sessions = len(pt_dates)
    weeks_span = max(1, (datetime.strptime(pt_dates[-1], "%Y-%m-%d") - datetime.strptime(pt_dates[0], "%Y-%m-%d")).days // 7)
    age = age_at(patient["BIRTHDATE"], pt_dates[-1])
    gender = "M" if patient["GENDER"] == "M" else "F"

    note = (
        f"Patient: {patient['FIRST']} {patient['LAST']} (SYNTHEA-{case_id}), {age}{gender}. "
        f"Chronic low back pain, onset {onset}. Completed a documented course of physical therapy "
        f"({n_sessions} sessions over approximately {weeks_span} weeks, {pt_dates[0]} to {pt_dates[-1]}). "
        f"No red-flag findings on record (no documented neurological deficit, no bowel/bladder "
        f"dysfunction, no suspected fracture or malignancy). Patient continues to report pain "
        f"despite completed conservative treatment course; referring provider is evaluating "
        f"next steps including possible interventional or surgical consultation."
    )
    should_win = n_sessions >= 4 and weeks_span >= 6  # matches the policy's 6-week conservative-treatment criterion
    return {
        "case_id": f"SYN-MRI-{case_id}",
        "category": "lumbar_mri",
        "should_win_appeal": should_win,
        "rationale": (
            f"Templated from real Synthea patient data: {n_sessions} PT sessions over "
            f"{weeks_span} weeks. {'Meets' if should_win else 'Does not clearly meet'} the "
            f"6-week/no-improvement conservative treatment criterion."
        ),
        "data_source": "synthea_templated",
        "clinical_note": note,
        "denial_letter": (
            f"RE: Claim #SYNTHEA-{case_id}-MRI. Your request for Lumbar Spine MRI (CPT 72148) "
            f"has been denied. Reason: Insufficient documentation of conservative treatment "
            f"prior to advanced imaging. Please submit additional documentation or appeal within 30 days."
        ),
    }


def template_wheelchair_case(patient, conditions, devices, case_id) -> dict:
    """Patient with a paralysis/neurological diagnosis and an existing manual wheelchair,
    templated as a request to upgrade to power mobility."""
    dx = next(c for c in conditions if any(
        k in c["DESCRIPTION"].lower() for k in ["paraly", "cerebral palsy", "sclerosis", "myopath"]
    ))
    wc_device = next(d for d in devices if "wheelchair" in d["DESCRIPTION"].lower())
    age = age_at(patient["BIRTHDATE"], wc_device["START"])
    gender = "M" if patient["GENDER"] == "M" else "F"
    years_since_dx = int(wc_device["START"][:4]) - int(dx["START"][:4]) if dx["START"][:4].isdigit() else 0

    note = (
        f"Patient: {patient['FIRST']} {patient['LAST']} (SYNTHEA-{case_id}), {age}{gender}. "
        f"Diagnosis: {dx['DESCRIPTION'].replace(' (disorder)', '').replace(' (finding)', '')}, "
        f"documented since {dx['START']}. Currently uses a manual wheelchair (in use since "
        f"{wc_device['START'][:10]}). Chart does not yet document a specialty PT/OT seating "
        f"evaluation or upper-extremity strength testing to support a request for power "
        f"mobility; family reports increasing fatigue with self-propulsion over activities of "
        f"daily living at home but this is not yet captured in a formal in-home MRADL assessment."
    )
    # Deliberately a "should not win yet" case — documentation gap present, a realistic
    # scenario for a first-pass template rather than only generating clean wins.
    return {
        "case_id": f"SYN-PWC-{case_id}",
        "category": "power_wheelchair",
        "should_win_appeal": False,
        "rationale": (
            "Templated from real Synthea patient data: underlying diagnosis and existing "
            "manual wheelchair are real and documented, but the note as templated lacks the "
            "required independent specialty evaluation and formal in-home MRADL assessment — "
            "a realistic 'needs more documentation before appeal' case rather than a clean win."
        ),
        "data_source": "synthea_templated",
        "clinical_note": note,
        "denial_letter": (
            f"RE: Claim #SYNTHEA-{case_id}-PWC. Your request for Power Wheelchair (K0823) has "
            f"been denied. Reason: Medical necessity not established; specialty evaluation "
            f"documentation insufficient. Please submit additional documentation or appeal within 30 days."
        ),
    }


def main(csv_dir: str):
    csv_dir = Path(csv_dir)
    patients = {p["Id"]: p for p in load_csv(csv_dir, "patients.csv")}
    conditions = load_csv(csv_dir, "conditions.csv")
    procedures = load_csv(csv_dir, "procedures.csv")
    devices = load_csv(csv_dir, "devices.csv")

    # --- lumbar MRI candidates: back pain + PT procedure count ---
    from collections import Counter, defaultdict
    back_pain_patients = set(c["PATIENT"] for c in conditions if "Chronic low back pain" in c["DESCRIPTION"])
    pt_by_patient = defaultdict(list)
    for p in procedures:
        if "Physical therapy procedure" in p["DESCRIPTION"] and p["PATIENT"] in back_pain_patients:
            pt_by_patient[p["PATIENT"]].append(p)
    top_back_pain = sorted(pt_by_patient.items(), key=lambda x: -len(x[1]))[:3]

    # --- wheelchair candidates: neuro/myopathy diagnosis + wheelchair device ---
    wc_patients = set(d["PATIENT"] for d in devices if "wheelchair" in d["DESCRIPTION"].lower())
    wc_candidates = [
        pid for pid in wc_patients
        if any(any(k in c["DESCRIPTION"].lower() for k in ["paraly", "cerebral palsy", "sclerosis", "myopath"])
               for c in conditions if c["PATIENT"] == pid)
    ]

    cases = []
    for i, (pid, pts) in enumerate(top_back_pain, start=1):
        patient_conditions = [c for c in conditions if c["PATIENT"] == pid]
        cases.append(template_lumbar_mri_case(patients[pid], patient_conditions, pts, f"{i:03d}"))

    for i, pid in enumerate(wc_candidates, start=1):
        patient_conditions = [c for c in conditions if c["PATIENT"] == pid]
        patient_devices = [d for d in devices if d["PATIENT"] == pid]
        cases.append(template_wheelchair_case(patients[pid], patient_conditions, patient_devices, f"{i:03d}"))

    out_path = Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases_synthea.json"
    with open(out_path, "w") as f:
        json.dump(cases, f, indent=2)
    print(f"Templated {len(cases)} cases from real Synthea patient data -> {out_path}")
    for c in cases:
        print(f"  {c['case_id']} ({c['category']}) should_win={c['should_win_appeal']}")


if __name__ == "__main__":
    csv_dir = sys.argv[1] if len(sys.argv) > 1 else "../synthea_run/output/csv"
    main(csv_dir)
