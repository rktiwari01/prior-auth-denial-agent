# Policy Criteria: Outpatient Physical Therapy Beyond the KX Modifier Threshold

**Source basis:** CMS KX modifier policy under the Bipartisan Budget Act
of 2018 (42 CFR §410.60, §410.61), current 2026 threshold guidance.
Criteria below are extracted and lightly paraphrased from real, current
CMS coverage language for use as this project's policy-matching ground
truth. Project artifact only — not for actual claims submission.

## Coverage Criteria

- For CY2026, the KX modifier threshold is **$2,480 for combined PT and
  SLP services**, and a separate **$2,480 for OT services**, per
  beneficiary, per year (incurred expense basis).
- Services **below** the threshold do not require special medical
  necessity justification beyond standard documentation.
- Services **above** the threshold require the **KX modifier**, which
  attests that:
  1. The service is a covered Medicare benefit.
  2. It is **medically necessary and reasonable** — specifically, that
     the patient, based on their documented condition, **requires
     continued skilled therapy** to reach their prior functional status
     or maximum expected functional status within a reasonable time.
  3. Supporting documentation exists in the medical record (not
     submitted with the claim, but must exist and be available on
     request).
- Above **$3,000** (the Medical Record threshold), claims are subject to
  **targeted medical review** — documentation should be especially
  robust for cases in this range.

## What "requires continued skilled therapy" means in practice

- The service requires the skill, knowledge, and judgment of a qualified
  therapist (not a maintenance-level activity a patient/caregiver could
  perform independently after instruction).
- There is a documented, plausible expectation of continued functional
  improvement, OR (for maintenance programs) a documented need for
  skilled therapist involvement to prevent or slow functional decline.
- Objective, measurable functional progress (or a documented plateau
  with clinical rationale for continued skilled care) should be
  reflected in progress notes at the required reassessment intervals.

## Explicitly NOT Sufficient

- A KX modifier applied without any corresponding documentation of
  continued medical necessity in the chart (attestation without
  supporting evidence).
- Therapy continued past the threshold with progress notes showing the
  patient has plateaued **and** no clinical rationale is given for why
  skilled (rather than patient-directed/maintenance) care remains
  necessary.
- Generic goal language ("continue POC") without objective functional
  measures or updated, specific goals.

## Fields an extraction agent should pull from a clinical note for this category

- Cumulative incurred therapy expense to date, if documented (or visit
  count / units as a proxy)
- Whether functional progress is objectively documented at the most
  recent reassessment (measurable, specific)
- Whether the note documents why skilled therapist involvement remains
  necessary, vs. patient-directed home program
- Whether the request is for continued improvement or maintenance care,
  and if maintenance, whether decline-prevention rationale is documented
