# Policy Criteria: Lumbar Spine MRI Medical Necessity

**Source basis:** CMS Local Coverage Determination (LCD) L34220 / L37281 —
Lumbar MRI, and associated Billing and Coding Articles (A57206/A57207).
Criteria below are extracted and lightly paraphrased from real, current
CMS coverage language for use as this project's policy-matching ground
truth. This is a project artifact, not a legal or billing document — do
not use it for actual claims submission.

## Coverage Criteria

A lumbar spine MRI is considered medically necessary if **any one** of
the following is documented:

1. **Red-flag condition present**, identified through history and physical
   exam, including (but not limited to): suspected tumor, suspected
   infection, herniated disc with nerve compression/neurological deficit,
   cauda equina syndrome, suspected fracture, or major progressive
   neurological deficit. Physical exam findings supporting red-flag
   status should be documented (e.g., muscle strength, reflexes,
   sensation, straight leg raise, saddle anesthesia, bowel/bladder
   dysfunction).
2. **Non-red-flag low back pain, chronic (>6 weeks duration)**, AND the
   patient has completed **at least 6 weeks of conservative/medical
   treatment** (e.g., home exercise program, physical therapy, oral
   anti-inflammatory or analgesic medication) **without adequate
   improvement**, AND surgical intervention or another aggressive
   treatment (e.g., epidural injection) is genuinely under consideration.
3. **Repeat MRI** is only covered if the documentation indicates
   comparative results are needed for a more definitive treatment
   decision (e.g., pre-operative planning, interval change assessment).

## Explicitly NOT Indicated (per policy)

- Uncomplicated acute low back pain (<6 weeks duration) with no red
  flags — 80–90% of these patients improve within a month regardless of
  imaging.
- Imaging ordered without a plan for how the result will change
  management (per policy: "Medicare expects that the information gained
  from the test will be used for medical decision-making").
- A second/repeat MRI performed without documented rationale for why
  comparative imaging is needed.

## Documentation Requirements

- A signed and dated order from the treating/attending physician.
- Clinical findings and relevant prior treatment history documented in
  the note or referral, sufficient to justify necessity on their own —
  imaging findings alone (e.g., "disc abnormality on prior imaging") do
  not independently justify a new MRI without supporting clinical
  rationale.
- ICD-10-CM diagnosis code(s) on the claim must be clearly supported by
  the documented clinical findings.

## Fields an extraction agent should pull from a clinical note for this category

- Duration of symptoms (weeks/months)
- Presence/absence of documented red flags, and which specific ones
- Conservative treatment history: what was tried, for how long, outcome
- Whether surgery/aggressive treatment is documented as under
  consideration
- Whether this is a first or repeat MRI, and if repeat, the stated reason
