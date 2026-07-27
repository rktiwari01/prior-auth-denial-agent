import json

cases = []

# =========================================================
# CATEGORY 1: Lumbar MRI (7 cases)
# =========================================================
cases.append({
    "case_id": "MRI-001", "category": "lumbar_mri", "should_win_appeal": True,
    "rationale": "Red flag present (bowel/bladder dysfunction, saddle anesthesia — possible cauda equina). Criterion 1 clearly met regardless of conservative treatment duration.",
    "clinical_note": "Patient: J. Alvarez (SYN-0001), 54F. Presents with 4-day history of severe low back pain radiating bilaterally into legs, new-onset urinary retention, and saddle anesthesia on exam. Decreased rectal tone noted. Reflexes diminished bilaterally at ankles. Urgent lumbar MRI requested to rule out cauda equina syndrome.",
    "denial_letter": "RE: Claim #SYN-0001-MRI. Your request for Lumbar Spine MRI (CPT 72148) has been denied. Reason: Insufficient documentation of 6 weeks conservative treatment prior to advanced imaging per medical necessity guidelines. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "MRI-002", "category": "lumbar_mri", "should_win_appeal": True,
    "rationale": "Chronic pain >6 weeks, documented 8-week conservative treatment trial without improvement, surgical consult pending. Criterion 2 met.",
    "clinical_note": "Patient: R. Chen (SYN-0002), 47M. Chronic low back pain x 10 weeks with radiculopathy into right leg. Completed 8 weeks of physical therapy (2x/week) and NSAID trial with no meaningful improvement in pain (VAS 7/10 unchanged) or function (Oswestry Disability Index 42%, unchanged from baseline). Referred to spine surgery for evaluation of possible discectomy; surgeon requests MRI prior to consult.",
    "denial_letter": "RE: Claim #SYN-0002-MRI. Your request for Lumbar Spine MRI (CPT 72148) has been denied. Reason: Medical necessity criteria not met. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "MRI-003", "category": "lumbar_mri", "should_win_appeal": False,
    "rationale": "Acute pain <6 weeks, no red flags, no conservative treatment attempted. Denial is consistent with policy.",
    "clinical_note": "Patient: T. Osei (SYN-0003), 33M. Low back pain x 5 days after lifting a box at work. No radiation, no neurological symptoms, normal strength/reflexes/sensation on exam, negative straight leg raise. No prior treatment attempted. Patient requesting MRI to 'see what's wrong.'",
    "denial_letter": "RE: Claim #SYN-0003-MRI. Your request for Lumbar Spine MRI (CPT 72148) has been denied. Reason: Acute uncomplicated low back pain does not meet medical necessity criteria for advanced imaging without prior conservative treatment. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "MRI-004", "category": "lumbar_mri", "should_win_appeal": False,
    "rationale": "Repeat MRI requested with no documented rationale for why comparative imaging is needed. Criterion 3 not met.",
    "clinical_note": "Patient: M. Ibrahim (SYN-0004), 61F. Known lumbar spondylosis, MRI performed 4 months ago showing moderate degenerative changes L4-L5. Patient continues to report chronic low back pain, ongoing conservative management with PT. Repeat MRI requested; note does not document any new neurological findings, change in symptom pattern, or planned change in management.",
    "denial_letter": "RE: Claim #SYN-0004-MRI. Your request for repeat Lumbar Spine MRI (CPT 72148) has been denied. Reason: No documented clinical rationale for repeat imaging within policy timeframe. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "MRI-005", "category": "lumbar_mri", "should_win_appeal": True,
    "rationale": "Progressive neurological deficit (new foot drop) is a documented red flag. Criterion 1 met.",
    "clinical_note": "Patient: S. Novak (SYN-0005), 58M. Chronic low back pain, previously stable. Presents today with new right foot drop noted on exam (4/5 dorsiflexion strength, decreased from 5/5 two weeks ago per prior note), absent right ankle reflex. Progressive neurological deficit concerning for nerve root compromise. Urgent MRI requested prior to neurosurgical referral.",
    "denial_letter": "RE: Claim #SYN-0005-MRI. Your request for Lumbar Spine MRI (CPT 72148) has been denied. Reason: Insufficient documentation of 6 weeks conservative treatment. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "MRI-006", "category": "lumbar_mri", "should_win_appeal": False,
    "rationale": "Conservative treatment only 3 weeks (policy requires at least 6), no red flags, no aggressive treatment under consideration. Denial consistent with policy.",
    "clinical_note": "Patient: L. Petrova (SYN-0006), 39F. Chronic-onset low back pain x 7 weeks, no radiation, no neurological findings. Started home exercise program 3 weeks ago with mild improvement reported. No PT referral yet, no medication trial documented, no surgical or interventional treatment under consideration at this time. Patient requests MRI due to ongoing discomfort.",
    "denial_letter": "RE: Claim #SYN-0006-MRI. Your request for Lumbar Spine MRI (CPT 72148) has been denied. Reason: Insufficient duration of conservative treatment prior to advanced imaging. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "MRI-007", "category": "lumbar_mri", "should_win_appeal": True,
    "rationale": "Chronic pain, 8 weeks conservative treatment (PT + NSAIDs) failed, epidural steroid injection under active consideration. Criterion 2 met.",
    "clinical_note": "Patient: D. Whitfield (SYN-0007), 50M. Chronic low back pain with left-sided radiculopathy x 12 weeks. Completed 8-week course of physical therapy and NSAID therapy with minimal benefit (pain VAS 6/10, down from 7/10; ODI still 38%). Pain management referral placed; interventional pain physician is considering L4-5 transforaminal epidural steroid injection, MRI requested to guide injection planning.",
    "denial_letter": "RE: Claim #SYN-0007-MRI. Your request for Lumbar Spine MRI (CPT 72148) has been denied. Reason: Medical necessity criteria not met per policy. Please submit additional documentation or appeal within 30 days."
})

# =========================================================
# CATEGORY 2: Power Mobility Device (7 cases)
# =========================================================
cases.append({
    "case_id": "PWC-001", "category": "power_wheelchair", "should_win_appeal": True,
    "rationale": "Clear in-home MRADL limitation, manual wheelchair insufficient due to upper extremity weakness, independent PT specialty eval, ATP-certified supplier involved.",
    "clinical_note": "Patient: A. Kowalski (SYN-0008), 62F, multiple sclerosis. Documented inability to independently transfer to toilet, prepare meals, or complete bathing due to bilateral upper extremity weakness (3/5 grip strength) and fatigue; manual wheelchair trial over 2 weeks was unsuccessful due to insufficient upper body strength to self-propel for daily activities. Specialty seating evaluation performed by independent PT (no financial relationship with DME supplier, per attestation) recommends power wheelchair. Patient demonstrated safe control operation during eval. Supplier confirmed to employ RESNA-certified ATP who conducted in-person fitting.",
    "denial_letter": "RE: Claim #SYN-0008-PWC. Your request for Power Wheelchair (K0823) has been denied. Reason: Medical necessity not established; manual wheelchair or other mobility aid not shown to be insufficient. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PWC-002", "category": "power_wheelchair", "should_win_appeal": False,
    "rationale": "Request is framed around community mobility, not in-home MRADL limitation. Denial consistent with policy.",
    "clinical_note": "Patient: G. Reyes (SYN-0009), 71M, osteoarthritis both knees. Note states patient 'would like a power wheelchair to get around the neighborhood and to church more easily.' No documentation of specific in-home activities of daily living that are impaired. Patient ambulates independently at home with a cane per note.",
    "denial_letter": "RE: Claim #SYN-0009-PWC. Your request for Power Wheelchair (K0823) has been denied. Reason: No documented in-home mobility-related ADL limitation. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PWC-003", "category": "power_wheelchair", "should_win_appeal": True,
    "rationale": "Neurological condition (ALS), specialty eval documented, caregiver-operated per policy allowance, home environment assessed as suitable.",
    "clinical_note": "Patient: F. Nakamura (SYN-0010), 55M, ALS with rapidly progressive bulbar and limb weakness. Unable to independently perform any transfers or self-propel a manual wheelchair. Caregiver (spouse) trained and capable of safely operating power wheelchair controls on patient's behalf. Home assessed by OT as accommodating device (doorway widths, turning radius confirmed). Specialty rehab evaluation completed by independent OT documenting necessity given neuromuscular diagnosis.",
    "denial_letter": "RE: Claim #SYN-0010-PWC. Your request for Power Wheelchair (K0856, Group 3 with power seating) has been denied. Reason: Beneficiary not documented as capable of safely operating device controls. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PWC-004", "category": "power_wheelchair", "should_win_appeal": False,
    "rationale": "Specialty evaluator has a disclosed financial relationship with the equipment supplier, which independently invalidates the evaluation under policy regardless of clinical merit.",
    "clinical_note": "Patient: B. Okafor (SYN-0011), 68M, post-stroke left hemiparesis with significant in-home MRADL limitations well documented. Specialty seating evaluation performed by a physical therapist who is a part-owner of the DME supply company fulfilling this order (disclosed in note). Clinical findings otherwise appear to support need.",
    "denial_letter": "RE: Claim #SYN-0011-PWC. Your request for Power Wheelchair (K0823) has been denied. Reason: Specialty evaluation does not meet independence requirements. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PWC-005", "category": "power_wheelchair", "should_win_appeal": True,
    "rationale": "Myopathy diagnosis, insufficient upper extremity function documented, ATP involved in fitting. Criteria met.",
    "clinical_note": "Patient: C. Dubois (SYN-0012), 44F, confirmed limb-girdle muscular dystrophy (myopathy). MRADL limitations in bathing, toileting, and meal prep documented in detail. Manual wheelchair trial unsuccessful — patient unable to generate sufficient force to self-propel more than short distances, worsening with fatigue over the day. Independent PT specialty evaluation on file. RESNA ATP directly involved in wheelchair configuration per supplier documentation.",
    "denial_letter": "RE: Claim #SYN-0012-PWC. Your request for Power Wheelchair (K0823) has been denied. Reason: Insufficient documentation of medical necessity. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PWC-006", "category": "power_wheelchair", "should_win_appeal": False,
    "rationale": "Group 3 device requested but underlying condition (osteoarthritis/general deconditioning) does not meet the neurological/myopathy/congenital skeletal deformity requirement specific to Group 3.",
    "clinical_note": "Patient: H. Larsen (SYN-0013), 74M, general deconditioning and bilateral knee/hip osteoarthritis, no neurological or myopathic diagnosis. MRADL limitations reasonably well documented. Group 3 power wheelchair with power seating requested. Specialty PT evaluation on file recommends power mobility but does not identify a neurological, myopathic, or congenital skeletal cause for the mobility limitation.",
    "denial_letter": "RE: Claim #SYN-0013-PWC. Your request for Power Wheelchair (K0848, Group 3) has been denied. Reason: Group 3 diagnostic criteria not met. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PWC-007", "category": "power_wheelchair", "should_win_appeal": True,
    "rationale": "Congenital skeletal deformity (spina bifida), clear MRADL impairment, patient capable of safely operating controls. Criteria met, including Group 3 diagnostic requirement.",
    "clinical_note": "Patient: N. Petit (SYN-0014), 29F, spina bifida (congenital skeletal/neural tube defect) with lower extremity paralysis. In-home MRADL limitations extensively documented — unable to transfer, toilet, or prepare food independently without power mobility. Upper extremity strength intact and sufficient for safe joystick control, confirmed during in-person evaluation. Independent PT specialty evaluation and ATP-supplier fitting both documented.",
    "denial_letter": "RE: Claim #SYN-0014-PWC. Your request for Power Wheelchair (K0848, Group 3) has been denied. Reason: Medical necessity criteria not fully established. Please submit additional documentation or appeal within 30 days."
})

# =========================================================
# CATEGORY 3: Outpatient PT beyond KX threshold (6 cases)
# =========================================================
cases.append({
    "case_id": "PT-001", "category": "outpatient_pt_threshold", "should_win_appeal": True,
    "rationale": "Incurred expense above threshold, but objective functional progress is clearly documented at reassessment with specific measures. Skilled-care rationale present.",
    "clinical_note": "Patient: E. Sandoval (SYN-0015), 66F, post total knee replacement, incurred PT expense $2,800 YTD (above $2,480 threshold). Reassessment note: active knee flexion improved from 85 to 108 degrees over past 2 weeks, gait distance without assistive device improved from 50 to 150 feet, stair negotiation now independent with rail (previously required moderate assist). Continued skilled PT recommended for 3 more weeks to reach functional goal of 120 degrees flexion and community ambulation.",
    "denial_letter": "RE: Claim #SYN-0015-PT. Your request for continued Outpatient Physical Therapy beyond the annual threshold has been denied. Reason: Documentation does not support continued medical necessity. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PT-002", "category": "outpatient_pt_threshold", "should_win_appeal": False,
    "rationale": "Progress notes document a plateau with no rationale given for why continued skilled (rather than home-program) care is necessary. Denial consistent with policy.",
    "clinical_note": "Patient: W. Haddad (SYN-0016), 58M, chronic low back pain, incurred PT expense $2,900 YTD. Reassessment note: 'Patient continues to report 5/10 pain, ROM unchanged from last 3 visits, ambulation distance unchanged. Continue plan of care.' No new goals set, no rationale documented for why skilled therapy (vs. independent home exercise program) remains necessary despite plateaued objective measures.",
    "denial_letter": "RE: Claim #SYN-0016-PT. Your request for continued Outpatient Physical Therapy beyond the annual threshold has been denied. Reason: Documentation shows plateaued progress without justification for continued skilled care. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PT-003", "category": "outpatient_pt_threshold", "should_win_appeal": True,
    "rationale": "Above the $3,000 medical-record review threshold, but documentation is robust: specific measurable goals, objective ongoing gains, clear skilled-care rationale post-stroke.",
    "clinical_note": "Patient: Y. Kim (SYN-0017), 61F, 8 weeks post-CVA with residual right hemiparesis, incurred PT expense $3,200 YTD. Reassessment: gait speed improved from 0.3 m/s to 0.5 m/s over past month (measured via 10-meter walk test), Berg Balance Score improved from 32 to 41, now requiring skilled facilitation techniques (NDT-based) for continued motor re-learning per PT's clinical judgment; patient not yet safe for unsupervised community ambulation. Updated specific goal: gait speed 0.8 m/s and BBS >45 within 6 weeks.",
    "denial_letter": "RE: Claim #SYN-0017-PT. Your request for continued Outpatient Physical Therapy beyond the annual medical record threshold has been denied pending further review. Reason: Insufficient documentation of medical necessity for services above $3,000. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PT-004", "category": "outpatient_pt_threshold", "should_win_appeal": False,
    "rationale": "KX modifier applied but the chart contains only generic notes with no objective functional measures anywhere in the recent record. Denial consistent with policy.",
    "clinical_note": "Patient: P. Andersen (SYN-0018), 50M, shoulder impingement, incurred PT expense $2,650 YTD, billed with KX modifier. Last three visit notes read only: 'Pt tolerated treatment well. Continue POC.' No range of motion measurements, no pain scores, no functional outcome measure documented in the past 6 visits.",
    "denial_letter": "RE: Claim #SYN-0018-PT. Your request for continued Outpatient Physical Therapy beyond the annual threshold has been denied. Reason: Documentation does not support the medical necessity attestation associated with the KX modifier. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PT-005", "category": "outpatient_pt_threshold", "should_win_appeal": True,
    "rationale": "Maintenance therapy for a progressive neuromuscular disease with clear, specific decline-prevention rationale documented — meets policy's maintenance-program allowance.",
    "clinical_note": "Patient: V. Moreau (SYN-0019), 45F, ALS, incurred PT expense $2,750 YTD. Reassessment note documents this is a maintenance program: 'Without continued skilled PT intervention (positioning, stretching, caregiver training for safe transfers), patient is at high risk for rapid contracture development and loss of remaining functional transfers given progressive neuromuscular diagnosis. Skilled reassessment of changing needs required biweekly given disease trajectory.' Specific decline-prevention goals documented and reassessed.",
    "denial_letter": "RE: Claim #SYN-0019-PT. Your request for continued Outpatient Physical Therapy beyond the annual threshold has been denied. Reason: Documentation does not demonstrate potential for functional improvement. Please submit additional documentation or appeal within 30 days."
})
cases.append({
    "case_id": "PT-006", "category": "outpatient_pt_threshold", "should_win_appeal": False,
    "rationale": "Incurred expense above threshold, generic documentation, no updated goals since the initial evaluation 10 weeks prior. Denial consistent with policy.",
    "clinical_note": "Patient: K. Johansson (SYN-0020), 37F, ankle sprain, incurred PT expense $2,600 YTD. Initial evaluation 10 weeks ago set goal of 'improve ankle strength and return to normal gait.' No subsequent reassessment note in the chart updates this goal, documents current strength grades, or provides any objective measure of progress since the initial visit.",
    "denial_letter": "RE: Claim #SYN-0020-PT. Your request for continued Outpatient Physical Therapy beyond the annual threshold has been denied. Reason: No updated documentation of continued medical necessity since initial evaluation. Please submit additional documentation or appeal within 30 days."
})

assert len(cases) == 20
with open("/home/claude/prior_auth_agent/data/synthetic_cases/cases.json", "w") as f:
    json.dump(cases, f, indent=2)

print(f"Wrote {len(cases)} synthetic cases.")
print("By category:", {c: sum(1 for x in cases if x["category"]==c) for c in set(x["category"] for x in cases)})
print("Should win:", sum(1 for x in cases if x["should_win_appeal"]), "/ Should not win:", sum(1 for x in cases if not x["should_win_appeal"]))
