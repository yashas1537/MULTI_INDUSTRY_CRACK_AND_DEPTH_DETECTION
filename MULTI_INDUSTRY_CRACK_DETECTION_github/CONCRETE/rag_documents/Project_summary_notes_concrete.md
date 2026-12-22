Title: Project summary notes (earlier concrete project)
Note: short notes written by the earlier project author. They mention FEMA/ACI/ISO documents but are
NOT those standards. Use as general cautious guidance only.

## KB001 - Visible crack patterns
Concrete cracks can appear as straight, curved, branching, or irregular lines. Image inspection can describe visible shape, orientation, distribution, and apparent continuity. Appearance alone does not establish the cause of a crack.
Recommendation: Document visible geometry, continuity, and location relative to structural load paths.
(The note cites: ACI 224.1R-07; FEMA 306)

## KB002 - Crack detection and segmentation
Object detection identifies regions containing suspected cracks. Segmentation identifies crack-shaped pixels. Model predictions may include false positives, missed cracks, and incomplete boundaries, so results should be reviewed by qualified personnel.
Recommendation: Use segmentation masks for relative pixel area tracking; do not assume 100% automated precision without validation.
(The note cites: ACI PRC-228.4-23)

## KB003 - Crack width measurement & calibration
Measurements in pixels describe image-space dimensions. Converting pixel width into millimetres requires suitable scale calibration and image geometry. Camera angle, perspective, resolution, and segmentation errors can affect measurement accuracy.
Recommendation: Always place an optical scale target or calibrated optical reference in the field of view.
(The note cites: ISO 16311-2:2014; ACI 224R-01)

## KB004 - Depth estimation limitations
Monocular depth estimation predicts scene depth from a single image. It does not directly measure how far a crack penetrates into concrete. Physical crack depth requires ultrasonic pulse velocity, impact echo, or core drilling.
Recommendation: Do not treat monocular depth maps as crack penetration depth. Use non-destructive acoustic or coring methods for depth.
(The note cites: ACI PRC-228.2R-13)

## KB005 - Vision-language model limitations
A vision-language model can summarize visible image features, but may generate unsupported details. Separate observable features from hypotheses. Do not infer moisture, crack causes, structural safety, or physical depth unless supported by reliable evidence.
Recommendation: Ground all VLM observations strictly in verifiable image pixels and established building codes.
(The note cites: NIST AI 100-1; ISO/IEC 23894)

## KB006 - Inspection documentation standards
An inspection record should include the image identifier, inspection date if available, detected crack regions, model confidence when available, image-space measurements, measurement units, calibration details, and limitations. Keep estimated values distinct from verified measurements.
Recommendation: Maintain standardized digital condition logs with timestamped geospatial and component identifiers.
(The note cites: ACI PRC-364.1-19; ISO 16311-1:2014)

## KB007 - Human verification and escalation
AI inspection results are decision-support information, not a certified structural assessment. Uncertain results or concerns about structural integrity should be reviewed by a qualified civil or structural engineering professional.
Recommendation: Escalate any non-trivial structural anomalies to a licensed professional engineer (PE/SE).
(The note cites: ASCE 7-22; IBC Section 1704)

## SEV001 - Low concern - preliminary visual triage
A small, apparently stable surface crack with no visible spalling, displacement, or exposed reinforcement may be recorded for monitoring. A photograph cannot establish structural safety or prove that a crack is stable. Record location, orientation, date and calibrated width. Seek qualified review if the crack is changing, affects a structural member, or its significance is uncertain.
Recommendation: Document the crack, baseline width, and establish a scheduled visual monitoring protocol (e.g. 6-12 months).
(The note cites: FEMA 306; ACI PRC-228.4-23)

## SEV002 - Moderate concern - further inspection recommended
Multiple or branching cracks, possible widening, localized surface damage, or cracks in critical structural members warrant closer inspection. Verify whether cracks are active, measure widths accurately, and check historical records. Arrange assessment by a structural engineer.
Recommendation: Install optical crack tell-tales or displacement sensors to verify active movement; arrange professional engineering inspection.
(The note cites: FEMA 306; ACI PRC-364.1-19)

## SEV003 - High concern - prompt professional assessment
Substantial spalling, crushing, delamination, exposed or possibly damaged reinforcement, significant displacement, or pronounced deformation are warning signs requiring prompt professional assessment. A photograph cannot determine the remaining structural capacity. If collapse or falling material appears imminent, keep people away and contact appropriate safety authorities.
Recommendation: Arrange immediate assessment by a qualified structural engineer. Restrict occupant load or access if structural adequacy is compromised.
(The note cites: FEMA P-2335; ATC-20)

## SEV004 - Insufficient evidence - severity undetermined
When the image is blurry, the crack-like feature is uncertain, calibration is absent, or model outputs conflict, do not force a low, moderate or high severity label. Request a clearer image, a scale reference, member type, location and inspection history. YOLO confidence is not a structural severity score.
Recommendation: Reject low-resolution or shadowed captures. Capture high-resolution perpendicular photos with standardized oblique illumination.
(The note cites: ACI PRC-228.4-23; ISO 16311-2:2014)

## SEV005 - Concrete inspection evidence and documentation
Record the image identifier, date, location, concrete member type, crack orientation and pattern, representative calibrated widths, visible spalling, displacement, exposed reinforcement, and changes from earlier inspections. Record water or corrosion staining only when actually visible. Do not estimate physical crack depth or capacity from a photo alone.
Recommendation: Create a unified inspection dossier combining segmentation maps, thermal/moisture readings, and ultrasonic records.
(The note cites: FEMA 306; ACI PRC-364.1-19; ISO 16311-2:2014)
