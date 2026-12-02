# Manual evaluation vs frozen judge: agreement (test split, exploratory)

Judge run `20261201T092437Z_judge_test_0d2cdce`; key `experiments/manual_eval_keys/test_v1.json`; annotated sheet sha256 `255ab23bfaecc1c8…` (not committed: contains textbook text).

## Annotation

标签由作者决定；AI 助手用于解释英文段落和起草英文备注；S001、S007、S022、S024、S032 这 5 条在定标签前与助手讨论过。

The labels were decided by the author. An AI assistant was used to explain English passages and to draft English notes. Rows S001, S007, S022, S024 and S032 were discussed with the assistant before their labels were decided.

Sensitivity version: excluding S001, S007, S022, S024, S032.

Rater notes are not included in the committed results.

## Summary

| Version | Judgment | n | Raw agreement | Cohen's κ |
|---|---|---:|---:|---:|
| all rows | support, 3 classes | 136 | 88.2% (120/136) | 0.533 |
| all rows | support, supported vs other | 136 | 89.0% (121/136) | 0.553 |
| all rows | restatement | 30 | 93.3% (28/30) | 0.000 |
| excluding the 5 rows | support, 3 classes | 131 | 89.3% (117/131) | 0.558 |
| excluding the 5 rows | support, supported vs other | 131 | 89.3% (117/131) | 0.551 |
| excluding the 5 rows | restatement | 30 | 93.3% (28/30) | 0.000 |

## Confusion matrices: all rows

**support, 3 classes**

| manual \ judge | supported | partially_supported | not_supported | total |
|---|---:|---:|---:|---:|
| supported | 109 | 3 | 1 | 113 |
| partially_supported | 10 | 10 | 1 | 21 |
| not_supported | 1 | 0 | 1 | 2 |
| total | 120 | 13 | 3 | 136 |

**support, supported vs other**

| manual \ judge | supported | other | total |
|---|---:|---:|---:|
| supported | 109 | 4 | 113 |
| other | 11 | 12 | 23 |
| total | 120 | 16 | 136 |

**restatement**

| manual \ judge | correct | incorrect | total |
|---|---:|---:|---:|
| correct | 28 | 0 | 28 |
| incorrect | 2 | 0 | 2 |
| total | 30 | 0 | 30 |

## Confusion matrices: excluding the 5 rows

**support, 3 classes**

| manual \ judge | supported | partially_supported | not_supported | total |
|---|---:|---:|---:|---:|
| supported | 106 | 3 | 1 | 110 |
| partially_supported | 9 | 10 | 0 | 19 |
| not_supported | 1 | 0 | 1 | 2 |
| total | 116 | 13 | 2 | 131 |

**support, supported vs other**

| manual \ judge | supported | other | total |
|---|---:|---:|---:|
| supported | 106 | 4 | 110 |
| other | 10 | 11 | 21 |
| total | 116 | 15 | 131 |

**restatement**

| manual \ judge | correct | incorrect | total |
|---|---:|---:|---:|
| correct | 28 | 0 | 28 |
| incorrect | 2 | 0 | 2 |
| total | 30 | 0 | 30 |

## Disagreements

Support: three-class disagreements; "binary" marks those that also disagree on supported vs other. "discussed" marks the 5 rows discussed with the assistant.

### S007 (support, relation; binary, discussed)

Item: Relation: “Hypoxic pulmonary vasoconstriction and pulmonary pressure elevation” —invocation→ “Right ventricular pressure overload and dysfunction” / Reading: The process “Hypoxic pulmonary vasoconstriction and pulmonary pressure elevation” triggers the process “Right ventricular pressure overload and dysfunction”.

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage identifies hypoxic vasoconstriction as a cause of pulmonary hypertension and describes right ventricular overload and right-sided heart failure as manifestations.

### S015 (support, sentence; binary)

Item: Sentence: “Anemia can cause a systolic flow murmur, not the diastolic murmur described here.”

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage identifies the anemia-associated flow murmur as systolic, which distinguishes it from the diastolic murmur described here.

### S032 (support, relation; discussed)

Item: Relation: “Deep leg-vein thrombus” —instrument→ “Bedside lower-extremity Doppler ultrasonography” / Reading: “Deep leg-vein thrombus” enables the process “Bedside lower-extremity Doppler ultrasonography” without being changed by it.

Manual: **partially_supported**. Judge: **not_supported**.

Judge reason: The passage describes the thrombus as a finding detected by ultrasound, not as an instrument that enables ultrasonography.

### S035 (support, sentence; binary)

Item: Sentence: “Anemia can explain the mucosal pallor and produce a systolic flow murmur, not the diastolic murmur described here.”

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage links anemia to pale mucous membranes and identifies the associated flow murmur as systolic, distinguishing it from the described diastolic murmur.

### S044 (support, relation; binary)

Item: Relation: “Acute infective endocarditis” —invocation→ “Systemic febrile response” / Reading: The process “Acute infective endocarditis” triggers the process “Systemic febrile response”.

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage identifies fever and chills as clinical manifestations of infective endocarditis, supporting a systemic febrile response.

### S047 (support, element; binary)

Item: Process: “Pulmonary pressure overload impairing right ventricular function”

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage links pulmonary hypertension to right ventricular overload and symptoms of right-sided heart failure, including edema.

### S048 (support, element; binary)

Item: State “Slower ventricular pulse during atrial fibrillation” of the object “Ventricular pulse”

Manual: **not_supported**. Judge: **supported**.

Judge reason: The passage lists β-blockers for rate control in atrial fibrillation, directly supporting a slower ventricular pulse during the arrhythmia.

### S049 (support, sentence; binary)

Item: Sentence: “Pulmonary embolism is the leading concern because pleuritic pain, dyspnea, and hypoxemia after long-distance travel are characteristic clues.”

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage describes pleuritic pain, dyspnea, and reduced oxygen saturation after a long-haul flight, with pulmonary embolism suspected and confirmed by CT angiography.

### S054 (support, sentence; binary)

Item: Sentence: “A holosystolic murmur heard best at the apex indicates mitral regurgitation.”

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage describes the murmur of chronic mitral regurgitation as holosystolic and best heard at the cardiac apex.

### S060 (support, relation; binary)

Item: Relation: “Thromboembolic obstruction of pulmonary arteries” —effect→ “Lungs” / Reading: The process “Thromboembolic obstruction of pulmonary arteries” changes “Lungs”.

Manual: **supported**. Judge: **not_supported**.

Judge reason: The passage reports clots in the pulmonary arteries but does not describe a resulting change in the lungs; it specifically notes no lung collapse or consolidation.

### S063 (support, element; binary)

Item: Object: “Dependent capillary hydrostatic pressure”

Manual: **supported**. Judge: **partially_supported**.

Judge reason: The passage links elevated capillary pressure to edema in heart failure but does not specifically discuss pressure in dependent body regions.

### S065 (support, relation; binary)

Item: Relation: “Thrombus of venous origin” —instrument→ “Embolic obstruction of pulmonary arterial flow” / Reading: “Thrombus of venous origin” enables the process “Embolic obstruction of pulmonary arterial flow” without being changed by it.

Manual: **supported**. Judge: **partially_supported**.

Judge reason: Gray identifies clots in the pulmonary arteries, and Katzung reports DVT alongside pulmonary emboli, but neither traces an obstructing clot to a vein or states that it remains unchanged.

### S070 (support, element; binary)

Item: Process: “Lower-extremity venous ultrasonography (Doppler) to detect DVT”

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage explicitly states that ultrasound revealed a deep vein thrombosis in the left lower extremity.

### S073 (support, relation; binary)

Item: Relation: “Leg venous stasis” —instrument→ “Deep venous thrombosis” / Reading: “Leg venous stasis” enables the process “Deep venous thrombosis” without being changed by it.

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage identifies stasis as part of Virchow’s triad, supporting its role as a predisposing condition for thrombosis in the deep leg veins.

### S100 (support, relation; binary)

Item: Relation: “Drug-induced delay in ventricular repolarization” —output_state→ “Prolonged QT interval” (a state of “QT interval”) / Reading: The process “Drug-induced delay in ventricular repolarization” puts “QT interval” into the state “Prolonged QT interval”.

Manual: **supported**. Judge: **partially_supported**.

Judge reason: The passage says drugs can prolong the QT interval, but it links delayed repolarization to inherited long QT syndrome without identifying it as the mechanism of drug-induced QT prolongation.

### S135 (support, relation; binary)

Item: Relation: “Deep leg-vein thrombus” —instrument→ “Ultrasound detection of leg-vein thrombosis” / Reading: “Deep leg-vein thrombus” enables the process “Ultrasound detection of leg-vein thrombosis” without being changed by it.

Manual: **partially_supported**. Judge: **supported**.

Judge reason: The passage states that ultrasound reveals a deep-vein thrombosis in the leg, so the existing thrombus is detected rather than changed by the scan.

### Q001 (restatement, element)

Item: State “Reduced to 92%” of the object “Oxygen saturation”

Manual: **incorrect**. Judge: **correct**.

Judge reason: The stem reports an oxygen saturation of 92%, which is below normal.

### Q015 (restatement, element)

Item: State “Recurrent transient loss” of the object “Consciousness”

Manual: **incorrect**. Judge: **correct**.

Judge reason: He lost consciousness for 1 minute at the store and again during the examination, supporting recurrent transient loss of consciousness.

