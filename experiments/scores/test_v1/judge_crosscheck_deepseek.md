# Judge cross-check with DeepSeek: agreement (test split, manual-evaluation sample, exploratory)

Cross-check run `20261202T130821Z_crosscheck_deepseek-v4-pro_86749a9`; frozen judge run `20261201T092437Z_judge_test_0d2cdce`. Decision record: `docs/decisions/2026-12-02_judge_crosscheck_deepseek.md`.

Model requested `deepseek-v4-pro`; returned {'deepseek-v4-pro': 166}. Valid outputs 164 of 166; invalid 2 {'schema_violation': 2}. Cost $0.1719 at the scheduled price ($0.3439 at peak prices); balance difference {'CNY': '0.67', 'USD': '0.00'}.

Rows with an invalid DeepSeek output are left out of every comparison (n = rows used). "astra vs author (same rows)" repeats the frozen judge's agreement with the author on those rows.

Annotation: The labels were decided by the author. An AI assistant was used to explain English passages and to draft English notes. Rows S001, S007, S022, S024 and S032 were discussed with the assistant before their labels were decided.

## Agreement

| Version | Comparison | Judgment | n | Raw agreement | Cohen's κ |
|---|---|---|---:|---:|---:|
| all rows | deepseek vs author | support, 3 classes | 134 | 87.3% (117/134) | 0.566 |
| all rows | deepseek vs author | support, supported vs other | 134 | 88.1% (118/134) | 0.580 |
| all rows | deepseek vs author | restatement | 30 | 93.3% (28/30) | 0.000 |
| all rows | deepseek vs astra | support, 3 classes | 134 | 91.8% (123/134) | 0.680 |
| all rows | deepseek vs astra | support, supported vs other | 134 | 91.8% (123/134) | 0.672 |
| all rows | deepseek vs astra | restatement | 30 | 100.0% (30/30) | n/a |
| all rows | astra vs author same rows | support, 3 classes | 134 | 88.1% (118/134) | 0.532 |
| all rows | astra vs author same rows | support, supported vs other | 134 | 88.8% (119/134) | 0.552 |
| all rows | astra vs author same rows | restatement | 30 | 93.3% (28/30) | 0.000 |
| excluding the 5 discussed rows | deepseek vs author | support, 3 classes | 129 | 88.4% (114/129) | 0.591 |
| excluding the 5 discussed rows | deepseek vs author | support, supported vs other | 129 | 88.4% (114/129) | 0.581 |
| excluding the 5 discussed rows | deepseek vs author | restatement | 30 | 93.3% (28/30) | 0.000 |
| excluding the 5 discussed rows | deepseek vs astra | support, 3 classes | 129 | 91.5% (118/129) | 0.662 |
| excluding the 5 discussed rows | deepseek vs astra | support, supported vs other | 129 | 91.5% (118/129) | 0.655 |
| excluding the 5 discussed rows | deepseek vs astra | restatement | 30 | 100.0% (30/30) | n/a |
| excluding the 5 discussed rows | astra vs author same rows | support, 3 classes | 129 | 89.1% (115/129) | 0.557 |
| excluding the 5 discussed rows | astra vs author same rows | support, supported vs other | 129 | 89.1% (115/129) | 0.550 |
| excluding the 5 discussed rows | astra vs author same rows | restatement | 30 | 93.3% (28/30) | 0.000 |

## Confusion matrices: all rows

**deepseek vs author, support, 3 classes** (rows: author, columns: deepseek)

| author \ deepseek | supported | partially_supported | not_supported | total |
|---|---:|---:|---:|---:|
| supported | 103 | 5 | 3 | 111 |
| partially_supported | 7 | 13 | 1 | 21 |
| not_supported | 1 | 0 | 1 | 2 |
| total | 111 | 18 | 5 | 134 |

**deepseek vs author, support, supported vs other** (rows: author, columns: deepseek)

| author \ deepseek | supported | other | total |
|---|---:|---:|---:|
| supported | 103 | 8 | 111 |
| other | 8 | 15 | 23 |
| total | 111 | 23 | 134 |

**deepseek vs author, restatement** (rows: author, columns: deepseek)

| author \ deepseek | correct | incorrect | total |
|---|---:|---:|---:|
| correct | 28 | 0 | 28 |
| incorrect | 2 | 0 | 2 |
| total | 30 | 0 | 30 |

**deepseek vs astra, support, 3 classes** (rows: astra, columns: deepseek)

| astra \ deepseek | supported | partially_supported | not_supported | total |
|---|---:|---:|---:|---:|
| supported | 109 | 7 | 2 | 118 |
| partially_supported | 2 | 11 | 0 | 13 |
| not_supported | 0 | 0 | 3 | 3 |
| total | 111 | 18 | 5 | 134 |

**deepseek vs astra, support, supported vs other** (rows: astra, columns: deepseek)

| astra \ deepseek | supported | other | total |
|---|---:|---:|---:|
| supported | 109 | 9 | 118 |
| other | 2 | 14 | 16 |
| total | 111 | 23 | 134 |

**deepseek vs astra, restatement** (rows: astra, columns: deepseek)

| astra \ deepseek | correct | incorrect | total |
|---|---:|---:|---:|
| correct | 30 | 0 | 30 |
| incorrect | 0 | 0 | 0 |
| total | 30 | 0 | 30 |

## Confusion matrices: excluding the 5 discussed rows

**deepseek vs author, support, 3 classes** (rows: author, columns: deepseek)

| author \ deepseek | supported | partially_supported | not_supported | total |
|---|---:|---:|---:|---:|
| supported | 100 | 5 | 3 | 108 |
| partially_supported | 6 | 13 | 0 | 19 |
| not_supported | 1 | 0 | 1 | 2 |
| total | 107 | 18 | 4 | 129 |

**deepseek vs author, support, supported vs other** (rows: author, columns: deepseek)

| author \ deepseek | supported | other | total |
|---|---:|---:|---:|
| supported | 100 | 8 | 108 |
| other | 7 | 14 | 21 |
| total | 107 | 22 | 129 |

**deepseek vs author, restatement** (rows: author, columns: deepseek)

| author \ deepseek | correct | incorrect | total |
|---|---:|---:|---:|
| correct | 28 | 0 | 28 |
| incorrect | 2 | 0 | 2 |
| total | 30 | 0 | 30 |

**deepseek vs astra, support, 3 classes** (rows: astra, columns: deepseek)

| astra \ deepseek | supported | partially_supported | not_supported | total |
|---|---:|---:|---:|---:|
| supported | 105 | 7 | 2 | 114 |
| partially_supported | 2 | 11 | 0 | 13 |
| not_supported | 0 | 0 | 2 | 2 |
| total | 107 | 18 | 4 | 129 |

**deepseek vs astra, support, supported vs other** (rows: astra, columns: deepseek)

| astra \ deepseek | supported | other | total |
|---|---:|---:|---:|
| supported | 105 | 9 | 114 |
| other | 2 | 13 | 15 |
| total | 107 | 22 | 129 |

**deepseek vs astra, restatement** (rows: astra, columns: deepseek)

| astra \ deepseek | correct | incorrect | total |
|---|---:|---:|---:|
| correct | 30 | 0 | 30 |
| incorrect | 0 | 0 | 0 |
| total | 30 | 0 | 30 |

## Three-way comparison

| Version | Judgment | n | all three agree | only deepseek agrees with author | only astra agrees with author | models agree author differs | all three differ |
|---|---|---:|---:|---:|---:|---:|---:|
| all rows | support, 3 classes | 134 | 112 | 5 | 6 | 11 | 0 |
| all rows | support, supported vs other | 134 | 113 | 5 | 6 | 10 | 0 |
| all rows | restatement | 30 | 28 | 0 | 0 | 2 | 0 |
| excluding the 5 discussed rows | support, 3 classes | 129 | 109 | 5 | 6 | 9 | 0 |
| excluding the 5 discussed rows | support, supported vs other | 129 | 109 | 5 | 6 | 9 | 0 |
| excluding the 5 discussed rows | restatement | 30 | 28 | 0 | 0 | 2 | 0 |

## Leniency

| Version | Author label | rows | DeepSeek valid | DeepSeek | astra | astra (DeepSeek-valid rows) | both |
|---|---|---:|---:|---:|---:|---:|---:|
| all rows | partially or not → model says supported | 23 | 23 | 8 | 11 | 11 | 8 |
| all rows | supported → model says other | 113 | 111 | 8 | 4 | 4 | 2 |
| excluding the 5 discussed rows | partially or not → model says supported | 21 | 21 | 7 | 10 | 10 | 7 |
| excluding the 5 discussed rows | supported → model says other | 110 | 108 | 8 | 4 | 4 | 2 |

## DeepSeek–author disagreements

Support: three-class disagreements; "binary" marks those that also disagree on supported vs other; "discussed" marks the 5 rows discussed with the assistant.

### S007 (support, relation; binary, discussed)

Item: Relation: “Hypoxic pulmonary vasoconstriction and pulmonary pressure elevation” —invocation→ “Right ventricular pressure overload and dysfunction” / Reading: The process “Hypoxic pulmonary vasoconstriction and pulmonary pressure elevation” triggers the process “Right ventricular pressure overload and dysfunction”.

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage lists hypoxic vasoconstriction as a cause of pulmonary hypertension and states pulmonary hypertension shows signs of right ventricular overload.

### S032 (support, relation; discussed)

Item: Relation: “Deep leg-vein thrombus” —instrument→ “Bedside lower-extremity Doppler ultrasonography” / Reading: “Deep leg-vein thrombus” enables the process “Bedside lower-extremity Doppler ultrasonography” without being changed by it.

Author: **partially_supported**. DeepSeek: **not_supported**. Frozen judge: not_supported.

DeepSeek reason: The passage states ultrasound reveals a DVT, not that a thrombus enables Doppler ultrasonography.

### S034 (support, relation; binary)

Item: Relation: “Atrial fibrillation” —output_state→ “Rapid and irregularly irregular at 110/min” (a state of “Ventricular response reflected in the pulse”) / Reading: The process “Atrial fibrillation” puts “Ventricular response reflected in the pulse” into the state “Rapid and irregularly irregular at 110/min”.

Author: **supported**. DeepSeek: **partially_supported**. Frozen judge: supported.

DeepSeek reason: The passage states AF causes an irregularly irregular pulse but does not state a rapid ventricular response or 110/min.

### S044 (support, relation; binary)

Item: Relation: “Acute infective endocarditis” —invocation→ “Systemic febrile response” / Reading: The process “Acute infective endocarditis” triggers the process “Systemic febrile response”.

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage states suspected infective endocarditis may present with fever and chills, entailing a systemic febrile response.

### S047 (support, element; binary)

Item: Process: “Pulmonary pressure overload impairing right ventricular function”

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage describes pulmonary hypertension with right ventricular overload and right-sided CHF, entailing that pulmonary pressure overload impairs right ventricular function.

### S048 (support, element; binary)

Item: State “Slower ventricular pulse during atrial fibrillation” of the object “Ventricular pulse”

Author: **not_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage lists beta-blockers for rate control in AF, which entails slowing the ventricular pulse.

### S049 (support, sentence; binary)

Item: Sentence: “Pulmonary embolism is the leading concern because pleuritic pain, dyspnea, and hypoxemia after long-distance travel are characteristic clues.”

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage reports a patient with pleuritic chest pain, dyspnea, hypoxemia after long flight, and PE was suspected, supporting these as characteristic clues.

### S052 (support, relation; binary)

Item: Relation: “Torsades de pointes” —output_state→ “Polymorphic VT with cyclic QRS axis changes” (a state of “Ventricular rhythm”) / Reading: The process “Torsades de pointes” puts “Ventricular rhythm” into the state “Polymorphic VT with cyclic QRS axis changes”.

Author: **supported**. DeepSeek: **partially_supported**. Frozen judge: supported.

DeepSeek reason: Passage supports Torsades as polymorphic VT with changing QRS morphology/twisting but does not explicitly mention cyclic QRS axis changes.

### S054 (support, sentence; binary)

Item: Sentence: “A holosystolic murmur heard best at the apex indicates mitral regurgitation.”

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage states the murmur of mitral regurgitation is holosystolic and best heard over the cardiac apex.

### S060 (support, relation; binary)

Item: Relation: “Thromboembolic obstruction of pulmonary arteries” —effect→ “Lungs” / Reading: The process “Thromboembolic obstruction of pulmonary arteries” changes “Lungs”.

Author: **supported**. DeepSeek: **not_supported**. Frozen judge: not_supported.

DeepSeek reason: The passages state clots were in the pulmonary arteries but do not state that this process changes the lungs; in fact they note no pleural effusion, collapse, or consolidation.

### S063 (support, element; binary)

Item: Object: “Dependent capillary hydrostatic pressure”

Author: **supported**. DeepSeek: **partially_supported**. Frozen judge: partially_supported.

DeepSeek reason: The passage supports increased capillary pressure as a cause of edema but does not address its dependent/gravity-related nature.

### S070 (support, element; binary)

Item: Process: “Lower-extremity venous ultrasonography (Doppler) to detect DVT”

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage states that ultrasound reveals a deep vein thrombosis in the lower extremity, directly supporting use of lower-extremity venous ultrasonography to detect DVT.

### S073 (support, relation; binary)

Item: Relation: “Leg venous stasis” —instrument→ “Deep venous thrombosis” / Reading: “Leg venous stasis” enables the process “Deep venous thrombosis” without being changed by it.

Author: **partially_supported**. DeepSeek: **supported**. Frozen judge: supported.

DeepSeek reason: The passage lists stasis (immobility, surgery) in Virchow’s triad and states most emboli arise from deep leg vein DVTs, supporting that leg venous stasis enables DVT.

### S075 (support, relation; binary)

Item: Relation: “Right ventricular pressure overload and dysfunction” —invocation→ “Systemic venous congestion and transmission of back pressure to capillaries” / Reading: The process “Right ventricular pressure overload and dysfunction” triggers the process “Systemic venous congestion and transmission of back pressure to capillaries”.

Author: **supported**. DeepSeek: **partially_supported**. Frozen judge: supported.

DeepSeek reason: Passages support edema from elevated venous/capillary pressure in heart failure and associate RV overload with right-sided CHF, but not the specific causal trigger.

### S094 (support, relation; binary)

Item: Relation: “Slowing of leg venous return during immobility” —result→ “Leg venous stasis” / Reading: The process “Slowing of leg venous return during immobility” creates “Leg venous stasis”.

Author: **supported**. DeepSeek: **partially_supported**. Frozen judge: supported.

DeepSeek reason: The passage lists immobility under stasis but does not state slowed venous return as the mechanism.

### S109 (support, relation; binary)

Item: Relation: “Deep venous thrombosis” —result→ “Deep leg-vein thrombus” / Reading: The process “Deep venous thrombosis” creates “Deep leg-vein thrombus”.

Author: **supported**. DeepSeek: **not_supported**. Frozen judge: supported.

DeepSeek reason: The passage states emboli originate from DVTs in the deep leg veins, not that deep venous thrombosis creates a deep leg-vein thrombus.

### S118 (support, relation; binary)

Item: Relation: “Suspected embolic obstruction of pulmonary arterial flow” —effect→ “Lungs” / Reading: The process “Suspected embolic obstruction of pulmonary arterial flow” changes “Lungs”.

Author: **supported**. DeepSeek: **not_supported**. Frozen judge: supported.

DeepSeek reason: The passage notes clear lungs and no effusion/collapse/consolidation and does not state that the embolic obstruction changes the lungs.

### Q001 (restatement, element)

Item: State “Reduced to 92%” of the object “Oxygen saturation”

Author: **incorrect**. DeepSeek: **correct**. Frozen judge: correct.

DeepSeek reason: The stem states an O2 saturation of 92%, which is accurately summarized as reduced to 92%.

### Q015 (restatement, element)

Item: State “Recurrent transient loss” of the object “Consciousness”

Author: **incorrect**. DeepSeek: **correct**. Frozen judge: correct.

DeepSeek reason: The patient had two episodes of loss of consciousness, both transient, as stated in the stem.

## Invalid DeepSeek outputs

- S039 (support): schema_violation: 'The passage states edema from increased capillary pressure may be generalized in heart failure or localized to one extremity with unilateral thrombophlebitis, supporting that a localized DVT would cause unilateral rather than bilateral edema.' is too long
- S058 (support): schema_violation: 'The passage states edema due to increased capillary pressure may result from elevated venous pressure, as in heart failure, supporting that systemic venous congestion raises capillary hydrostatic pressure.' is too long
