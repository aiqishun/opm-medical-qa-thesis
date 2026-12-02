# Post hoc item 1: evidence sources of the unsourced C4 path relations (exploratory)

Run `20261202T233847Z_posthoc_test_8a5ed4a`; 55 relations (C4 support paths, grounding none).

| Class | Relations |
|---|---:|
| in_Eq_supported | 4 |
| in_Eq_partially_supported | 18 |
| targeted_supported | 19 |
| targeted_partially_supported | 10 |
| not_found | 4 |

| Relation type | in_Eq_supported | in_Eq_partially_supported | targeted_supported | targeted_partially_supported | not_found |
|---|---:|---:|---:|---:|---:|
| effect | 0 | 1 | 0 | 0 | 0 |
| exhibition | 0 | 1 | 1 | 0 | 0 |
| input_state | 2 | 2 | 2 | 1 | 2 |
| instrument | 0 | 5 | 2 | 3 | 1 |
| invocation | 0 | 2 | 7 | 1 | 0 |
| output_state | 2 | 6 | 5 | 4 | 0 |
| result | 0 | 1 | 2 | 1 | 1 |

Invalid judge outputs: 1(a) 0, 1(b) 0. Overlap of the targeted top 10 with E_q (passages: relations): {0: 31, 1: 2}.

## Examples: in_Eq (seed 20261129)

- `mq_0a7d81ed4d543350f6b1fae3a43778b490d47f3ac54c6a7a96889ffa9d3399d1:r8` (instrument): Relation: “Clopidogrel” —instrument→ “Dual antiplatelet inhibition of platelet aggregation”
  - passages: First_Aid_Step2:000027, InternalMed_Harrison:013257, Pharmacology_Katzung:000835, Anatomy_Gray:000182, InternalMed_Harrison:012170, First_Aid_Step2:000028, InternalMed_Harrison:013479, Pharmacology_Katzung:000999, Obstentrics_Williams:004490, Pharmacology_Katzung:003329
  - label: partially_supported; reason: The passage lists clopidogrel and aspirin among drugs to consider for acute MI, but does not state that they are used together to inhibit platelet aggregation.
- `mq_9d945e0ec10bd87884fed08dad22aebd8c1523d403d712bf3e6a8fc5bab1eb2c:r1` (instrument): Relation: “Membranous ventricular septal defect” —instrument→ “Systolic left-to-right flow across the defect”
  - passages: InternalMed_Harrison:012748, InternalMed_Harrison:002021, InternalMed_Harrison:002057, Pediatrics_Nelson:002024, InternalMed_Harrison:002039, InternalMed_Harrison:002064, InternalMed_Harrison:002025, InternalMed_Harrison:012816, InternalMed_Harrison:012849, InternalMed_Harrison:012942
  - label: partially_supported; reason: The passages describe shunting across a VSD and associate VSDs with holosystolic murmurs, but they do not establish left-to-right flow through a membranous VSD.
- `mq_deb13a78384e054ee263801f343980b06d931a99b88113514891d99829babb6a:r2` (result): Relation: “Alcohol-related disruption of fetal ventricular septation” —result→ “Ventricular septal defect”
  - passages: First_Aid_Step2:000550, InternalMed_Harrison:012113, InternalMed_Harrison:012849, InternalMed_Harrison:002041, First_Aid_Step1:000178, First_Aid_Step2:000746, Pathology_Robbins:000960, InternalMed_Harrison:002044, InternalMed_Harrison:012110, InternalMed_Harrison:002046
  - label: partially_supported; reason: The passages state that VSD is more common in fetal alcohol syndrome but do not establish that alcohol causes VSD by disrupting fetal ventricular septation.
- `mq_37e2c2f3ffde349b25dd2ea5c8d05167c1d1ba431297e18ae175d5898574ab42:r6` (instrument): Relation: “Propranolol” —instrument→ “Beta blockade slowing atrioventricular nodal conduction”
  - passages: Pediatrics_Nelson:002024, InternalMed_Harrison:002061, Pediatrics_Nelson:002026, InternalMed_Harrison:012849, InternalMed_Harrison:013133, First_Aid_Step2:000010, InternalMed_Harrison:002037, Pediatrics_Nelson:001990, First_Aid_Step2:000746, InternalMed_Harrison:012775
  - label: partially_supported; reason: The passages state that β-blockers slow AV nodal conduction but do not identify propranolol as a β-blocker.
- `mq_2f2c93e81a637268e4c9badcb75a62c9f501baa2f83faae36b420b927ffee54e:r2` (invocation): Relation: “Traumatic accumulation of blood in the pericardial sac” —invocation→ “Cardiac tamponade impairing ventricular filling”
  - passages: InternalMed_Harrison:013115, InternalMed_Harrison:013092, InternalMed_Harrison:014731, InternalMed_Harrison:013914, InternalMed_Harrison:014458, InternalMed_Harrison:013917, InternalMed_Harrison:001971, InternalMed_Harrison:013913, InternalMed_Harrison:013912, InternalMed_Harrison:001934
  - label: partially_supported; reason: The passages discuss cardiac compression after trauma and describe tamponade, but do not state that traumatic pericardial bleeding causes tamponade or impairs ventricular filling.

## Examples: targeted (seed 20261129)

- `mq_e4120b536bf39418f3c0eb1362647ab2f35f801c0d68847af0f11586fc1b4f34:r6` (invocation): Relation: “Baroreflex activation following a transient fall in arterial pressure” —invocation→ “Sinus rate acceleration from steeper pacemaker depolarization”
  - passages: InternalMed_Harrison:013506, InternalMed_Harrison:001218, InternalMed_Harrison:012380, Pharmacology_Katzung:000564, InternalMed_Harrison:012431, InternalMed_Harrison:012129, Pharmacology_Katzung:000974, Physiology_Levy:001789, Physiology_Levy:001031, InternalMed_Harrison:013596 (overlap with E_q: 0)
  - label: supported; reason: A pressure fall unloads baroreceptors and reduces vagal input to the sinus node, allowing faster phase 4 depolarization to bring pacemaker cells to threshold sooner.
- `mq_0bbe56b9e72c1c880f8ff630f058ec70f0588169ea6fe44d5cddd34198ea8e17:r6` (instrument): Relation: “Ibuprofen plus colchicine, with omeprazole for gastroprotection as needed” —instrument→ “Anti-inflammatory treatment and recurrence prevention”
  - passages: InternalMed_Harrison:013077, InternalMed_Harrison:018023, Pharmacology_Katzung:002739, InternalMed_Harrison:018030, Pharmacology_Katzung:002679, Pharmacology_Katzung:002148, InternalMed_Harrison:018008, InternalMed_Harrison:001210, Surgery_Schwartz:003701, Obstentrics_Williams:004874 (overlap with E_q: 0)
  - label: supported; reason: The passages support ibuprofen for pericardial inflammation, adjunctive colchicine to reduce recurrence, and omeprazole for gastric protection during NSAID therapy.
- `mq_37e2c2f3ffde349b25dd2ea5c8d05167c1d1ba431297e18ae175d5898574ab42:r1` (output_state): Relation: “Thyrotoxicosis” —output_state→ “Retracted” (a state of “Left upper eyelid”)
  - passages: Neurology_Adams:001609, Anatomy_Gray:001515, Surgery_Schwartz:004782, Anatomy_Gray:001514, Anatomy_Gray:001490, Anatomy_Gray:001516, Anatomy_Gray:001528, Histology_Ross:003073, Pathology_Robbins:002516, Anatomy_Gray:001543 (overlap with E_q: 0)
  - label: partially_supported; reason: The passages link thyrotoxicosis to sympathetic overactivity and sympathetic innervation to upper eyelid elevation, but do not state that overactivity causes lid retraction.
- `mq_28dfd090e8b8f4003eebe36f1b2d15d21262a2c3e78547ec4204f839f1c9e209:r3` (instrument): Relation: “Group D streptococci (Streptococcus gallolyticus)” —instrument→ “Infection and damage of the aortic valve”
  - passages: InternalMed_Harrison:008202, InternalMed_Harrison:007119, Neurology_Adams:004018, InternalMed_Harrison:008191, Obstentrics_Williams:004470, InternalMed_Harrison:008206, InternalMed_Harrison:007115, InternalMed_Harrison:008156, InternalMed_Harrison:008208, InternalMed_Harrison:007133 (overlap with E_q: 0)
  - label: partially_supported; reason: The passages identify S. gallolyticus as a cause of infective endocarditis but do not specifically describe infection and damage of the aortic valve.
- `mq_d138f56a33d18d0341318ca7e2f1db87181b74d3d7befb631c487207f5e6b022:r6` (result): Relation: “Poststreptococcal autoimmune inflammation (acute rheumatic fever)” —result→ “Aschoff bodies (granulomas with giant cells)”
  - passages: Pathoma_Husain:000115, InternalMed_Harrison:007246, Pediatrics_Nelson:001484, First_Aid_Step1:000134, Pathology_Robbins:000510, Pathology_Robbins:001510, Pathology_Robbins:000301, Pathology_Robbins:000512, Pathology_Robbins:000303, Pathology_Robbins:000302 (overlap with E_q: 0)
  - label: supported; reason: Robbins identifies Aschoff bodies as pathognomonic lesions of the cross-reactive immune response in acute rheumatic fever, and Pathoma describes giant cells within them.

## Examples: not_found (seed 20261129)

- `mq_11c32a243c25f448322e2cdfb885eb1b1ed316c5dd69850b273687cf495439c2:r3` (result): Relation: “Fragment detachment and entry into systemic circulation” —result→ “Tumor fragment in systemic circulation”
  - passages: Pharmacology_Katzung:000216, InternalMed_Harrison:000250, InternalMed_Harrison:006564, Surgery_Schwartz:008760, Physiology_Levy:001454, Biochemistry_Lippincott:001232, Cell_Biology_Alberts:004094, Surgery_Schwartz:003174, InternalMed_Harrison:000247, Physiology_Levy:001458 (overlap with E_q: 0)
  - label: not_supported; reason: The passages describe invasive tumor cells entering leaky vessels, not a fragment breaking off an atrial tumor and entering the systemic circulation.
- `mq_0a7d81ed4d543350f6b1fae3a43778b490d47f3ac54c6a7a96889ffa9d3399d1:r6` (input_state): Relation: “Recently treated by angioplasty” (a state of “Coronary artery”) —input_state→ “Dual antiplatelet inhibition of platelet aggregation”
  - passages: Pharmacology_Katzung:001338, InternalMed_Harrison:013278, InternalMed_Harrison:000448, Pharmacology_Katzung:001300, InternalMed_Harrison:000447, InternalMed_Harrison:013279, Pharmacology_Katzung:002576, Pharmacology_Katzung:000825, InternalMed_Harrison:006483, InternalMed_Harrison:000451 (overlap with E_q: 0)
  - label: not_supported; reason: The passages say dual antiplatelet therapy reduces thrombosis risk after coronary stenting, not that it changes the artery’s status as recently treated by angioplasty.
- `mq_703b4c2730e2deb11a9e0009afddf550830b8fc7d4c7a7f8afacf15115d3226b:r7` (instrument): Relation: “Left ventricle” —instrument→ “Transthoracic echocardiography”
  - passages: Pediatrics_Nelson:001999, InternalMed_Harrison:013075, InternalMed_Harrison:013098, InternalMed_Harrison:013641, InternalMed_Harrison:012928, InternalMed_Harrison:012203, InternalMed_Harrison:012184, InternalMed_Harrison:012326, InternalMed_Harrison:012330, InternalMed_Harrison:013109 (overlap with E_q: 0)
  - label: not_supported; reason: Transthoracic echocardiography assesses left ventricular size and function; the passages describe the ventricle as the structure examined, not as an instrument that enables the examination.
- `mq_9d945e0ec10bd87884fed08dad22aebd8c1523d403d712bf3e6a8fc5bab1eb2c:r4` (input_state): Relation: “Holosystolic at baseline” (a state of “VSD murmur”) —input_state→ “Augmentation of systolic left-to-right shunt flow”
  - passages: InternalMed_Harrison:002048, InternalMed_Harrison:002031, InternalMed_Harrison:002073, InternalMed_Harrison:002028, InternalMed_Harrison:012748, Surgery_Schwartz:003386, InternalMed_Harrison:012747, InternalMed_Harrison:012113, Pediatrics_Nelson:002035, First_Aid_Step2:000550 (overlap with E_q: 1)
  - label: not_supported; reason: The passages attribute shortening of a holosystolic VSD murmur to a reduced interventricular pressure gradient, not to increased left-to-right shunt flow.

