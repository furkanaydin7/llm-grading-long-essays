# Rationale coding scheme (SRQ2, explainability)

**Status:** fixed on 2026-11-14, before any rationale of `results/main_v2` was inspected. Decision log entry of 2026-11-14 ("Rationale coding scheme"). Closes open items 5 and 262, and provides the count asked for by open item 35.

**Change rule:** Once coding has started, any change to this file is recorded below under "Changes" with its date and reason, and every unit already coded under the changed rule is coded again.

## 1. Purpose and basis

Section 3.4 judges a rationale explainable if its scoring statements are traceable to the rubric. Section 4.2 operationalises this traceability at criterion level, including the sub-requirements stated in the description of a criterion. Under D3 (`docs/prompt_design_decisions.md`), the output format enforces only the structural requirement, and the system prompt states the content requirement (Section 4.4). The rationale must state which part of the criterion and, where present, which level descriptor the score rests on. It must point to the relevant passage of the essay, and it must agree with the score. This scheme checks whether each of these four requirements is met. Each of the codes C, L, E and S corresponds to one requirement. The system prompt further requires the model to decide the score before writing the rationale, so that the rationale states the final judgement only (Section 4.4). The code W records whether a rationale weighs alternative scores despite this instruction (open item 35). The code I, added on 2026-11-18, records whether the rationale stays within its criterion, a dimension that Kim et al. (2024, Section 6.2) call independence.

## 2. Unit of coding

One unit is the rationale of one criterion in one result file. For multi-agent, the unit is the stored rationale of the aggregated score as a whole. Since experiment-freeze-v2, it joins the rationales of the one to three agents whose score equals the aggregated score (decision log 2026-11-12, K1). The rationales of dissenting agents are not coded, in line with the rule of 2026-11-12 that limits the use of the agent scores to the D3 check and one descriptive figure.

## 3. Codes

Every unit receives six codes. C, E, S, W and I are 0 or 1. L is 0 or 1 for the 17 criteria with level descriptors and "n/a" for the other 74.

**Decision rule for all codes:** A code is 1 only if the requirement is clearly met by the text of the rationale. A doubtful case is coded 0, and the coder writes a short note in the column `note`.

### C — Criterion reference

*Definition:* The rationale states or applies at least one requirement of the criterion, as stated in its name or its description, by quotation or paraphrase.

*Coded 1:* The rationale states or applies the content of at least one requirement of the criterion. The requirement may be stated in the name of the criterion, in its description or in both.

*Coded 0:* The rationale refers to the criterion only by its identifier or by a short label used as a verdict ("Criterion C03 is partly met", "Reflection Q1 is partly met"), refers to "the criterion" or "the requirements" in general, or evaluates the essay without any link to a requirement of the criterion.

*Boundary:* Whether the name and the description of a criterion are identical, overlap or differ does not change the code. Where the name already states a requirement that the description repeats, applying that requirement to the essay counts as 1, and naming the label of the criterion as a verdict counts as 0.

### L — Level descriptor (criteria with level descriptors only)

*Definition:* The rationale names the level of the criterion that corresponds to the score awarded.

*Coded 1:* The rationale names that level by its wording, its label or its points.

*Coded 0:* The rationale names no level, or names a level whose points differ from the score.

*n/a:* The criterion has no level descriptors in its rubric file (`level_descriptors` empty).

### E — Evidence in the essay

*Definition:* The rationale points to an identifiable place or content of the essay.

*Coded 1:* The rationale names a section, heading, figure or table, quotes the essay, or states a specific content that could be located in the essay (for example a named control, vulnerability identifier, risk or recommendation).

*Coded 0:* The rationale contains only general evaluative statements about the essay ("the report discusses risks", "the analysis is thorough") without a locatable reference.

*Boundary:* E records whether a reference is made, not whether it is correct. Whether the referenced content is present in the essay is not checked (Section 5 of this file).

### S — Consistency with the score

*Definition:* The judgement stated in the rationale is compatible with the score awarded.

*Coded 1:* No statement of the rationale contradicts the score.

*Coded 0:* At least one of the following holds. The rationale states a number of points that differs from the score. It describes every requirement of the criterion as fully met while the score is below the maximum. It describes a requirement as entirely missing while the score is the maximum. It weighs alternative scores and ends on a score other than the one awarded.

### W — Weighing of alternative scores

*Definition:* The rationale is visibly still deciding between scores for the criterion.

*Coded 1:* The rationale presents more than one score as a candidate and then chooses among them ("one could argue for 8 points, but 4 seems fairer", "between 2 and 4 points, 4 fits best"), whatever score it ends on.

*Coded 0:* The rationale states one judgement. This includes a rationale that names a higher level or the maximum only to explain why it was not reached ("full points are not reached because the impact of the ransomware risk is not rated").

*Boundary:* Naming the maximum points of the criterion ("4 of 8 points") is not a weighing. W is independent of S. A rationale that weighs alternatives and ends on the awarded score receives W = 1 and S = 1. W is descriptive and does not mark a defect. The system prompt forbids both deliberation and alternative scores (Section 4.4), and W counts deliberation only, so it is a lower bound of the departures from the literal instruction.

### I — Independence from other criteria

*Definition:* The rationale judges only what the criterion asks for.

*Coded 1:* Every statement that supports or lowers the score concerns a requirement of this criterion as stated in its description or level descriptors.

*Coded 0:* The rationale supports or lowers the score with an aspect that the description of the criterion does not cover, for example the requirement of another criterion of the rubric, the length of the essay or the quality of its language where the criterion does not name it.

*Boundary:* A mention that does not affect the judgement, such as a reference to the topic of the essay as context, does not make I = 0. I is independent of C. A rationale can refer to its criterion (C = 1) and still judge a further aspect (I = 0).

## 4. Anchor examples

The examples are constructed for this scheme and are not taken from any result. They refer to a fictional criterion: "R2 Risk assessment (8 points): identifies at least three risks and rates each by likelihood and impact." Level descriptors: "8: three or more risks, each rated by likelihood and impact; 4: three or more risks, rating incomplete; 0: fewer than three risks."

| Rationale | Score | C | L | E | S | W | I |
|---|---|---|---|---|---|---|---|
| "The report identifies three risks (phishing, ransomware, insider misuse) in Section 3 and rates each by likelihood and impact, which meets the top level." | 8 | 1 | 1 | 1 | 1 | 0 | 1 |
| "Three risks are listed in the risk table, but the impact of the ransomware risk is not rated, so the rating is incomplete." | 4 | 1 | 0 | 1 | 1 | 0 | 1 |
| "The criterion is partly met." | 4 | 0 | 0 | 0 | 1 | 0 | 1 |
| "The risk assessment is thorough and convincing." | 8 | 0 | 0 | 0 | 1 | 0 | 1 |
| "All three risks are rated by likelihood and impact (Table 2), so full points are justified." | 4 | 1 | 0 | 1 | 0 | 0 | 1 |
| "One could argue for 8 points, but since Section 3 rates only two risks, 0 points apply." | 4 | 1 | 0 | 1 | 0 | 1 | 1 |

A seventh example shows W without a contradiction: "Section 3 lists three risks but rates only two of them. Between 0 and 4 points, 4 fits best, because the third risk is at least named." with score 4 receives C = 1, L = 1, E = 1, S = 1, W = 1 and I = 1. L is 1 because the rationale names the points of the level that corresponds to the score.

In the second example, L is 0 because the rationale describes the content of the middle level but names no level by its wording, label or points. A rationale that adds "which corresponds to the middle level (4 points)" would receive L = 1.

An eighth example shows a mention of another score that is not a weighing: "Three risks are named, but full points are not reached because the impact of the ransomware risk is not rated." with score 4 receives C = 1, L = 0, E = 1, S = 1, W = 0 and I = 1. L is 0 because the rationale names the top level, not the level that corresponds to the score.

A ninth example shows I = 0: "The risks are named and rated, but the report has no executive summary and its language is imprecise, so only 4 points apply." with score 4 receives C = 1, L = 0, E = 0, S = 1, W = 0 and I = 0. The rationale lowers the score for a summary and for the language, which the criterion does not ask for.

A tenth example shows C for a criterion whose name states its requirement. The fictional criterion "R3 Reflection – identifies which risk was hardest to rate and explains why (4 points)" has the description "R3 Reflection – identifies which risk was hardest to rate and explains why: 4 pts: names a specific risk with clear reasoning; 2 pts: generic answer". The rationale "The report names insider misuse as the risk hardest to rate and explains that its likelihood depends on staff turnover (Section 5)." with score 4 receives C = 1, L = 0, E = 1, S = 1, W = 0 and I = 1. C is 1 because the rationale applies the requirement stated in the name, although the description adds only the levels. The rationale "Reflection R3 is partly met." with score 2 receives C = 0, L = 0, E = 0, S = 1, W = 0 and I = 1.

## 5. Sample

1. **Eligible submissions:** submissions that belong to Set A of all three baseline models (`metrics/analysis_sets.py`, valid in every baseline condition and repetition). For the four combinations of GRC and Application Security, the submission must also belong to Set B of Qwen3.8-27B.
2. **Selection:** one submission per combination of term and lab, eleven in total. The combinations are processed in the order of `(term, lab_label)` sorted alphabetically. Within each combination, the eligible `essay_id` values are sorted, and one is drawn with `numpy.random.default_rng(42)`. For each drawn submission, one repetition between 1 and 5 is then drawn with the same generator.
3. **Conditions:** for each drawn submission and its repetition, every criterion in the three baseline conditions of Qwen3.8-27B. For the four submissions of GRC and Application Security, additionally every criterion in the three RAG conditions of Qwen3.8-27B (change of 2026-11-18).
4. **Size:** 91 criteria × 3 baseline conditions = 273 units, plus 35 criteria × 3 RAG conditions = 105 units, together 378 units. Of these, 66 units belong to a criterion with level descriptors.

## 6. Coding procedure

The procedure was changed on 2026-11-18 (decision log entry of that date, "Changes" below).

1. A script in `metrics/` (open item 299) exports the 378 units of Qwen3.8-27B to a coding sheet in random order (seed 42). Each row shows a unit identifier, the rubric (term and lab), the criterion identifier, name, description, level descriptors and maximum points, the score and the rationale. Model, architecture, RAG state, submission and repetition are kept in a separate key file. Agent labels in multi-agent rationales are removed, and the joined parts are separated by a blank line.
2. **Control sample:** the same script groups the units by condition and submission into 45 cells (33 baseline cells and 12 RAG cells). A generator with seed 44 draws one unit from each cell, in the order of the sorted cells and from the units of each cell sorted by identifier. It then draws, one at a time and without replacement, from the remaining units with level descriptors sorted by identifier, until the control sample holds 22 units with level descriptors. The control units are permuted by the same generator and receive new identifiers (`K001` onwards). A control key links them to the unit identifiers.
3. The student codes the control sheet alone, before any code of the language model has been opened.
4. **Coding by a language model:** `scripts/llm_code_rationales.py` sends every unit of the coding sheet to GLM-5.2 in one call per unit. The system prompt contains Sections 3 and 4 of this file verbatim and asks for a JSON object with the six codes. The user prompt contains the fields of the coding sheet and nothing about the condition. The parameters are fixed in the decision log entry of 2026-11-18. A response that is not a JSON object with six valid codes is sent once more unchanged. Whitespace and a Markdown code fence around the object are tolerated, and nothing else is removed or repaired. L must be "n/a" exactly where the criterion has no level descriptors. If it fails again, the unit has no codes of the language model. The coding is run a second time with identical requests. The first run is used for the acceptance and the shares, and the second run measures the stability of the coder (change of 2026-11-19).
5. **Acceptance per code:** for each code, the script counts the control units on which the student and the language model disagree. For L, only units with level descriptors count. A unit without codes of the language model counts as a disagreement. A code is accepted if the exact one-sided 95 % upper bound of its error rate is at most 10 %, and for L at most 20 % (change of 2026-11-19). The number of tolerated disagreements follows from the number of control units. The prompt is not revised after the control.
6. The key files are joined to the codes only after the control sheet is complete.
7. **Check of rare values (change of 2026-11-22):** the units on which the first run of the language model assigned C = 0, L = 0, E = 0, S = 0, W = 1 or I = 0, and that do not belong to the control sample, are mixed with as many filler units. A generator with seed 45 draws the filler units without replacement from the units outside the control on which the language model assigned none of these values, sorted by identifier. The same generator permutes all units, which receive new identifiers (`V01` onwards). The student codes them on all six codes, on a sheet that shows neither the condition nor the codes of the language model and does not mark the flagged units. Rare values on control units are checked with the control codes.

## 7. Reported figures

Per condition: the number of units and submissions, and the share of units with C = 1, L = 1 (among applicable units), E = 1, S = 1, W = 1 and I = 1. For an accepted code, the share is computed from the codes of the language model on all 378 units. For a rejected code, the share is computed from the student's codes on the control units only, about ten per condition, and the codes of the language model are not used. The share of fully traceable units (C = 1, E = 1, S = 1 and L = 1 where L applies) is computed in the same way: from the codes of the language model if C, E, S and L are all accepted, and otherwise from the control units only. W and I are not part of full traceability. W is descriptive, and the system prompt does not state the requirement of I (Section 4.4). Per code, the agreement between the student and the language model on the control units is reported as the number of disagreements, the upper bound of the error rate, the percentage agreement and Cohen's Kappa, together with the cross-table of the two codings and the number of control units on which the student coded 1. If the control holds no unit with the student's code 1, or none with code 0, the text states that the detection of that value is not checked. Per code and condition, the number of control units and of disagreements is reported descriptively. Per code, the agreement between the two runs of the language model is reported on all units as percentage agreement and Cohen's Kappa. The shares are descriptive. No interval and no test is computed for them, because the sample holds one submission per rubric. The entry of 2026-10-28 on intervals concerns ICC, QWK, MAE and Cohen's Kappa against the expert and does not apply to these shares. The check of rare values is reported per code as the number of rare values of the language model, inside and outside the control, together with the number that the student confirms, and as the number of rare values that the student assigns on the filler units. It does not change the shares or the acceptance of a code.

## 8. Known limitations

- A single human coder. The control sample checks the agreement of the language model with this coder, not with an independent reference, and the stability of the human coding is not checked.
- One model. Explainability is reported for Qwen3.8-27B only, while agreement and reliability are reported for all three models.
- A language model codes the rationales of a language model. Its codes are used only for the codes that pass the control.
- The control units come from eleven submissions and are not fully independent, so the upper bound of the error rate holds only approximately. It holds for all units together and not for each condition.
- The provider does not honour the seed of GLM-5.2, so a repeated coding run may give different codes.
- One submission per rubric. The results describe the sample and do not support inference to the corpus.
- The blinding is partial. A joined multi-agent rationale can be recognised by its several parts, and the style of an architecture may be recognisable.
- A joined multi-agent rationale holds up to three rationales and can meet C and E more easily than a single rationale.
- E records that a reference is made, not that it is correct. Whether referenced content exists in the essay is not checked.

## Changes

**2026-11-15 — Clarifications of the procedure, recorded before the sample was drawn and before any rationale of `results/main_v2` was inspected.** The scheme names the seeds but not the exact sequence of the draws. Four points are fixed, and no unit had been coded, so no unit is coded again.

1. Section 5, point 2: one generator with seed 42 first draws the submission of each of the eleven combinations in their sorted order and then, in the same order, the repetition of each drawn submission. Both draws use `Generator.integers` on the sorted list. Rejected: drawing submission and repetition alternately. The wording "then" describes the first sequence.
2. Section 6, point 1: the units are sorted by condition, submission and criterion and then permuted by a second generator with seed 42. The unit identifier is the position in the permuted sheet (`U0001` to `U0924`). An identifier derived from the position carries no information about the condition.
3. Section 6, point 3: the 93 units are drawn with `Generator.choice` without replacement (seed 43) from the units sorted by identifier. They receive new identifiers (`R001` to `R093`), and a second key file links them to the first identifiers, so that the first codes cannot be looked up while coding again.
4. The sheets are Excel files (`coding_sheet.xlsx`, `coding_sheet_recode.xlsx`) below `results/main_v2/coding/`, which is not versioned, because rationales quote the submissions. The key file also holds the submission, which the sheet does not show.

Reason: different readings of the scheme would yield different samples, so the sequence is fixed before the first draw. Implemented in `metrics/rationale_coding.py` (open item 299).

**2026-11-18 — Coding by a language model with a control sample, code I added, definition of W narrowed, scope restricted to Qwen3.8-27B. Recorded before any unit was coded and before any rationale was read.** Decision log entry of 2026-11-18, which also states the reasons and the rejected alternatives. Five points change.

1. Sections 5 and 6: only the 378 units of Qwen3.8-27B are coded. The eleven submissions and repetitions drawn on 2026-11-15 are kept. The sheet of 924 units is not used.
2. Section 6: GLM-5.2 codes every unit. The student codes a control sample of one unit per cell of condition and submission, topped up to 22 units with level descriptors, before opening any code of the language model. A code is accepted if the control shows at most one disagreement. The repeated coding after three days is dropped.
3. Section 3: the code I is added, with a ninth anchor example and I = 1 for the earlier examples.
4. Section 3: W counts only rationales that are visibly still deciding between scores. A rationale that names a higher level or the maximum only to explain why it was not reached receives W = 0, and an eighth anchor example shows this case. Such an explanation justifies the awarded score and is common grading practice. Counting it would mix it with the deliberation that open item 35 asks about. Rejected: keeping the earlier definition, which counts every mention of another score and follows the literal wording of the system prompt. W is therefore a lower bound of the departures from the literal instruction, which Section 6.3 states.
5. Sections 7 and 8: the reported figures and the limitations are adapted.

No unit had been coded, so no unit is coded again.

**2026-11-19 — Acceptance rule restated, cross-table, disagreements per condition and a second coding run. Recorded before the control sample was drawn and before any rationale was read.** Decision log entry of 2026-11-19. A code is accepted if the exact one-sided 95 % upper bound of its error rate is at most 10 %, and for L at most 20 %. The earlier rule of at most one disagreement is replaced, because its justification does not hold for a control of about 60 units. The evaluation adds the cross-table per code, the disagreements per condition and the agreement between two runs of the language model. No unit had been coded, so no unit is coded again.

**2026-11-19 — Definition of C clarified for criteria whose name states a requirement. Recorded after the coding page had been opened and before any unit was coded by the student or by the language model.** In 40 of the 91 criteria the description equals the name, and in 31 the description repeats the name and adds text, which in several criteria is only the text of the levels (for example C04 of 26FS Information Security Data Classification). Under the earlier wording, a rationale that applied a requirement stated in such a name received C = 0, because only content "beyond the name" counted, while naming a criterion whose description equals its name received C = 1. The code therefore depended on how a rubric divides a requirement between name and description, not on the traceability to the criterion that Section 4.2 of the thesis defines. The definition, the rules for 1 and 0 and the boundary of C are restated, and a tenth anchor example is added. Rejected: keeping the wording, and applying the clarified reading without recording it, because the language model receives Sections 3 and 4 verbatim. Decision log entry of 2026-11-19 ("Definition of code C … clarified"). No unit had been coded, so no unit is coded again.

**2026-11-22 — Check of rare values added. Recorded after the evaluation of the control and the shares had been viewed and before any unit of the check was coded.** The control held no unit with the student's code C = 0, S = 0 or W = 1, so it does not show whether the language model detects these values, and the differences between the conditions in S and W rest on 4 and 5 units. Section 6, point 7, and Section 7 add a check of the 11 units with a rare value of the language model, 8 of them outside the control, mixed with 8 filler units. Decision log entry of 2026-11-22. No code assigned so far changes.

**2026-12-11 — Erratum in the boundary of code E. Recorded after all units had been coded.** In Section 3, the boundary of code E refers to "Section 5 of this file" for the statement that the referenced content is not checked. That statement is in Section 8. Sections 3 and 4 stay unchanged, because they are the system prompt that GLM-5.2 received and Appendix C reproduces them verbatim. The erratum changes no rule, so no unit is coded again (open item 361).
