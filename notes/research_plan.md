# FrECI Adaptive Attribution

Research plan

**Question:** Can a lightweight decision model identify which proposed FrECI claims need a larger reasoning model, improving the cost–quality trade-off while preserving correct claims and source perspectives?

**Status:** These are research questions and proposed study designs. The repository contains an exploratory implementation; see the README for preliminary findings and unresolved validation needs.

## The idea in one paragraph

Freeze an existing extractor that proposes event relations and source/target assignments. Give a lightweight verifier the proposed structured claim and its evidence. It either retains an adequately supported assignment or routes a difficult case to a larger model for reconsideration. The larger model may confirm, correct, or explicitly leave the assignment unresolved. Keep an audit trail for every proposal. The scientific question is whether selective escalation protects complete-claim quality at lower total cost, and whether Laya adds value beyond simpler routing policies.

## How this differs from evidence sufficiency

This project primarily asks **which model should process a proposed claim?** Hold the candidate set and available context fixed in the main comparison to isolate routing. The sibling [Adaptive Evidence Sufficiency](https://github.com/trace-ai-lab/adaptive-evidence-sufficiency) project asks **what additional evidence is needed before answering?** It changes context and permits unresolved answers. A joint model-and-context controller is a possible later extension, after the two effects have been evaluated separately.


## Concrete workflow

1. **Freeze the task and inputs.** Select a verified data snapshot, one extractor checkpoint/prompt, and an explicit schema mapping. Save the complete unfiltered proposals, evidence spans, candidate sources/targets, and failures. Define the distinction between the speaker/issuer, a target-relative source category, and the responsibility target.
2. **Build two evaluation tracks.** In an oracle-candidate diagnostic, supply gold event/mention coverage to isolate binding decisions. In the primary track, use actual frozen predictions. Never present oracle-candidate results as end-to-end extraction performance. Measure missing-candidate errors separately.
3. **Ask narrow verification questions.** Does the passage support this source advancing this proposition? Is this target associated with that source's claim? Is a denial or hedge being lost? Use a decision schema of `supported`, `contradicted`, or `insufficient/uncertain`, plus a routing action. Validate the reliability of these judgments separately from whether a model can produce the required format.
4. **Route selectively.** Accept a supported assignment only under a development-set policy. Send uncertain or contradicted assignments to the same larger model used in the all-large baseline. Explicit contradiction may justify a final rejection, but merely being difficult must not silently delete a claim.
5. **Resolve with evidence.** The large model sees the same allowed evidence and candidate coverage as the other arms in the primary experiment. It returns a complete structured claim, a correction, or an unresolved status. Keep proposed and final values separately. Any schema validation or repair procedure must be identical across arms and included in cost.
6. **Evaluate all original cases.** Include abstentions, rejected proposals, parse failures, and missed gold claims in the appropriate denominators. Report conditional accuracy alongside end-to-end precision and recall.

Suggested per-case log fields: `case_id`, `topic_group_id`, `article_id`, `document_id`, `data_version`, `language`, `claim_id`, `target_ids`, `candidate_origin`, `evidence_ids`, `extractor_prediction`, `verifier_decisions`, `route`, `final_prediction`, `unresolved_reason`, `model_revision`, `prompt_revision`, `tokens`, `elapsed_ms`, and `estimated_cost`. Gold labels belong in the evaluation store, not inference inputs.

## Start with a small feasibility pilot

**Proposed scope:** 60–100 claim cases across roughly 8–12 independent topic groups, subject to available data and annotator time. This is a feasibility study, not a basis for strong multilingual or publication-level performance claims.

1. Inspect ten cases and their current schema by hand. Confirm that Laya and the comparison models can accept the proposed inputs and produce usable decisions. Record limitations and failures; do not begin with fine-tuning.
2. Sample natural extractor outputs, including correct claims and errors. Add a separately identified challenge slice covering multiple speakers, denial, hedging, ambiguous pronouns, competing explanations, and missing candidate entities. Do not mix challenge-set rates with natural error prevalence.
3. Have two annotators independently check pilot labels before seeing model decisions. For multilingual items, use qualified bilingual readers. Resolve disagreements with documented adjudication and retain valid ambiguity. Explicitly assess source/target binding rather than assuming the existing annotations settle every new verification question.
4. Allocate whole topic groups to development and held-out pilot evaluation. Use development data for thresholds and schema changes. If there are too few groups, report exploratory results and reserve new groups for later confirmation.
5. Run the matched baselines below on the same cases. Fit a learned router only on training/development groups, never on held-out outcomes. If the pilot is too small to train one meaningfully, report that limitation and retain simple baselines first.
6. Review every changed claim: was an attribution error repaired, a correct claim damaged, or a difficult perspective removed? End with a go/no-go memo and a list of the next labels or pipeline repairs needed.

## Baselines and initial experiments

All main arms share the frozen upstream extractor, actual candidate sets, allowed context, label schema, and evaluation. Include upstream extraction cost in totals; also report incremental attribution cost so savings are interpretable.

| System | Experimental role |
| --- | --- |
| Frozen extractor alone | Establish the quality and cost before verification |
| Large model everywhere | Reconsider every proposal using the same larger model employed after escalation |
| Laya everywhere | Use Laya for all constrained attribution decisions over the shared candidates; do not imply that it can independently extract arbitrary full claims |
| Laya router + large model | Retain supported proposals and selectively escalate others |
| Conventional classifier router + large model | Predict likely attribution error or benefit from escalation using a conventional classifier; compare a simple classifier and an available encoder when feasible |
| Confidence-triggered routing | Use available extractor confidence or a validated decision-score/margin threshold; record unavailable scores rather than fabricating confidence |
| Random routing at matched escalation | Test whether a learned policy allocates expensive calls better than chance |

Suggested first experiments:

- **Binding diagnostic:** Compare oracle candidates against actual predictions, separately for source and target errors.
- **Routing sweep:** Compare quality at common escalation budgets, and cost at comparable quality. Select thresholds on development data and lock them before held-out evaluation.
- **Escalation usefulness:** Measure how often the larger model repairs an error, changes a correct answer into an error, or remains unable to resolve it. Difficulty alone does not guarantee benefit from a larger model.
- **Controlled evidence stress tests:** Remove a source sentence or denial, replace a name with a pronoun, or introduce a competing account. Human-check each modified example and its label. Keep every original and derivative in one split; report synthetic results separately.
- **Retention audit:** Compare correct-claim retention and error distributions across languages, source categories, framing categories, and phenomena. Use supported subgroup sizes and state when counts are too small.

## Metrics and evaluation rules

| Measure | Definition or reporting rule |
| --- | --- |
| Complete-claim precision, recall, F1 | Match complete structured claims one-to-one under a frozen R1/R3 schema, including directed events, required source/issuer information, certainty, and the target/source/framing assignments. Document exact and any relaxed matching separately. Unmatched gold claims remain false negatives. |
| Source and target attribution | Report source accuracy and target accuracy on a predefined comparable set, plus coverage. Add target-set F1 where multiple targets are valid. Conditional accuracy alone cannot substitute for complete-claim F1. |
| Correct-claim retention | Fraction of initially correct extractor claims whose correct equivalent remains in final outputs. Also report total proposal retention and explicit abstention/rejection rates. |
| Escalation rate | Cases sent to the larger model divided by all routed cases; count repeated calls separately. |
| Cost | Total measured compute/API usage and incremental verification cost, including router, retries, and large-model calls. Record model versions, hardware, and price date when costs are calculated. |
| Latency | End-to-end and per-stage median and p95 on the same hardware/batch conditions; separate warm and cold runs. |
| Subgroup errors | Complete-claim and binding errors, retention, escalation, and denominators by language, source category, framing category, and difficulty phenomenon. |
| Calibration and risk | Reliability of routing scores and error rate among retained claims at different coverage levels; scores are not probabilities until validated. |

Use paired comparisons and uncertainty intervals grouped by topic or article family, not independent resampling of correlated claims. A small pilot will have wide uncertainty. Predefine an acceptable quality margin and resource budget before the larger confirmatory evaluation; do not choose a favorable margin after seeing test results.

## Splits and leakage controls

Keep each topic, article family, R1/R3 pair, original/translation pair, segment alignment, and synthetic derivative together. Start with topic grouping and merge groups linked by shared articles or versions. Verify the split manifest against the pair/alignment files; shared topic IDs alone may not catch every relationship. No candidate derived from held-out gold labels may enter the actual-prediction track. Router training labels based on large-model improvements must also come only from training/development cases.

## Limitations and decision gates

- A router cannot recover a relation or entity absent from the candidate set in the controlled experiment. A later discovery/re-extraction arm must be reported separately.
- The larger model can be wrong; escalation is not a correctness label. Annotators must be independent of both model outputs.
- Existing FrECI fields do not automatically supply hedge, denial, or evidence-cue spans. Add those labels only if the experiment needs them.
- Dataset documentation reports validation, but independent judgments for this pilot remain outstanding. Older modeling code may implement a different representation and metric.
- The tested Laya configuration has not established a quality or cost advantage. Check schema fit, language coverage, context length, calibration, and total runtime before expanding the study.
- Continue if the pilot shows a credible quality–cost trade-off or reveals a useful routing failure pattern. If a conventional classifier performs as well, use it and report the result. If gains come mainly from dropping correct claims or underrepresented perspectives, revise the method.

## Sensible first steps

- [ ] Confirm the R1/R3 release and annotation status with the data owner; locate the binding diagnostic and frozen predictions.
- [ ] Write a short schema mapping and metric specification, especially for target-level source categories and multiple valid attributions.
- [ ] Create a provenance manifest and topic-group split; reference the existing data paths.
- [ ] Independently label the small pilot and lock the held-out groups.
- [ ] Run the extractor-only, all-large, Laya-only, and simple confidence baselines before training a router.
- [ ] Produce one comparison table, a quality–cost plot, and a categorized error review before expanding the project.
