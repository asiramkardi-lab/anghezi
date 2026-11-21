# Response to Reviewers Template

## General Guidelines

1. **Be respectful and professional** - Even if reviewers misunderstood your work
2. **Address every point** - Number each comment and respond systematically
3. **Show changes clearly** - Quote the revised text with page/line numbers
4. **Acknowledge valid criticisms** - Don't be defensive; show you've learned
5. **Push back when needed** - With evidence and citations, not opinions
6. **Keep it concise** - Be thorough but don't ramble

## Template Structure

```
RESPONSE TO REVIEWERS

Manuscript: Future-KL: Measuring True Token Importance and Evaluating KV Cache Eviction Methods via Causal Ablation
Authors: Ali Rahnema
Journal/Conference: [Venue Name]
Submission ID: [ID Number]

Dear Editors and Reviewers,

Thank you for the opportunity to revise our manuscript. We appreciate the thoughtful feedback and constructive suggestions. Below we provide point-by-point responses to all comments.

Changes in the revised manuscript are highlighted in [color/track changes]. Page and line numbers refer to the revised manuscript.

We believe these revisions have significantly strengthened the paper.

Sincerely,
Ali Rahnema
[Date]

=============================================================================
REVIEWER 1
=============================================================================

Summary:
[2-3 sentences summarizing reviewer's main points - shows you understood]

General Comments:
[Thank them for positive feedback, acknowledge main concerns]

Specific Comments:

Comment 1.1: [Quote reviewer's comment exactly]

Response:
[Your response - be specific, cite evidence, reference changes]

We agree with the reviewer that [acknowledge valid point]. We have revised Section X.X (page Y, lines Z-W) to clarify:

"[Quote revised text from manuscript]"

Additionally, we have [action taken: added experiment, citation, analysis].

---

Comment 1.2: [Next comment]

Response:
[Your response]

We respectfully disagree with this point because [provide evidence]. As shown in Figure X and Table Y, our results indicate [explain]. However, we acknowledge [concession if appropriate] and have added clarification on page Z:

"[Quote revised text]"

[Continue for all comments...]

=============================================================================
REVIEWER 2
=============================================================================

[Same structure as Reviewer 1]

=============================================================================
REVIEWER 3
=============================================================================

[Same structure as Reviewer 3]

=============================================================================
EDITOR COMMENTS
=============================================================================

[Address any editorial requirements]

=============================================================================
SUMMARY OF MAJOR CHANGES
=============================================================================

1. Added new experiment: [describe]
2. Expanded discussion of limitations: Section X.X
3. Clarified methodology: Section X.X, Figure X
4. Added comparison to [method]: Table X
5. Improved presentation: New Figure X, revised Figure Y
6. Additional references: [cite 5-10 key papers]

=============================================================================
```

## Example Responses to Common Criticisms

### Criticism: "Limited model coverage (only 4 models)"

```
Comment 2.3: The evaluation only includes 4 models, limiting generalizability.

Response:
We appreciate this concern about model coverage. We agree that expanding to more models would strengthen external validity.

We have revised Section 8.2 (Threats to Validity, page 15, lines 420-435) to explicitly acknowledge this limitation:

"All experiments used standard transformer architectures with 3-8B parameters. Whether findings generalize to larger models (70B+), different architectures (Mamba, RWKV, hybrid models), or models with different training objectives remains unknown. This is an important direction for future work."

We also added this to Section 9 (Future Work, page 18, lines 512-515):

"Extended surrogate studies across more models (including 70B+ scale), alternative architectures (Mamba, RWKV), and diverse domains to test generalization of position dominance."

While we cannot add larger models within the revision timeframe (computational cost: ~500 GPU-hours per 70B model), we commit to releasing our evaluation framework to enable community-wide benchmarking across diverse models.
```

### Criticism: "Oracle validity not fully established"

```
Comment 1.5: The oracle's validity is questionable since it fails to meet pre-registered thresholds on 2 of 3 models.

Response:
This is a valid and important concern. We have substantially revised our claims to reflect this limitation.

Changes made:

1. Abstract (page 1, lines 25-28): Changed from "validated oracle" to "oracle shows promise but requires further validation"

2. Section 6.3 (page 12, lines 340-355): Added new subsection "Oracle Validity Against Downstream Quality" with full statistical analysis:

"The pre-registered criterion required both Spearman < -0.3 AND Kendall τ > 0.2. Only gemma-3-4b-pt partially met this (Kendall passed, Spearman failed). We conclude: criterion not established."

3. Section 8 (Discussion, page 16, lines 455-460): Added to Limitations:

"Oracle validity not fully established. Alignment with oracle predicted downstream damage in expected direction but below pre-registered thresholds. Further validation is needed before Future-KL can serve as a definitive benchmark."

4. Section 9 (Conclusion, page 19, lines 545-548): Revised conclusion:

"The oracle is not the final answer—it is a measurement tool, a compass pointing toward what matters. [...] The challenge for the community is to build methods that follow that compass."

We believe these revisions appropriately temper our claims while maintaining the value of our contributions.
```

### Criticism: "Position confounding not adequately addressed"

```
Comment 3.1: The high correlation between position and importance (ρ = 0.947) suggests the oracle primarily measures position, not content importance.

Response:
We agree this is a critical limitation and have strengthened our discussion of this issue.

New analyses added:

1. Partial correlation analysis (Section 7.3, page 14, Table 4):
   - Raw attention-importance correlation: ρ = -0.666
   - Partial correlation (position controlled): ρ = +0.036
   - This shows position explains virtually all of attention's apparent signal

2. Content share quantification (Section 7.1, page 13, Figure 2):
   - R² for position: 0.891 [0.855, 0.923]
   - Content share: 0.109 [0.077, 0.145]
   - Verdict: "mixed" (confidence interval spans 0.90 threshold)

3. New discussion paragraph (Section 8.3, page 17, lines 478-485):

"The position-importance entanglement raises a fundamental question: is there a meaningful notion of 'content importance' independent of position? Or is position an intrinsic part of how transformers assign importance? Future work should explore position-stratified importance measures or counterfactual position interventions."

We have also revised the title of Section 7 from "Token Position and Cheap Surrogate" to "Position Dominance and the Question of Content Importance" to better reflect this key issue.
```

### Criticism: "No practical method proposed"

```
Comment 2.7: The paper criticizes existing methods but doesn't propose a new eviction method.

Response:
We respectfully clarify our contribution's nature: Future-KL is a measurement instrument (oracle), not a competing eviction method.

This distinction is now explicit in multiple locations:

1. Abstract (page 1, lines 18-20):
"We use this measure not as a competing eviction method but as an oracle that judges others."

2. Introduction (Section 1, page 2, lines 65-68):
"The output of this work is an oracle, not a competing method."

3. Section 3.1 (Design Principles, page 6, lines 145-148):
"Future-KL's value lies in providing ground-truth measurements for evaluating other methods, not in direct deployment."

4. Section 9 (Future Work, page 19, lines 550-553):
"Oracle-guided method design: Use Future-KL as a design tool: analyze where existing methods fail and develop new approaches informed by oracle error patterns."

That said, our findings do suggest practical guidance:
- Simple recency rules (last_k) outperform most published methods
- Attention-based methods should be reconsidered given near-zero partial correlation
- Method selection should be model-specific (no universal winner)

We have added a new "Practical Recommendations" box (Section 8.4, page 18) summarizing these implications for practitioners.
```

## Tips for Difficult Situations

### When Reviewers Contradict Each Other

```
Comment 1.4 (Reviewer 1): "Add more experiments on long contexts."
Comment 3.2 (Reviewer 2): "The paper is already too long; condense."

Response:
We appreciate both reviewers' concerns about paper length and completeness.

To balance these:
- We moved detailed experimental results to Appendix A (12 pages of supplementary material)
- We condensed Related Work (Section 2) by 30% while adding 8 key citations
- We added a summary table of long-context results (Table 5) in the main text

This addresses Reviewer 1's request for long-context analysis while respecting Reviewer 2's concern about conciseness.
```

### When You Cannot Do Requested Experiments

```
Comment 2.5: "Evaluate on 70B+ models to test scalability."

Response:
We acknowledge the value of evaluating larger models. However, computational constraints prevent this within the revision timeframe.

Cost estimate:
- 70B model requires ~80GB GPU memory
- Our evaluation needs ~500 GPU-hours per model
- Total cost: ~$2,000 per model on cloud providers

What we CAN commit to:
1. Release our evaluation framework for community use
2. Provide detailed instructions for scaling to larger models
3. Partner with [lab/institution] for future large-model evaluation
4. Add explicit discussion of this limitation (Section 8.2)

We believe this enables the community to extend our work while being transparent about current constraints.
```

### When Reviewer Misunderstands Your Work

```
Comment 3.5: "The method is too expensive for practical use."

Response:
We thank the reviewer for this comment, which gives us an opportunity to clarify.

Future-KL is NOT intended as a deployable eviction method. It is a measurement instrument (oracle) for evaluating other methods, analogous to:
- Human evaluation in NLP (expensive but provides ground truth)
- Adversarial testing in security (expensive but reveals vulnerabilities)
- A/B testing in industry (expensive but measures real impact)

This distinction is now explicit in:
- Abstract (page 1, line 20)
- Introduction (Section 1.6, page 3, lines 95-98)
- Section 3.6 (Cost and Engineering, page 8, lines 210-215)
- Section 8.1 (Limitations, page 16, lines 445-448)

We apologize if this was unclear in the original submission and have revised accordingly.
```

## Final Checklist

- [ ] Every comment addressed
- [ ] All changes referenced with page/line numbers
- [ ] Revised text quoted
- [ ] Respectful tone throughout
- [ ] Evidence provided for disagreements
- [ ] New experiments/analyses highlighted
- [ ] Additional citations included
- [ ] Summary of major changes provided
- [ ] Response within page limits
- [ ] Proofread for typos and clarity
- [ ] Co-authors reviewed and approved

## Timeline

| Task | Deadline |
|------|----------|
| Read all reviews carefully | Day 1 |
| Outline responses | Day 2-3 |
| Conduct new experiments (if needed) | Day 4-10 |
| Revise manuscript | Day 11-15 |
| Write response letter | Day 16-18 |
| Co-author review | Day 19-20 |
| Final polish and submit | Day 21 |

Good luck!
