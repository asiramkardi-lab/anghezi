# Cover Letter Template for Future-KL Paper

## Template for Conference Submission (NeurIPS/ICML/ICLR)

```
[Date]

Program Committee
[Conference Name, e.g., NeurIPS 2027]

Dear Program Committee Members,

We are pleased to submit our manuscript entitled "Future-KL: Measuring True Token Importance and Evaluating KV Cache Eviction Methods via Causal Ablation" for consideration at [Conference Name].

KV cache eviction is a critical challenge for deploying large language models in resource-constrained environments. While twenty methods have been published in recent years, all rely on an untested assumption: that attention weights indicate token importance. This paper presents the first causal measure of token importance and uses it to systematically evaluate 25 eviction methods.

Our key contributions are:

1. **Future-KL Oracle**: A causally-grounded measure of token importance using KL divergence over full vocabulary distributions, with validated methodological rules.

2. **Systematic Evaluation**: The most comprehensive evaluation of KV cache eviction methods to date (25 methods, 4 models, 30 experiments), with reproducible infrastructure.

3. **Critical Findings**: 
   - No published method closely approximates the oracle (best Spearman: 0.652)
   - Six methods show nearly inverse rankings (−0.519 to −0.670)
   - A zero-computation recency rule outperforms 19 of 20 published methods
   - Token position explains ≈89% of oracle ranking variance
   - Attention carries negligible signal beyond position effects (+0.036)

4. **Open Science**: All code, experimental results, and analysis scripts will be made publicly available upon publication.

This work is appropriate for [Conference Name] because it addresses fundamental questions about transformer interpretability and efficiency, with implications for both theory (what does attention mean?) and practice (how should we manage KV cache?). Our findings challenge prevailing assumptions in the field and establish a new benchmark for future research.

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the submission and declare no conflicts of interest.

Thank you for considering our work. We look forward to your response.

Sincerely,

Ali Rahnema
[Title/Position]
[Department]
[University]
[Email]
[ORCID ID]

Corresponding Author:
Ali Rahnema
Email: [email@university.edu]
```

## Template for Journal Submission (TACL/JAIR/Elsevier)

```
[Date]

Editor-in-Chief
[Journal Name]

Dear Editor,

We wish to submit our manuscript entitled "Future-KL: Measuring True Token Importance and Evaluating KV Cache Eviction Methods via Causal Ablation" for consideration as a [Article Type: Research Article/Regular Paper] in [Journal Name].

Efficient KV cache management is essential for deploying large language models in production environments. Published eviction methods universally assume that attention weights indicate token importance, yet this assumption has never been directly tested. This paper introduces Future-KL, the first causal measure of token importance, and uses it to evaluate 25 eviction methods across four models.

Our findings have significant implications for the field:

- **Theoretical**: We demonstrate that attention patterns carry almost no information about causal importance beyond position effects, challenging the interpretability of attention-based methods.

- **Empirical**: No published method closely approximates the oracle ranking. A computation-free recency rule outperforms 19 of 20 published methods.

- **Methodological**: We provide a validated measurement instrument with reproducible infrastructure, enabling future research to benchmark new methods against causal ground truth.

- **Practical**: Our results suggest that simple recency-based strategies may be preferable to complex attention-based methods in many deployment scenarios.

This work aligns with [Journal Name]'s scope in [mention specific areas: machine learning, natural language processing, artificial intelligence]. We believe it will be of interest to your readership because it addresses a fundamental gap in our understanding of transformer behavior while providing practical guidance for system design.

We confirm that:
- This manuscript is original and has not been published previously
- It is not under consideration for publication elsewhere
- All authors have approved the submission
- There are no conflicts of interest to declare
- All experimental results are from actual GPU executions (RTX 4090, 2026-11-20/21)
- Code and data will be made publicly available upon publication

Suggested reviewers (optional):
1. [Name, Institution, Email] - Expert in transformer efficiency
2. [Name, Institution, Email] - Expert in interpretability
3. [Name, Institution, Email] - Expert in KV cache optimization

We may exclude the following reviewers due to conflicts of interest:
- [Name, Institution] - Recent co-authorship

Thank you for considering our work. We look forward to your response.

Sincerely,

Ali Rahnema
[Title/Position]
[Department]
[University]
[Email]
[ORCID ID]
[Google Scholar Profile]

Corresponding Author:
Ali Rahnema
[Full Contact Information]
```

## Key Points to Emphasize

### For Conferences:
- Novelty and impact
- Clear empirical contributions
- Reproducibility
- Fit with conference themes

### For Journals:
- Theoretical depth
- Methodological rigor
- Comprehensive evaluation
- Long-term implications

### For All Venues:
- **Honesty about limitations**: Position entanglement, oracle validity not fully established, limited model coverage
- **Clear positioning**: Oracle is a measurement tool, not a competing eviction method
- **Reproducibility**: All numbers from actual GPU runs, code will be available

## Ethics Statement (Include if required)

```
ETHICS STATEMENT

This work uses publicly available language models and datasets. No human subjects were involved in this research. All experiments were conducted on locally-hosted models using publicly accessible datasets (TriviaQA, GSM8K, MMLU-Pro, HotpotQA, UltraChat). No private or sensitive data was used.

All code, experimental configurations, and results will be made publicly available upon publication to ensure reproducibility and enable future research.

We acknowledge the computational resources provided by [institution/funding agency] and thank the open-source community for maintaining the tools that made this work possible.
```

## Author Statement (For journals requiring it)

```
AUTHOR CONTRIBUTION STATEMENT (CRediT Taxonomy)

Ali Rahnema:
- Conceptualization: Lead
- Methodology: Lead
- Software: Lead
- Formal Analysis: Lead
- Investigation: Lead
- Data Curation: Lead
- Writing - Original Draft: Lead
- Writing - Review & Editing: Lead
- Visualization: Lead
- Supervision: [Advisor Name]
- Funding Acquisition: [If applicable]

[Add co-authors with their specific contributions using CRediT taxonomy]
```

## Checklist Before Submission

- [ ] Cover letter customized for specific venue
- [ ] All author information completed
- [ ] Ethics statement included (if required)
- [ ] Suggested reviewers identified (optional)
- [ ] Conflicts of interest declared
- [ ] Author contributions specified
- [ ] Data availability statement included
- [ ] PDF generated and proofread
- [ ] Supplementary materials prepared (if applicable)
- [ ] Formatting matches venue requirements
- [ ] References formatted correctly
- [ ] All figures and tables numbered and referenced
- [ ] Abstract within word limit
- [ ] Keywords provided (5-7)
