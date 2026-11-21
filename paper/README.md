# Future-KL Paper - LaTeX Source

This directory contains the LaTeX source files for the journal paper based on the Future-KL dissertation.

## Quick Start

**⚠️ Prerequisites**: LaTeX distribution required. See [`INSTALLATION.md`](INSTALLATION.md) for setup instructions.

**No LaTeX installed?** Use Overleaf (online, free):
1. Upload files to https://www.overleaf.com
2. Set compiler to pdfLaTeX
3. Click "Recompile"

```bash
# Build the paper
./build.sh

# Or manually
latexmk -pdf main.tex

# Clean build artifacts
./build.sh clean
```

## Files

- `main.tex` - Main paper content
- `references.bib` - Bibliography database
- `README.md` - This file

## Compilation

To compile the paper, you need a LaTeX distribution (TeX Live, MiKTeX, or MacTeX).

### Quick Build

```bash
pdflatex main.tex
bibtex main.aux
pdflatex main.tex
pdflatex main.tex
```

### Using latexmk (Recommended)

```bash
latexmk -pdf main.tex
```

This will automatically run all necessary passes and produce `main.pdf`.

## Paper Structure

1. **Abstract** - Summary of contributions and findings
2. **Introduction** - Motivation, research questions, contributions
3. **Background and Related Work** - Transformers, KV cache, eviction methods, attention critique
4. **Method** - Future-KL definition, algorithm, intervention types, methodological rules
5. **Experimental Setup** - Models, data, 30 experiments, infrastructure
6. **Measure Validity** - Sanity checks, stability, cross-model consistency
7. **Evaluation of 25 Methods** - Main results with Spearman, Jaccard, ΔNLL metrics
8. **Token Position and Surrogate** - Position dominance, learned surrogate performance
9. **Discussion** - Advantages, limitations, threats to validity
10. **Conclusion and Future Work** - Summary and next steps

## Key Findings

- No published method approached the oracle ranking (best Spearman: 0.652)
- Six methods had nearly inverse rankings (−0.519 to −0.670)
- Simple recency rule (last_k) outperformed 19 of 20 published methods
- Token position explains ≈89% of oracle ranking variance in short horizons
- Accumulated attention carries almost no signal beyond position effects (+0.036)

## Documentation

Additional documentation files:
- `PAPER_GUIDE.md` - Comprehensive submission guide (Persian)
- `COVER_LETTER.md` - Cover letter templates for conferences and journals
- `RESPONSE_TO_REVIEWERS.md` - Guide for responding to reviewer comments
- `SUBMISSION_CHECKLIST.md` - Pre-submission verification checklist
- `journal_configs.tex` - Templates for 7 major venues (NeurIPS, ICML, ICLR, ACL, JAIR, Elsevier, Springer)

## Build Instructions

### Prerequisites

- TeX Live 2023+ or MiKTeX
- latexmk
- Python 3.10+ (for figure generation)

### Building the Paper

```bash
# Navigate to paper directory
cd /home/arahnema/sources/dr/futurekl/paper

# Build PDF
./build.sh

# Or use latexmk directly
latexmk -pdf main.tex

# Clean build artifacts
./build.sh clean
```

## Submission Workflow

1. **Select Venue**: Review `PAPER_GUIDE.md` for recommendations
2. **Apply Template**: Copy venue section from `journal_configs.tex` to `main.tex`
3. **Complete Author Info**: Edit author block in `main.tex`
4. **Prepare Supplementary**: Code, data, appendix
5. **Write Cover Letter**: Use `COVER_LETTER.md` template
6. **Final Verification**: Run through `SUBMISSION_CHECKLIST.md`
7. **Submit**: Upload to conference/journal system

## Timeline

| Milestone | Target Date |
|-----------|-------------|
| Manuscript complete | 2026-12-05 |
| Internal review | 2026-12-06 to 2026-12-15 |
| Final revisions | 2026-12-16 to 2026-12-25 |
| **Submission deadline** | **2027-05-15** (NeurIPS) |
| Notification | 2027-09-15 |
| Camera-ready | 2027-10-15 |
| Conference | 2027-12-05 to 2027-12-12 |

## Reproducibility

### Experimental Setup
- **GPU**: NVIDIA RTX 4090 (24GB)
- **Dates**: 2026-11-20 to 2026-11-21
- **Software**:
  - transformers 5.20.2
  - torch 2.14.1+cu130
  - Python 3.13.5
  - CUDA 13.0

### Data Availability
- **Code**: Will be released upon publication
- **Results**: `/home/arahnema/sources/dr/futurekl/results/`
- **Experiments**: 30 experiment configs in `experiments/`
- **Models**: gemma-3-4b-pt/it, Qwen2.5-3B-Instruct, Hermes-3-Llama-3.1-8B

## Contact

- **Corresponding author**: Ali Rahnema
- **Email**: [email@university.edu]
- **Affiliation**: [University/Institution]

## License

This manuscript is © 2026 Ali Rahnema. All rights reserved.

Code and data will be released under open licenses upon publication.

---

**Last updated**: 2026-12-07
- Accumulated attention carries almost no signal beyond position effects (+0.036)

## Target Venues

Suitable for Q1 venues such as:
- NeurIPS (Neural Information Processing Systems)
- ICML (International Conference on Machine Learning)
- ICLR (International Conference on Learning Representations)
- ACL (Association for Computational Linguistics)
- EMNLP (Empirical Methods in Natural Language Processing)

## Notes

- All numerical results are from actual GPU executions (2026-11-20/21, RTX 4090)
- 30 experiments across 4 models: gemma-3-4b-pt, gemma-3-4b-it, Qwen2.5-3B-Instruct, Hermes-3-Llama-3.1-8B
- Bit-for-bit reproduction verified for transformers 5.20.2, torch 2.14.1+cu130
- Pre-registration thresholds and verdicts explicitly stated

## TODO Before Submission

- [ ] Complete author affiliations and contact information
- [ ] Add acknowledgments section
- [ ] Verify all citations against original papers
- [ ] Add figures (fig_x2.png, fig_surrogate.png from experiments_full/)
- [ ] Format according to specific venue requirements
- [ ] Conduct systematic literature review to confirm novelty claims
- [ ] Add appendix with additional tables and robustness checks
- [ ] Include confidence intervals for all main results
- [ ] Prepare supplementary material (code, data, full results)
