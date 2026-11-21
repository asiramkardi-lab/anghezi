# Quick Start Checklist - Future-KL Paper Submission

**Goal**: Submit paper to ICLR 2027 (deadline: 2027-01-15) or NeurIPS 2027 (deadline: 2027-05-15)

---

## 🚀 IMMEDIATE ACTIONS (Do Today)

### 1. Install LaTeX OR Use Overleaf

**Option A: Install LaTeX (Linux)**
```bash
sudo apt update
sudo apt install texlive-full latexmk
```

**Option B: Use Overleaf (Online, No Installation)**
1. Go to https://www.overleaf.com
2. Create free account
3. Upload these files:
   - `main.tex`
   - `references.bib`
   - `fig_x2.png`
   - `fig_surrogate.png`
4. Set compiler to **pdfLaTeX**
5. Click "Recompile"

✅ **Done when**: You can compile LaTeX files

---

### 2. Complete Author Information

**File**: `main.tex` (lines 15-21)

**Replace this**:
```latex
\author{
    \textbf{Ali Rahnema}\thanks{Corresponding author}\\
    Department of Computer Science\\
    [University/Institution Name]\\
    [City, Country]\\
    \texttt{[your.email@university.edu]}\\
    \texttt{ORCID: [to be assigned]}
}
```

**With your actual information**:
```latex
\author{
    \textbf{Ali Rahnema}\thanks{Corresponding author}\\
    Department of Computer Science\\
    Sharif University of Technology\\
    Tehran, Iran\\
    \texttt{ali.rahnema@sharif.edu}\\
    \texttt{ORCID: 0000-0000-0000-0000}
}
```

✅ **Done when**: All placeholders replaced with actual info

---

### 3. Compile First PDF

**Command**:
```bash
cd /home/arahnema/sources/dr/futurekl/paper
./build.sh
```

**Or manually**:
```bash
latexmk -pdf main.tex
```

**Check**:
- ✅ PDF created successfully
- ✅ No compilation errors
- ✅ All 8 tables visible
- ✅ Both figures render correctly
- ✅ No "???" in references
- ✅ Page numbers correct

✅ **Done when**: `main.pdf` exists and looks correct

---

## 📋 SHORT-TERM (This Week)

### 4. Proofread PDF

**Check for**:
- [ ] Typos and grammar errors
- [ ] Figure quality (readable axis labels?)
- [ ] Table formatting (no overflow?)
- [ ] All citations resolve (no "???")
- [ ] Page breaks appropriate
- [ ] Equations numbered correctly
- [ ] References complete

**Time**: 30-60 minutes

✅ **Done when**: You're satisfied with quality

---

### 5. Select Target Venue

**Options**:

| Venue | Deadline | Acceptance Rate | Decision Time |
|-------|----------|-----------------|---------------|
| **ICLR 2027** | 2027-01-15 | ~25% | 4 months |
| NeurIPS 2027 | 2027-05-15 | ~20% | 4 months |
| ICML 2027 | 2027-01-20 | ~25% | 4 months |
| TACL | Rolling | ~30% | 3 months |
| JAIR | Rolling | ~35% | 5 months |

**Recommendation**: **ICLR 2027** (fast decision, high visibility)

✅ **Done when**: Venue selected

---

### 6. Apply Venue Template

**File**: `journal_configs.tex`

**Steps**:
1. Open `journal_configs.tex`
2. Find your venue section (e.g., lines 78-110 for ICLR)
3. Copy the template code
4. Replace lines 1-25 in `main.tex` with venue template
5. Recompile: `./build.sh`
6. Verify formatting matches venue requirements

✅ **Done when**: PDF uses correct venue template

---

### 7. Prepare Supplementary Materials

**Create GitHub Repository**:
```bash
# On GitHub, create repo: future-kl-evaluation
cd /home/arahnema/sources/dr/futurekl
git init
git add .
git commit -m "Initial release: Future-KL evaluation framework"
git remote add origin https://github.com/yourusername/future-kl-evaluation.git
git push -u origin main
```

**Repository Structure**:
```
future-kl-evaluation/
├── README.md              # Usage instructions
├── LICENSE                # MIT License
├── requirements.txt       # Python dependencies
├── src/                   # Source code
├── experiments/           # 30 experiment configs
├── results/               # All experimental results
├── analysis/              # Analysis scripts
└── paper/                 # Link to paper PDF
```

**README.md** should include:
- [ ] Brief description
- [ ] Installation instructions
- [ ] Usage examples
- [ ] Citation information
- [ ] Link to paper

✅ **Done when**: Repository public and documented

---

### 8. Write Cover Letter

**File**: Use `COVER_LETTER.md` as template

**Key Sections**:
1. Paper title and authors
2. Problem and contributions (3-4 bullet points)
3. Why appropriate for this venue
4. Originality statement
5. No conflicts of interest
6. Corresponding author contact

**Time**: 30 minutes

✅ **Done when**: Cover letter PDF created

---

## 🎯 FINAL STEPS (Next Week)

### 9. Final Verification

**Use**: `SUBMISSION_CHECKLIST.md`

**Critical Items**:
- [ ] Author info complete
- [ ] Venue template applied
- [ ] All references resolve
- [ ] Figures high-quality
- [ ] Within page limits
- [ ] Abstract within word limit
- [ ] Keywords provided (5-7)
- [ ] Acknowledgments included
- [ ] Ethics statement (if required)

✅ **Done when**: All checklist items verified

---

### 10. Submit!

**Steps**:
1. Create account on submission system (e.g., CMT, OpenReview)
2. Enter metadata:
   - Title
   - Authors and affiliations
   - Abstract
   - Keywords
   - Subject areas
3. Upload files:
   - Main PDF
   - Supplementary materials (if allowed)
   - Cover letter (if required)
4. Suggest reviewers (optional, 3-5 names)
5. Pay submission fee (if applicable)
6. **Submit!**
7. Save confirmation email

**Time**: 30-60 minutes

✅ **Done when**: Submission confirmation received

---

## 📅 TIMELINE

| Date | Task | Status |
|------|------|--------|
| **2026-11-21** | Install LaTeX, complete author info | ⏳ |
| **2026-11-22** | First PDF compilation | ⏳ |
| **2026-11-23 to 2026-11-25** | Proofreading | ⏳ |
| **2026-11-26** | Select venue | ⏳ |
| **2026-11-27** | Apply venue template | ⏳ |
| **2026-11-28 to 2026-12-01** | Prepare GitHub repo | ⏳ |
| **2026-12-02** | Write cover letter | ⏳ |
| **2026-12-03 to 2026-12-05** | Final verification | ⏳ |
| **2026-12-06** | **SUBMIT!** | ⏳ |

---

## 🆘 TROUBLESHOOTING

### LaTeX Installation Issues

**Problem**: "Command not found"  
**Solution**: See `INSTALLATION.md` for detailed instructions

### Compilation Errors

**Problem**: "File not found"  
**Solution**: Ensure all files in same directory:
```bash
ls -la main.tex references.bib fig_*.png
```

**Problem**: "Package not found"  
**Solution**: Install missing package:
```bash
sudo apt install texlive-[package-name]
```

### Figure Issues

**Problem**: Figures don't appear  
**Solution**: Check file paths in `main.tex` (lines 488, 630):
```latex
\includegraphics[width=\linewidth]{fig_x2.png}
```

### Reference Issues

**Problem**: "???" in PDF  
**Solution**: Run compilation sequence:
```bash
pdflatex main.tex
bibtex main.aux
pdflatex main.tex
pdflatex main.tex
```

---

## 📞 SUPPORT FILES

- **`INSTALLATION.md`** - LaTeX setup guide
- **`PAPER_GUIDE.md`** - Complete submission guide (Persian)
- **`COVER_LETTER.md`** - Cover letter templates
- **`RESPONSE_TO_REVIEWERS.md`** - How to respond to reviews
- **`SUBMISSION_CHECKLIST.md`** - Detailed 100+ item checklist
- **`STATUS_REPORT.md`** - Current project status
- **`journal_configs.tex`** - 7 venue templates

---

## ✅ SUCCESS CRITERIA

Your submission is complete when:

1. ✅ PDF compiled without errors
2. ✅ Author information complete
3. ✅ Venue template applied
4. ✅ All figures and tables visible
5. ✅ References all resolve
6. ✅ Cover letter written
7. ✅ Supplementary materials ready
8. ✅ Submission confirmation received

---

**Good luck with your submission! 🚀**

**Remember**: Most papers are rejected at least once. Don't be discouraged. Focus on clarity, honesty, and rigor. The rest will follow.

---

**Last updated**: 2026-11-21  
**Contact**: Ali Rahnema
