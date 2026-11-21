# Installation Guide for Future-KL Paper

This guide explains how to set up your system to compile the Future-KL paper.

## System Requirements

- **Operating System**: Linux, macOS, or Windows
- **Disk Space**: ~200MB for LaTeX distribution
- **Memory**: 2GB RAM minimum
- **Python**: 3.10+ (for figure generation, optional)

## Option 1: Install TeX Live (Recommended for Linux)

### Ubuntu/Debian

```bash
# Install basic TeX Live (smaller, faster)
sudo apt update
sudo apt install texlive-latex-base texlive-latex-extra texlive-fonts-recommended latexmk

# Install full TeX Live (recommended, includes everything)
sudo apt install texlive-full

# Install Persian support (for persian_abstract.tex)
sudo apt install texlive-lang-other
```

### Fedora/RHEL

```bash
sudo dnf install texlive texlive-latex texlive-xetex latexmk
```

### Arch Linux

```bash
sudo pacman -S texlive-most texlive-lang texlive-latexextra latexmk
```

## Option 2: Install MiKTeX (Windows/macOS)

1. Download from: https://miktex.org/download
2. Run installer
3. Select "Install missing packages on-the-fly" (recommended)
4. Restart computer after installation

## Option 3: Install MacTeX (macOS)

```bash
# Using Homebrew
brew install --cask mactex-no-gui

# Or download from: https://tug.org/mactex/
```

## Option 4: Use Overleaf (Online, No Installation)

1. Go to https://www.overleaf.com
2. Create free account
3. Upload project files:
   - `main.tex`
   - `references.bib`
   - `fig_x2.png`
   - `fig_surrogate.png`
4. Set compiler to **pdfLaTeX**
5. Click "Recompile"

**Advantages:**
- No installation required
- Real-time collaboration
- Automatic saving
- Built-in templates

**Disadvantages:**
- Requires internet
- Free tier has compile time limits
- Files stored on their servers

## Option 5: Docker (Advanced)

```bash
# Pull LaTeX Docker image
docker pull texlive/texlive:latest

# Compile paper
docker run --rm -v $(pwd):/work -w /work texlive/texlive:latest latexmk -pdf main.tex
```

## Verify Installation

After installation, verify:

```bash
# Check pdflatex
pdflatex --version

# Check latexmk
latexmk --version

# Check bibtex
bibtex --version
```

Expected output should show version numbers.

## Build the Paper

Once LaTeX is installed:

```bash
cd /home/arahnema/sources/dr/futurekl/paper

# Method 1: Using build script (recommended)
./build.sh

# Method 2: Using latexmk
latexmk -pdf main.tex

# Method 3: Manual compilation
pdflatex main.tex
bibtex main.aux
pdflatex main.tex
pdflatex main.tex
```

## Troubleshooting

### Error: "Command not found"

**Problem**: LaTeX not in PATH

**Solution**: 
```bash
# Add to ~/.bashrc or ~/.zshrc
export PATH=/usr/bin:$PATH

# Or for TeX Live manual installation
export PATH=/usr/local/texlive/2026/bin/x86_64-linux:$PATH
```

### Error: "File not found"

**Problem**: Missing LaTeX packages

**Solution**:
```bash
# Ubuntu/Debian
sudo apt install texlive-latex-extra

# Or use tlmgr (TeX Live Manager)
tlmgr install [package-name]
```

### Error: "Font encoding T1 not found"

**Solution**:
```bash
sudo apt install texlive-fonts-recommended
```

### Error: "BibTeX: I found no \citation commands"

**Solution**: Run compilation sequence correctly:
```bash
pdflatex main.tex
bibtex main.aux
pdflatex main.tex
pdflatex main.tex
```

### Error: "Package xkeyval Error"

**Solution**: Update packages:
```bash
sudo tlmgr update --all
```

### Error with Persian Abstract

**Problem**: Missing XeTeX or Persian packages

**Solution**:
```bash
# Install XeTeX
sudo apt install texlive-xetex

# Install Persian support
sudo apt install texlive-lang-other
```

Then compile persian_abstract.tex with:
```bash
xelatex persian_abstract.tex
```

## Package Dependencies

The paper requires these LaTeX packages (usually included in full distributions):

- `amsmath` - Mathematical symbols
- `amssymb` - Additional symbols
- `amsfonts` - Math fonts
- `booktabs` - Professional tables
- `graphicx` - Figure inclusion
- `hyperref` - Hyperlinks
- `cleveref` - Smart references
- `algorithm` - Algorithm floats
- `algorithmic` - Algorithm formatting
- `multirow` - Table multi-row cells
- `siunitx` - SI units
- `xcolor` - Colors

For Persian abstract:
- `xepersian` - Persian typesetting (requires XeTeX)

## Python Dependencies (Optional)

For regenerating figures:

```bash
cd /home/arahnema/sources/dr/futurekl
pip install matplotlib seaborn pandas numpy
```

## Disk Space Optimization

If disk space is limited:

```bash
# Install only essential packages (Ubuntu/Debian)
sudo apt install \
  texlive-latex-base \
  texlive-latex-extra \
  texlive-fonts-recommended \
  latexmk \
  bibtex

# Size: ~500MB vs ~5GB for texlive-full
```

## Performance Tips

1. **Use latexmk**: Automatically determines required compilation passes
2. **Enable draft mode**: Skip figure rendering during editing
   ```latex
   \usepackage[draft]{graphicx}
   ```
3. **Clean intermediates**: Remove after successful build
   ```bash
   latexmk -C
   ```

## Next Steps

1. Install LaTeX distribution (see options above)
2. Verify installation with `pdflatex --version`
3. Navigate to paper directory
4. Run `./build.sh`
5. Open `main.pdf` to verify

## Support

If you encounter issues:

1. Check compilation log: `main.log`
2. Search TeX StackExchange: https://tex.stackexchange.com/
3. Consult package documentation: `texdoc [package-name]`
4. Ask for help in LaTeX community forums

## Resources

- **TeX Live**: https://tug.org/texlive/
- **MiKTeX**: https://miktex.org/
- **Overleaf**: https://www.overleaf.com/learn
- **LaTeX Wikibook**: https://en.wikibooks.org/wiki/LaTeX
- **Detexify**: https://detexify.kirelabs.org/ (draw symbols)

---

**Last updated**: 2026-11-21  
**Contact**: Ali Rahnema
