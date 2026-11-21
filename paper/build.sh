#!/bin/bash
# Build script for Future-KL paper

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Building Future-KL Paper ==="
echo "Working directory: $SCRIPT_DIR"
echo ""

# Check if latexmk is available
if command -v latexmk &> /dev/null; then
    echo "Using latexmk..."
    latexmk -pdf -interaction=nonstopmode main.tex
    echo ""
    echo "✓ Build complete: main.pdf"
else
    echo "latexmk not found. Using manual build process..."
    echo ""
    
    # First pdflatex pass
    echo "Running pdflatex (1/3)..."
    pdflatex -interaction=nonstopmode main.tex
    
    # Bibtex
    echo "Running bibtex..."
    bibtex main.aux
    
    # Second pdflatex pass
    echo "Running pdflatex (2/3)..."
    pdflatex -interaction=nonstopmode main.tex
    
    # Third pdflatex pass
    echo "Running pdflatex (3/3)..."
    pdflatex -interaction=nonstopmode main.tex
    
    echo ""
    echo "✓ Build complete: main.pdf"
fi

echo ""
echo "Output files:"
ls -lh main.pdf 2>/dev/null || echo "  main.pdf not found (build may have failed)"
echo ""
echo "To clean auxiliary files, run: latexmk -c"
