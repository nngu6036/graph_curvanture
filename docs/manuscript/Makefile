LATEXMK ?= latexmk
MAIN = main
OUTDIR = build

.PHONY: all pdf
all: pdf

pdf:
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=$(OUTDIR) $(MAIN).tex
