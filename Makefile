# Makefile — thin alias for run.py, kept for platforms that have GNU make.
#
# run.py is the canonical task runner: dependency-ordered, no third-party
# dependencies, and it works on Windows (which has no make). Every target here
# delegates to it, so the two cannot drift apart.
#
#   make help          list targets
#   make all           full pipeline
#   python run.py all  identical, and the documented path
#
# Add or change targets in run.py, not here.

PYTHON := python

TARGETS := install data crosswalk features quality quality-model quality-explain train \
           evaluate explain score dashboard findings sensitivity publish \
           test lint app clean all

.PHONY: help $(TARGETS)

help:  ## List available targets.
	@$(PYTHON) run.py --list

$(TARGETS):
	@$(PYTHON) run.py $@
