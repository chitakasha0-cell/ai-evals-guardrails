"""CLI demo and CI release gate for Project 04: Continuous AI Evals & Red-Teaming."""

from __future__ import annotations

import argparse
import json
import sys

from evals_guardrails.harness import EvalCase, EvalRunner
