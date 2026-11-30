#!/usr/bin/env python3
"""EdgeMind-Voice setup script."""

from setuptools import setup, find_packages

setup(
    name="edgemind-voice",
    version="0.1.0",
    packages=find_packages(include=["edgemind_voice", "edgemind_voice.*"]),
)
