"""Namespace for repository maintenance commands.

Objective:
- Give shared release helpers one stable import path.

Technical approach:
- Keep package initialization inert.

Flow (pseudocode):
1. Import the requested tool module.
2. Let the module's entry point handle execution.
3. Leave package state unchanged.

Important criteria:
- Never execute tool commands on package import.

Inputs/Outputs:
- Input: Python package import.
- Output: Repository maintenance namespace.
"""
