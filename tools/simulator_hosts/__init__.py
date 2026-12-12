"""Simulator hosts: run a closed-loop benchmark's own evaluation loop on a GPU machine for a policy on a DevKit.

Each folder is one host, named after the evaluation loop and the benchmark it runs, such as `lerobot_libero`. The
DevKit end is model_inputs.closed_loop, and broker.py holds what every host shares.
"""
