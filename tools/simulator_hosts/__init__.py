"""Simulator hosts: run a closed-loop benchmark's own evaluation loop on a GPU machine for a policy on a DevKit.

Each folder is one host, named after the evaluation loop and the benchmark it runs, such as `lerobot_libero`. The
DevKit end is model_inputs.closed_loop. broker.py holds what every host shares while it serves, and installation.py
the checks of its installation before it serves. stand_in_policy.py takes the DevKit's place without a model, to test
a host and the link between the two machines.
"""
