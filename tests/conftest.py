"""Test setup. One OpenMP thread for the CPU engines.

On macOS (Apple silicon) with a plain pip install, PyTorch and scikit-learn each bring their own OpenMP runtime; running both
in one process can hang the scikit-learn engine. One thread avoids it and makes no difference on simulated data of this size.
This has to be set before torch or scikit-learn are imported, which is why it is here and not in the tests.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
