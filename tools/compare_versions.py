#!/usr/bin/env python3
"""
Run the same demo under the same seeds with two versions of the package and
compare the accuracy columns (run time is ignored).

    python3 tools/compare_versions.py [--base COMMIT] [--seed N] DEMO [DEMO ARGS...]

Example:

    python3 tools/compare_versions.py --base f4e7399 \
        examples/NoisyMultiValueXORDemo.py --number-of-values 8 \
        --number-of-state-bits 10 --max-included-literals 10000 \
        --epochs 20 --s 2.5 --one-hot-encoding

"base"    = the package as of COMMIT, extracted with `git archive` to a temp dir.
"current" = the package in this working tree, including uncommitted changes.

Each run is started with PYTHONPATH pointing at its own copy, and aborts if
Python imports the package from anywhere else (e.g. an installed copy).
The installed package is never used or modified.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

PACKAGE = "HierarchicalGraphTsetlinMachine"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPOCH_LINE = re.compile(r"^\d+ \d+\.\d+ \d+\.\d+ ")


def run_mode(root, seed, demo, demo_args):
	"""Executed in a child process: import the package from root, seed everything, run the demo."""
	import importlib
	import inspect
	import random
	import runpy

	tm_module = importlib.import_module(PACKAGE + ".tm")
	kernels = importlib.import_module(PACKAGE + ".kernels")

	imported_from = os.path.realpath(os.path.dirname(tm_module.__file__))
	expected = os.path.realpath(os.path.join(root, PACKAGE))
	if imported_from != expected:
		sys.exit("ABORT: imported %s from %s, expected %s" % (PACKAGE, imported_from, expected))

	layout = "new" if "or_alternative_output_mask" in kernels.code_evaluate else "old"
	print("### package: %s (%s evaluation kernels)" % (imported_from, layout), flush=True)

	# Seed after importing tm, so seeding done inside tm.py (if any) is overridden identically for both versions
	import numpy as np
	import pycuda.curandom as curandom
	import pycuda.gpuarray as gpuarray
	import pycuda.driver as cuda

	# Data generation in the demos and Graphs hypervectors use the global generators
	random.seed(seed)
	np.random.seed(seed)

	common = tm_module.CommonTsetlinMachine
	if "seed" in inspect.signature(common.__init__).parameters:
		# Newer versions: the machine owns its random generators and takes a seed argument
		original_init = common.__init__

		def init_with_seed(self, *args, **kwargs):
			kwargs.setdefault("seed", seed)
			original_init(self, *args, **kwargs)

		common.__init__ = init_with_seed
		print("### seeding via constructor argument", flush=True)
	else:
		# Older versions: one module-level CUDA generator
		tm_module.g = curandom.XORWOWRandomNumberGenerator(
			seed_getter=lambda N: gpuarray.to_gpu(np.full(N, seed, dtype=np.int32)))
		print("### seeding via module-level generator", flush=True)

	# Versions that still have a per-clause number_of_include_actions buffer read it before anything
	# writes it, and cuda.mem_alloc does not zero memory, so zero it to make runs deterministic.
	original_allocate = common.allocate_gpu_memory

	def allocate_and_zero(self):
		original_allocate(self)
		if hasattr(self, "number_of_include_actions"):
			cuda.memset_d32(self.number_of_include_actions, 0, int(self.number_of_clauses))

	common.allocate_gpu_memory = allocate_and_zero

	sys.argv = [demo] + demo_args
	runpy.run_path(demo, run_name="__main__")


def run_version(label, root, seed, demo, demo_args, log_path):
	env = dict(os.environ)
	env["PYTHONPATH"] = root
	cmd = [sys.executable, "-u", os.path.abspath(__file__), "--run", root, str(seed), demo] + demo_args

	print("\n=== %s: %s" % (label, root), flush=True)
	lines = []
	with open(log_path, "w") as log:
		process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
		for line in process.stdout:
			sys.stdout.write(line)
			log.write(line)
			lines.append(line.rstrip("\n"))
		process.wait()

	if process.returncode != 0:
		sys.exit("%s run failed (exit code %d), see %s" % (label, process.returncode, log_path))

	epochs = [line.split()[:3] for line in lines if EPOCH_LINE.match(line)]
	return epochs


def main():
	args = sys.argv[1:]

	if args and args[0] == "--run":
		run_mode(args[1], int(args[2]), args[3], args[4:])
		return

	base = "f4e7399"
	seed = 42
	while args and args[0] in ("--base", "--seed"):
		if args[0] == "--base":
			base = args[1]
		else:
			seed = int(args[1])
		args = args[2:]

	if not args:
		sys.exit(__doc__)

	demo = os.path.abspath(args[0])
	demo_args = args[1:]

	workdir = tempfile.mkdtemp(prefix="compare_versions_")
	try:
		base_root = os.path.join(workdir, "base")
		os.makedirs(base_root)
		archive = subprocess.run(["git", "-C", REPO, "archive", base, PACKAGE], check=True, capture_output=True).stdout
		subprocess.run(["tar", "-x", "-C", base_root], input=archive, check=True)

		base_epochs = run_version("base " + base, base_root, seed, demo, demo_args, os.path.join(workdir, "base.log"))
		current_epochs = run_version("current working tree", REPO, seed, demo, demo_args, os.path.join(workdir, "current.log"))

		print("\n=== comparison (epoch, train accuracy, test accuracy)")
		if not base_epochs or not current_epochs:
			sys.exit("No epoch lines found to compare.")

		differences = [(b, c) for b, c in zip(base_epochs, current_epochs) if b != c]
		if len(base_epochs) != len(current_epochs):
			print("Different number of epochs: base %d, current %d" % (len(base_epochs), len(current_epochs)))
		if differences:
			print("DIFFERENT in %d of %d epochs, first differences:" % (len(differences), min(len(base_epochs), len(current_epochs))))
			for b, c in differences[:5]:
				print("  base %s   current %s" % (" ".join(b), " ".join(c)))
			sys.exit(1)

		print("IDENTICAL over %d epochs (seed %d)" % (len(base_epochs), seed))
	finally:
		shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
	main()
