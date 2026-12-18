# Vendored hnswlib

- Upstream: https://github.com/nmslib/hnswlib
- Commit: `ca426729609b3221563047ceb269cc1213e0d376` (tag `v0.10.0-rc.2`), version string 0.10.0rc2
- Imported: 2026-12-09, in the first commit of this repository ("Import hnswlib 0.10.0rc2 headers
  (unmodified)"). The seven headers are byte-identical to upstream `hnswlib/*.h` at that commit and
  to the copy the original experiment binaries were compiled with
  (md5 of `hnswalg.h`: `ffa31f5c889a76bb69ceadd4cb83a594`). `LICENSE` is upstream's (Apache-2.0).

Rules

- Our code does not live in this directory (it is under `include/hgv/`).
- Every change to the files here goes into its own commit whose message says what was changed and
  why. Then `git diff <import-commit> -- include/hnswlib` lists all our modifications of hnswlib.
- Current state: unmodified (apart from this file).
