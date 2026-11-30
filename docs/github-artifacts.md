# GitHub project snapshot

The `main` branch contains project source, configuration, tests, the comparison
notebook, reports in `docs`, presentation authoring files, and the full and Week 14
HTML presentations and Word writeup in `deliverables`.

The release tagged `neurodrive-week14-2026-11-30` contains the complete local
`data` and `results` snapshot, including trained model checkpoints, original
recordings, training histories, videos and failed development attempts. It also
contains the original research and city ZIP bundles. Virtual environments,
Python bytecode and operating-system metadata are excluded.

Each numbered `.tar.gz` file is an independent archive. Download **all** data and
results parts to restore the complete project. Their members are relative to the
repository root. Internal absolute symlinks are stored as relative symlinks so
they work on another computer. Source files are not changed during packaging.

## Download and restore

Clone the repository and switch to the release tag for a consistent source and
artifact snapshot. From the repository root, with GitHub CLI installed:

```sh
git checkout neurodrive-week14-2026-11-30
mkdir -p build/github-download
gh release download neurodrive-week14-2026-11-30 \
  --repo aditya9064/AI-tools-final-project \
  --dir build/github-download
cd build/github-download
shasum -a 256 -c SHA256SUMS.txt
cd ../..
```

Restore into a fresh clone, avoiding overwriting any newer local experiments:

```sh
python3 - <<'PY'
from pathlib import Path
import tarfile

for path in sorted(Path('build/github-download').glob('NeuroDrive-*.tar.gz')):
    with tarfile.open(path) as archive:
        archive.extractall('.', filter='data')
PY
```

Use Python 3.12 or later for the extraction filter. The manifest records a SHA256
hash and size for every archived regular file and a target for every symlink.
The two pre-existing ZIP bundles are optional conveniences when restoring the
full numbered archive set.

## Research status

The original frozen comparison selected the augmented CNN by validation. It
arrived in two of three bounded empty-road trials. City development has both
successful drives and rejected checkpoints. The snapshot preserves those
failures and does not establish reliable city driving or real-vehicle performance.

The Week 14 presentation opens as a standalone HTML file, with its videos and
evidence embedded. Its third slide contains the CNN animation. Arrow keys advance
within-slide animations; Shift plus an arrow skips to another slide. Press N for
presenter notes.
