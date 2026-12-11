# Restore the research artifacts

For the four-model course submission, start with the [final notebook](../deliverables/NeuroDrive-Final-Notebook.ipynb) and the [notebook reproduction guide](reproduce.md). The steps below restore the full November experiment snapshot, including the city extension.

The release tagged `neurodrive-week14-2026-11-30` contains the complete local
`data` and `results` snapshot, including trained model checkpoints, original
recordings, training histories, videos and failed development attempts. It also
contains the original research and city ZIP bundles. Virtual environments,
Python bytecode and operating-system metadata are excluded.

Each numbered `.tar.gz` file is an independent archive. Some large archives are
uploaded as smaller `.part001`, `.part002` pieces to avoid transfer timeouts.
Download **all** release assets to restore the complete project. The restore
script verifies each asset, joins split archives, verifies the reconstructed
archive and extracts it into the repository root. Internal absolute symlinks are
stored as relative symlinks so they work on another computer. Source files are
not changed during packaging.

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
python3 scripts/restore_github_artifacts.py --assets build/github-download
```

Use Python 3.12 or later for the extraction filter. Add `--verify-only` to check
downloaded assets without extracting. The manifest records a SHA256 hash and size
for every archived regular file, a target for every symlink and the pieces needed
for each archive. Its copy in `docs/github-artifacts-manifest.json` also records
the snapshot in Git. The two pre-existing ZIP bundles are optional conveniences
when restoring the full numbered archive set.

## Research status

The original frozen comparison selected the augmented CNN by validation. It
arrived in two of three bounded empty-road trials. City development has both
successful drives and rejected checkpoints. The snapshot preserves those
failures and does not establish reliable city driving or real-vehicle performance.

The Week 14 presentation opens as a standalone HTML file, with its videos and
evidence embedded. Its third slide contains the CNN animation. Arrow keys advance
within-slide animations; Shift plus an arrow skips to another slide. Press N for
presenter notes.
