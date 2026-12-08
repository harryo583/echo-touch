# EchoTouch

Touchless gestures on a MacBook using only its own speakers and microphone. The laptop plays inaudible-ish tones at 18–21.5 kHz and classifies hand gestures from the Doppler shifts in their echoes.

- **Design and reasoning:** [docs/PLAN.md](docs/PLAN.md)
- **Recording data (you and friends):** [docs/COLLECTION.md](docs/COLLECTION.md)
- **Latest model results:** [notebooks/01_preliminary_model.ipynb](notebooks/01_preliminary_model.ipynb)
- **Presentation (everything, with figures):** [presentation/EchoTouch_Presentation.md](presentation/EchoTouch_Presentation.md)
- **Use it:** [app/README.md](app/README.md). Double-click `app/EchoTouch.command` to start the full-screen gesture app.

## Run with the course dataset

The [EchoTouch dataset release](https://github.com/harryo583/echo-touch/releases/tag/dataset-v1) contains `data_raw.zip` (937 MB), with 10 recording exports. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from a fresh clone. If you already cloned the repository, start from its root directory.

```bash
git clone https://github.com/harryo583/echo-touch.git
cd echo-touch
uv sync --locked --group ml

mkdir -p data_raw
curl --fail --location --output data_raw/.data_raw.zip \
  https://github.com/harryo583/echo-touch/releases/download/dataset-v1/data_raw.zip
printf '%s\n' 'e05fe692a774dbae47c98af18fa9c5ff01277f0daa9ad954d944c54da3884a72  data_raw/.data_raw.zip' | shasum -a 256 -c
unzip -n data_raw/.data_raw.zip 'data_raw/*.zip'
uv run --locked --group ml python -m echotouch.collect import data_raw/*.zip
uv run --locked --group ml python -m echotouch.collect verify
```

The importer expects the 10 inner ZIP files to stay zipped. Verification builds `data/index.csv` and writes the recording quality report to `reports/verify/`. The supplied recordings produce quality warnings, and verification still builds the index.

### Run the macOS demo

```bash
uv run --locked --group ml python -m echotouch.runtime
```

On first launch, EchoTouch trains and saves the live model from the imported dataset. Allow microphone access when macOS prompts for it. To test without using the speakers or microphone, add `--sim` and press `Shift`+`1` through `Shift`+`6` to generate simulated gestures. See the [app guide](app/README.md) for controls and permissions.

If macOS reports that it cannot find the Qt platform plugin “cocoa,” clear the hidden flag on the installed PyQt6 plugins and rerun the demo command. See the [Qt plugin discovery report](https://github.com/pytorch/pytorch/issues/178841) for details.

```bash
find .venv -path '*/PyQt6/Qt6/plugins/*' -name '*.dylib' -exec chflags nohidden {} +
```

### Reproduce the model evaluation

```bash
uv run --locked --group ml python -c "from echotouch.dataset.windows import build; from echotouch.config import data_root, load_collect; build(data_root(), load_collect())"
uv run --locked --group ml python -m echotouch.model.run --quick
```

Omit `--quick` to train and evaluate every fold. Results are written to `runs/latest`.

## Layout

```
echo-touch/
├── README.md
├── docs/                    PLAN.md (design), COLLECTION.md (how to record)
├── configs/                 tones.yaml · gestures.yaml · collect.yaml · train.yaml
├── echotouch/               the Python package
│   ├── audio/               probe signal, full-duplex recorder, simulator
│   ├── dsp/                 demodulation, motion energy, event detector
│   ├── collect/             recording app + CLI (session wizard, kit build, import, verify, status)
│   ├── dataset/             recordings → aligned Doppler images (windows.py)
│   ├── model/               features, CNN+TCN, evaluation (run.py), deployable model (export.py)
│   └── runtime/             live engine, classifier, full-screen UI, macOS actions
├── app/                     EchoTouch.command (double-click to run) + how to use it
├── kit/                     launcher + READ ME FIRST.html shipped in the friends' kit
├── notebooks/               results notebooks
├── presentation/            full write-up + figures/ (regenerate: make_figures.py)
├── tests/                   pytest
│
├── data_raw/                friends' export zips, exactly as received (never modified)   ┐
├── data/                    imported working dataset: sessions/, visits/, index.csv,     │ not in git
│                            derived/ (regenerable feature caches)                        │
├── runs/                    training runs (runs/latest → newest)                         │
├── models/                  deployable models (models/latest → newest)                   │
├── reports/verify/          data verification reports                                    │
└── dist/                    built friends kit (EchoTouch-Kit-<date>.zip)                 ┘
```

## Common commands

```bash
uv sync --group dev --group ml                       # everything (recording + training + notebooks)

# data
uv run python -m echotouch.collect import data_raw/*.zip   # merge friends' zips into data/ (safe to repeat)
uv run python -m echotouch.collect verify                  # deep checks → reports/verify/, then rewrites data/index.csv (REQUIRED before training)
uv run python -m echotouch.collect index                   # rewrite data/index.csv alone (verify already does this)
uv run python -m echotouch.collect status --preset friends # coverage vs targets

# your own recording
uv run python -m echotouch.collect session --participant P01

# model
uv run python -c "from echotouch.dataset.windows import build; from echotouch.config import load_collect, data_root; build(data_root(), load_collect())"   # incremental
caffeinate -i uv run python -m echotouch.model.run         # → runs/<time>/, runs/latest
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/01_preliminary_model.ipynb

# the app
uv run python -m echotouch.model.export --eval             # train the live model → models/latest
./app/EchoTouch.command                                    # run it (or: uv run python -m echotouch.runtime)

# friends' kit
uv run python -m echotouch.collect bundle                  # → dist/EchoTouch-Kit-<date>.zip

uv run --group dev pytest -q
```
