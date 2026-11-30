"""Create a local, evidence-linked research report and an executable analysis notebook."""

# Long HTML and notebook source strings retain their intended readable formatting.
# ruff: noqa: E501

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/neurodrive-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/model-v1"
DATA = ROOT / "data/processed/research-v1.json"
OUTPUT = RUN / "report"
NAMES = {
    "always_straight": "Always straight",
    "train_mean": "Training mean",
    "random_forest": "Random Forest",
    "cnn_baseline": "CNN baseline",
    "cnn_augmented": "CNN + reflection",
    "cnn_lstm": "CNN-LSTM",
}
COLORS = ["#64748b", "#a3a3a3", "#e7b75a", "#61a5fa", "#39d5b1", "#b79aff"]
BG, PANEL, TEXT, MUTED = "#0b1220", "#111e32", "#e6edf7", "#a2b2c8"


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#2d3a50",
            "grid.color": "#29374b",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "figure.dpi": 140,
        }
    )


def save(fig, name):
    fig.savefig(OUTPUT / name, bbox_inches="tight", dpi=160)
    plt.close(fig)


def plots(payload, result, predictions):
    scores = result["scores"]
    kinds = list(NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, title in zip(
        axes,
        ["route_macro_mae", "turn_mae"],
        ["Error across held-out routes", "Error during turns |steer| ≥ 0.05"],
        strict=True,
    ):
        x = np.arange(len(kinds))
        axis.bar(
            x - 0.18,
            [scores["validation"][k][metric] for k in kinds],
            0.35,
            color=COLORS,
            alpha=0.45,
            label="Validation",
        )
        bars = axis.bar(
            x + 0.18, [scores["test"][k][metric] for k in kinds], 0.35, color=COLORS, label="Test"
        )
        for bar in bars:
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axis.set_xticks(x, [NAMES[k] for k in kinds], rotation=32, ha="right")
        axis.set_ylabel("MAE · normalized steering command")
        axis.set_title(title, loc="left", pad=16)
        axis.grid(axis="y", alpha=0.4)
    axes[0].legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    save(fig, "comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for split, color in zip(
        ("train", "validation", "test"), ["#39d5b1", "#e7b75a", "#b79aff"], strict=True
    ):
        values = [r["steer"] for r in payload["records"] if r["split"] == split]
        axes[0].hist(values, bins=np.linspace(-1, 1, 51), alpha=0.5, label=split, color=color)
    axes[0].set_title("Steering coverage", loc="left")
    axes[0].set_xlabel("Normalized steering command [-1, 1]")
    axes[0].set_ylabel("Recorded decisions")
    axes[0].legend(frameon=False, labelcolor=TEXT)
    keys = ["train", "validation", "test"]
    x = np.arange(3)
    turning = np.array([payload["summary"][s]["turning_frames"] for s in keys])
    counts = np.array([payload["summary"][s]["frames"] for s in keys])
    axes[1].bar(x, counts - turning, label="Near straight", color="#39577a")
    axes[1].bar(x, turning, bottom=counts - turning, label="Turning", color="#39d5b1")
    axes[1].set_xticks(x, [f"{s}\n{payload['summary'][s]['routes']} routes" for s in keys])
    axes[1].set_title("Entire routes stay together", loc="left")
    axes[1].legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    save(fig, "dataset.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for kind in ("cnn_baseline", "cnn_augmented", "cnn_lstm"):
        history = result["training"][kind]["history"]
        color = COLORS[kinds.index(kind)]
        axes[0].plot(
            [h["epoch"] for h in history],
            [h["train_mse"] for h in history],
            color=color,
            label=NAMES[kind],
        )
        axes[1].plot(
            [h["epoch"] for h in history],
            [h["validation_route_macro_mae"] for h in history],
            color=color,
            label=NAMES[kind],
        )
    for axis, title, ylabel in zip(
        axes,
        ["Training fit", "Checkpoint selection uses validation"],
        ["MSE · normalized steering", "Validation route-macro MAE"],
        strict=True,
    ):
        axis.set_title(title, loc="left")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.4)
        axis.legend(frameon=False, labelcolor=TEXT, fontsize=9)
    fig.tight_layout()
    save(fig, "learning.png")

    selected = result["selected_model"]
    episode = sorted({r["episode"] for r in predictions})[0]
    rows = [r for r in predictions if r["episode"] == episode]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    time = np.array([r["step"] for r in rows]) / 10
    axes[0].plot(time, [r["target"] for r in rows], color=TEXT, label="Expert label", lw=2)
    for kind in ("random_forest", "cnn_baseline", "cnn_augmented", "cnn_lstm"):
        axes[0].plot(
            time,
            [r["predictions"][kind] for r in rows],
            color=COLORS[kinds.index(kind)],
            alpha=0.8,
            label=NAMES[kind],
            lw=1,
        )
    axes[0].set_title(f"Held-out episode: {episode}", loc="left", fontsize=11)
    axes[0].set_xlabel("Simulation time (s)")
    axes[0].set_ylabel("Normalized steering")
    axes[0].legend(frameon=False, labelcolor=TEXT, fontsize=8)
    truth = np.array([r["target"] for r in predictions])
    pred = np.array([r["predictions"][selected] for r in predictions])
    axes[1].scatter(truth, pred, c=np.abs(truth), cmap="viridis", s=8, alpha=0.35)
    bound = max(0.2, float(np.max(np.abs(np.r_[truth, pred]))))
    axes[1].plot([-bound, bound], [-bound, bound], "--", color=MUTED, lw=1)
    axes[1].set_title(f"Validation-selected model: {NAMES[selected]}", loc="left", fontsize=11)
    axes[1].set_xlabel("Expert steering label")
    axes[1].set_ylabel("Predicted steering")
    fig.tight_layout()
    save(fig, "predictions.png")

    worst = sorted(
        predictions, key=lambda r: abs(r["predictions"][selected] - r["target"]), reverse=True
    )
    diverse, seen = [], set()
    for row in worst:
        key = (row["episode"], row["step"] // 20)
        if key not in seen:
            diverse.append(row)
            seen.add(key)
        if len(diverse) == 6:
            break
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for axis, row in zip(axes.flat, diverse, strict=False):
        axis.imshow(Image.open(ROOT / row["image_path"]))
        axis.set_title(
            f"Expert {row['target']:+.3f}  |  Model {row['predictions'][selected]:+.3f}",
            fontsize=10,
        )
        axis.set_xlabel(f"{row['episode']} · step {row['step']}", fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Failure analysis · six large errors at separated time points", x=0.05, ha="left")
    fig.tight_layout()
    save(fig, "errors.png")


def closed_loop_media():
    path = ROOT / "results/closed-loop-v1/summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text())
    fig, axis = plt.subplots(figsize=(10, 4))
    labels, progress, colors = [], [], []
    for run in summary["runs"]:
        labels.append(f"{run['map']} / seed {run['seed']} · {NAMES[run['model']]}")
        progress.append(100 * run.get("final_route_completion", 0))
        colors.append("#64748b" if run["model"] == "always_straight" else "#39d5b1")
    bars = axis.barh(labels[::-1], progress[::-1], color=colors[::-1])
    for bar, run in zip(bars, summary["runs"][::-1], strict=True):
        axis.text(
            min(bar.get_width() + 1, 80),
            bar.get_y() + bar.get_height() / 2,
            run.get("outcome", run["status"]),
            va="center",
            fontsize=9,
        )
    axis.set_xlim(0, 110)
    axis.set_xlabel("Native route progress (%) · arrival flag reported separately")
    axis.set_title(
        "Closed-loop simulation · fixed speed policy, held-out routes", loc="left", pad=15
    )
    fig.tight_layout()
    save(fig, "closed-loop.png")
    # Render every declared test scenario, including both successful and failed outcomes.
    folders = sorted((ROOT / "results/closed-loop-v1").glob("*-always_straight"))
    for reference in folders:
        other = reference.with_name(
            reference.name.removesuffix("always_straight") + summary["runs"][1]["model"]
        )
        if (other / "frames").exists():
            pair = [reference, other]
            sources = [sorted((p / "frames").glob("*.png")) for p in pair]
            labels = ["Always straight", NAMES[summary["runs"][1]["model"]]]
            frame_count = min(180, max(len(s) for s in sources))
            frames = []
            font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
            font = ImageFont.truetype(font_path, 18)
            small = ImageFont.truetype(font_path, 14)
            for i in np.linspace(0, max(len(s) for s in sources) - 1, frame_count).astype(int):
                canvas = Image.new("RGB", (960, 344), BG)
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (18, 10), "NEURODRIVE / RECORDED CLOSED-LOOP SIMULATION", font=font, fill=TEXT
                )
                for k, (folder, images) in enumerate(zip(pair, sources, strict=True)):
                    frame = images[min(i, len(images) - 1)]
                    with Image.open(frame) as source:
                        canvas.paste(source.resize((464, 261)), (8 + k * 480, 45))
                    run = json.loads((folder / "report.json").read_text())
                    label = f"{labels[k]} · final outcome: {run['outcome']}"
                    draw.text((14 + k * 480, 317), label, font=small, fill=TEXT)
                frames.append(canvas)
            frames[0].save(
                OUTPUT / f"driving-{reference.name.removesuffix('-always_straight')}.gif",
                save_all=True,
                append_images=frames[1:],
                duration=80,
                loop=0,
                optimize=True,
            )
    return summary


def notebook(result):
    notebook = nbf.v4.new_notebook()
    notebook.metadata.kernelspec = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# NeuroDrive\n## Classical and deep learning for steering prediction\n"
            "An executed analysis of locally recorded MetaDrive expert demonstrations. "
            "Steering is a normalized command in [-1, 1], not an angle in degrees. "
            "These results do not establish real-vehicle safety.\n\n"
            "**Question:** Can image models beat trivial references on entire held-out procedural routes? "
            "Does temporal history or horizontal-reflection augmentation help?"
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport json, os, sys\n"
            "from IPython.display import display, Image as DisplayImage\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'src/neurodrive').exists(): ROOT = ROOT.parent\n"
            "os.chdir(ROOT)\nsys.path.insert(0, str(ROOT / 'src'))\n"
            "RUN = ROOT / 'results/model-v1'\n"
            "DATASET = ROOT / 'data/processed/research-v1.json'\n"
            "results = json.loads((RUN / 'metrics.json').read_text())\n"
            "protocol = json.loads((RUN / 'protocol.json').read_text())\n"
            "print(json.dumps(protocol, indent=2))"
        ),
        nbf.v4.new_markdown_cell(
            "## Data integrity and preprocessing\n"
            "Choose the longest completed recording per route; keep every route in one partition. "
            "Exclude exact raw-image and postprocessed-tensor matches from lower-protected partitions "
            "(test, then validation, then train). This does not eliminate shared procedural geometry. "
            "Crop the top 30 pixels, resize to 96×48, normalize RGB to [-0.5, 0.5], "
            "and provide speed/30 plus one-hot navigation. World positions and future outcomes are never model inputs."
        ),
        nbf.v4.new_code_cell(
            "import inspect\nfrom neurodrive.models.dataset import preprocess, load_dataset, sequence_indices\n"
            "print(inspect.getsource(preprocess))\n"
            "manifest, partitions = load_dataset(DATASET)\n"
            "print('Comparable endpoints:', {s: len(sequence_indices(d['rows'])) for s, d in partitions.items()})\n"
            "print(json.dumps(manifest['summary'], indent=2))\n"
            "print('Duplicates excluded:', manifest['cross_split_exact_duplicates_removed'])\n"
            "for field in ['route_id', 'image_sha256', 'preprocessed_sha256']:\n"
            "    groups = {s: {r[field] for r in manifest['records'] if r['split'] == s} for s in partitions}\n"
            "    assert not (groups['train'] & groups['validation'] or groups['train'] & groups['test'] or groups['validation'] & groups['test'])\n"
            "print('Route and exact-image partition audits passed.')"
        ),
        nbf.v4.new_markdown_cell(
            "## Exploratory analysis\n"
            "Straight-heavy data makes always-straight prediction deceptively strong. "
            "Inspect steering coverage and report turning errors separately."
        ),
        nbf.v4.new_code_cell("display(DisplayImage(filename=str(RUN / 'report/dataset.png')))"),
        nbf.v4.new_markdown_cell(
            "## Model building\n"
            "Random Forest uses spatial RGB means and image gradients. CNN learns image features. "
            "CNN-LSTM sees five consecutive images over a 0.4-second span. Every approach is trained "
            "and evaluated on identical endpoints; only the temporal model receives past images. "
            "The CNN augmentation experiment changes horizontal reflection only, including correct steering/nav flips."
        ),
        nbf.v4.new_code_cell(
            "from neurodrive.models.dataset import forest_features\n"
            "from neurodrive.models.train import Windows, fit_neural\n"
            "print(SteeringCNN())\nprint(SteeringCNNLSTM())\n"
            "print(inspect.getsource(forest_features))\nprint(inspect.getsource(Windows.__getitem__))"
        ),
        nbf.v4.new_code_cell(
            "# Full reproducible fitting: enable explicitly to create a NEW run.\n"
            "RETRAIN = False\nif RETRAIN:\n"
            "    from neurodrive.models.train import run\n"
            "    run(DATASET, ROOT / 'results/model-reproduction', epochs=30, seed=42)\n"
            "else:\n    print('Displaying saved completed experiment; no notebook retraining performed.')\n"
            "print(inspect.getsource(fit_neural))"
        ),
        nbf.v4.new_markdown_cell(
            "## Results and model selection\n"
            "Checkpoints and the deployment candidate are selected by validation route-macro MAE. "
            "The test comparison is reported after selection; no test-guided tuning. "
            "Route-macro MAE gives each route equal weight, regardless of frame count."
        ),
        nbf.v4.new_code_cell(
            "for kind, score in results['scores']['test'].items():\n"
            "    print(f\"{kind:18} MAE={score['mae']:.5f} RMSE={score['rmse']:.5f}\",\n"
            "          f\"route-MAE={score['route_macro_mae']:.5f} turn-MAE={score['turn_mae']:.5f}\")\n"
            "print('Selected using validation:', results['selected_model'])\n"
            "display(DisplayImage(filename=str(RUN / 'report/comparison.png')))\n"
            "display(DisplayImage(filename=str(RUN / 'report/learning.png')))"
        ),
        nbf.v4.new_markdown_cell(
            "## Error analysis\n"
            "Offline predictions use expert images; real feedback changes subsequent camera inputs. "
            "Inspect large held-out errors and avoid equating a low MAE with stable driving."
        ),
        nbf.v4.new_code_cell(
            "display(DisplayImage(filename=str(RUN / 'report/predictions.png')))\n"
            "display(DisplayImage(filename=str(RUN / 'report/errors.png')))\n"
            "print(json.dumps(json.loads((RUN / 'error-analysis.json').read_text()), indent=2))"
        ),
        nbf.v4.new_markdown_cell(
            "## Closed-loop check and limitations\n"
            "The selected candidate and always-straight reference use the same speed-only P controller "
            "on empty held-out routes. No expert steering, lidar steering, emergency override or corrective takeover. "
            "A single run per route is a bounded check, not a robust success-rate benchmark. "
            "One training seed, fixed weather, only straight/curve roads, no traffic-trained model, "
            "and shared procedural road motifs limit generalization claims. Team members must review, "
            "understand and extend their assigned approaches; this notebook does not assign authorship."
        ),
        nbf.v4.new_code_cell(
            "closed = ROOT / 'results/closed-loop-v1/summary.json'\n"
            "if closed.exists():\n    summary = json.loads(closed.read_text())\n"
            "    for r in summary['runs']: print(r['model'], r['map'], r['seed'], r.get('outcome'), r.get('final_route_completion'))\n"
            "    display(DisplayImage(filename=str(RUN / 'report/closed-loop.png')))\n"
            "else:\n    print('Closed-loop evaluation has not completed.')"
        ),
        nbf.v4.new_markdown_cell(
            "## Reproduce\n"
            "Run from the repository root using `.venv-ml/bin/python -m neurodrive.models.train "
            "--dataset data/processed/research-v1.json --output results/model-reproduction --epochs 30 --seed 42`. "
            "Use a new output directory. Dataset hashes, dependencies, seed, training histories, "
            "checkpoints and every evaluation outcome are preserved.\n\n"
            "References: [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html), "
            "[Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)."
        ),
    ]
    # Embed the exact neural definitions as an executable cell for instructor review.
    notebook.cells.insert(
        7,
        nbf.v4.new_code_cell(
            (ROOT / "src/neurodrive/models/networks.py").read_text().split("\n", 1)[1]
        ),
    )
    destination = ROOT / "notebooks/NeuroDrive_Model_Comparison.ipynb"
    destination.parent.mkdir(exist_ok=True)
    nbf.write(notebook, destination)
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "I,E401", "--fix", str(destination)],
        check=True,
    )
    subprocess.run([sys.executable, "-m", "ruff", "format", str(destination)], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "check", str(destination)], check=True)


def explorer_html(predictions):
    records = json.dumps(predictions).replace("<", "\\u003c")
    return """<div class="card" style="margin:20px 0">
<div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap">
<strong>Inspect the held-out predictions</strong>
<label>Route <select id="episode" aria-label="Select held-out episode"></select></label>
<button id="play" type="button">Play frames</button><span id="frame-label"></span></div>
<input id="frame" type="range" min="0" value="0" style="width:100%;margin-top:20px" aria-label="Recorded frame">
<div style="display:flex;gap:24px;align-items:center;flex-wrap:wrap">
<img id="camera" alt="Selected held-out camera frame" style="width:min(100%,480px);image-rendering:auto">
<div id="steering-values" style="flex:1;min-width:260px"></div></div>
<p style="font-size:13px">Recorded expert images with offline predictions. The slider does not run the simulator. Values are normalized steering commands.</p></div>
<script>
const records = __PREDICTIONS__;
const modelNames = {always_straight:'Always straight',train_mean:'Training mean',random_forest:'Random Forest',cnn_baseline:'CNN baseline',cnn_augmented:'CNN + reflection',cnn_lstm:'CNN-LSTM'};
const colors = {expert:'#e6edf7',always_straight:'#64748b',train_mean:'#a3a3a3',random_forest:'#e7b75a',cnn_baseline:'#61a5fa',cnn_augmented:'#39d5b1',cnn_lstm:'#b79aff'};
const episode = document.getElementById('episode');
const slider = document.getElementById('frame');
const play = document.getElementById('play');
let subset = [], timer = null;
for (const name of [...new Set(records.map(row=>row.episode))].sort()) {
  const option = document.createElement('option'); option.value = name; option.textContent = name; episode.appendChild(option);
}
function renderFrame(){
  const row = subset[Number(slider.value)]; if (!row) return;
  document.getElementById('camera').src = '../../../' + row.image_path;
  document.getElementById('frame-label').textContent = 'Step ' + row.step + ' / ' + (row.step/10).toFixed(1) + ' s';
  const container = document.getElementById('steering-values'); container.replaceChildren();
  for (const [key,value] of Object.entries({expert:row.target,...row.predictions})) {
    const line = document.createElement('div'); line.style.cssText='display:flex;justify-content:space-between;gap:20px;padding:6px 0;border-bottom:1px solid #26364c';
    const name = document.createElement('span'); name.textContent = key==='expert' ? 'Expert label' : modelNames[key]; name.style.color=colors[key];
    const number = document.createElement('code'); number.textContent=(value>=0?'+':'')+value.toFixed(4); number.style.color=colors[key];
    line.append(name,number);container.appendChild(line);
  }
}
function selectRoute(){subset=records.filter(row=>row.episode===episode.value);slider.max=Math.max(0,subset.length-1);slider.value=0;renderFrame();}
episode.addEventListener('change',selectRoute);slider.addEventListener('input',renderFrame);
play.addEventListener('click',()=>{if(timer){clearInterval(timer);timer=null;play.textContent='Play frames';}else{play.textContent='Pause';timer=setInterval(()=>{slider.value=(Number(slider.value)+1)%subset.length;renderFrame();},100);}});
selectRoute();
</script>""".replace("__PREDICTIONS__", records)


def main():
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    style()
    payload = json.loads(DATA.read_text())
    result = json.loads((RUN / "metrics.json").read_text())
    predictions = [
        json.loads(line) for line in (RUN / "test_predictions.jsonl").read_text().splitlines()
    ]
    plots(payload, result, predictions)
    closed = closed_loop_media()
    selected = result["selected_model"]
    test = result["scores"]["test"]
    reference = test["always_straight"]["route_macro_mae"]
    reduction = (1 - test[selected]["route_macro_mae"] / reference) * 100
    saturated = np.array([abs(row["target"]) >= 0.95 for row in predictions])
    squared = np.array([(row["predictions"][selected] - row["target"]) ** 2 for row in predictions])
    error_analysis = {
        "selected_model": selected,
        "test_frames": len(predictions),
        "saturated_expert_frames_abs_ge_0_95": int(saturated.sum()),
        "saturated_frames_share_of_squared_error": float(squared[saturated].sum() / squared.sum()),
        "interpretation": "Rare saturated expert commands dominate squared error. Inspect policy transitions and recovery behavior; this does not establish incorrect labels. All frames are retained in reported metrics.",
    }
    (RUN / "error-analysis.json").write_text(json.dumps(error_analysis, indent=2) + "\n")
    total = sum(v["frames"] for v in payload["summary"].values())
    routes = sum(v["routes"] for v in payload["summary"].values())
    table = "".join(
        f"<tr><td>{NAMES[k]}</td><td>{v['mae']:.5f}</td><td>{v['rmse']:.5f}</td>"
        f"<td>{v['route_macro_mae']:.5f}</td><td>{v['turn_mae']:.5f}</td></tr>"
        for k, v in test.items()
    )
    explorer = explorer_html(predictions)
    loops = "<p>Closed-loop evaluation has not completed.</p>"
    if closed:
        loops = '<img src="closed-loop.png" alt="All recorded closed-loop outcomes">'
        for preview in sorted(OUTPUT.glob("driving-research-*.gif")):
            loops += f"<p>{html.escape(preview.stem.removeprefix('driving-'))}</p>"
            loops += f'<img src="{preview.name}" alt="Recorded simulator comparison">'
        loops += "<p>Time-compressed recorded simulation; completed runs hold their final frame. Every route outcome is reported above. One run per model/route; no repeated-trial success-rate claim.</p>"
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroDrive · Model Research</title><style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:0;background:{BG};color:{TEXT};font:16px/1.65 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}}main{{max-width:1180px;margin:auto;padding:52px 30px 80px}}.eyebrow{{letter-spacing:.2em;color:#39d5b1;font-size:12px;font-weight:700}}h1{{font-size:clamp(44px,7vw,82px);line-height:1.05;margin:20px 0}}h2{{font-size:27px;margin:48px 0 12px}}.intro{{font-size:21px;max-width:850px;color:{MUTED}}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:36px 0}}.card{{background:{PANEL};border:1px solid #26364c;border-radius:16px;padding:22px}}.value{{font-size:29px;font-weight:700;display:block}}.label{{font-size:13px;color:{MUTED}}}img{{width:100%;height:auto;border-radius:12px;margin:16px 0;border:1px solid #26364c}}p,li{{color:{MUTED}}}strong{{color:{TEXT}}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:13px 12px;text-align:left;border-bottom:1px solid #26364c}}th{{color:#39d5b1}}.note{{padding:22px;border-left:3px solid #e7b75a;background:{PANEL};margin:24px 0}}a{{color:#61a5fa}}code{{color:#e7b75a}}.links{{display:flex;gap:20px;flex-wrap:wrap}}@media(max-width:700px){{.cards{{grid-template-columns:repeat(2,1fr)}}main{{padding:30px 16px}}.table{{overflow:auto}}}}</style>
<main><div class="eyebrow">AI TOOLS FINAL PROJECT / REPRODUCIBLE EXPERIMENT 01</div>
<h1>Learning to steer.<br><span style="color:#39d5b1">Measuring what matters.</span></h1>
<p class="intro">NeuroDrive compares classical vision features, a convolutional network, and temporal memory on locally recorded MetaDrive expert demonstrations.</p>
<div class="cards"><div class="card"><span class="value">{total:,}</span><span class="label">audited records after exclusions</span></div><div class="card"><span class="value">{routes}</span><span class="label">distinct route identities</span></div><div class="card"><span class="value">{reduction:+.1f}%</span><span class="label">test route-MAE reduction vs straight reference</span></div><div class="card"><span class="value">{html.escape(NAMES[selected])}</span><span class="label">selected using validation only</span></div></div>
<div class="note"><strong>What these numbers mean.</strong> Errors are normalized steering-command units in [-1, 1], not degrees. Offline predictions are evaluated on expert images. Closed-loop simulation is reported separately. No real-vehicle or camera-based obstacle-safety claim.</div>
<h2>01 / A comparison designed to resist shortcuts</h2><p>Whole routes stay in one partition. Overlapping recordings are omitted; cross-partition exact PNG and postprocessed-image matches are excluded. CNN-LSTM gets five consecutive images; every method uses identical prediction endpoints. Checkpoints and the deployment candidate are selected by validation route-macro MAE. The test set never selects a model.</p>
<img src="dataset.png" alt="Steering distribution and route partitions"><p>Procedural route identities can still share road motifs. Exact-hash checks cannot prove semantic independence. Current navigation instructions are all forward.</p>
<h2>02 / Classical features versus learned vision</h2><p>Random Forest uses spatial RGB averages and image gradients. CNN learns features directly. CNN-LSTM includes 0.4 seconds of image history. The CNN reflection experiment holds architecture, seed, optimizer and endpoints fixed, changing augmentation only.</p>
<img src="comparison.png" alt="Validation and test comparison"><div class="table"><table><thead><tr><th>Approach</th><th>Test MAE</th><th>Test RMSE</th><th>Route-macro MAE</th><th>Turn MAE</th></tr></thead><tbody>{table}</tbody></table></div>
<h2>03 / Learning, with a visible audit trail</h2><img src="learning.png" alt="Actual training and validation curves"><p>CPU training, fixed seed 42, maximum 30 epochs, and early stopping after seven epochs without validation improvement. Every epoch and selected checkpoint is retained. These are single-seed results.</p>
<h2>04 / Predictions and the errors worth studying</h2>{explorer}<img src="predictions.png" alt="Held-out predictions"><img src="errors.png" alt="Large prediction errors"><p><strong>{int(saturated.sum())} of {len(predictions):,} test frames have saturated expert steering commands (|steer| ≥ 0.95), accounting for {error_analysis["saturated_frames_share_of_squared_error"] * 100:.1f}% of the selected model's squared error.</strong> This suggests expert-policy transitions and recovery behavior deserve inspection; it does not establish incorrect labels. All frames remain in the reported metrics.</p>
<h2>05 / Closing the feedback loop</h2><p>The validation-selected candidate and always-straight reference use the same speed-only controller targeting 20 km/h. Steering receives no lidar, expert actions, future state or corrective takeover.</p>{loops}
<h2>06 / What to improve next</h2><p>Repeat training seeds, collect independent road geometry and recovery demonstrations, evaluate more scenarios, and add separately validated traffic/obstacle tiers. Review individual model ownership before submission. The older Udacity proposal and the current MetaDrive study need scope reconciliation.</p>
<h2>Evidence and reproduction</h2><div class="links"><a href="../protocol.json">Protocol</a><a href="../metrics.json">Metrics</a><a href="../training.json">Training history</a><a href="../selection.json">Validation selection</a><a href="../../../notebooks/NeuroDrive_Model_Comparison.ipynb">Analysis notebook</a></div>
<p><code>.venv-ml/bin/python -m neurodrive.models.train --dataset data/processed/research-v1.json --output results/model-reproduction --epochs 30 --seed 42</code></p>
<p>Run from the repository root in the pinned environment. Choose a new output directory. Dataset source hashes and environment versions are preserved.</p></main></html>"""
    (OUTPUT / "index.html").write_text(content)
    notebook(result)
    print(OUTPUT / "index.html")


if __name__ == "__main__":
    main()
