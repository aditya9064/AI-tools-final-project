"""Export exact pooled activations and sampled weights for the animated CNN diagram."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from neurodrive.models.dataset import auxiliary, preprocess
from neurodrive.models.networks import make_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables/NeuroDrive-Visual-Presentation"


def main():
    torch.set_num_threads(4)
    path = OUT / "evidence.js"
    data = json.loads(path.read_text().removeprefix("window.NEURODRIVE=").removesuffix(";\n"))
    corpus = json.loads((ROOT / "data/processed/research-v1.json").read_text())
    lookup = {(r["episode"], r["observation_step"]): r for r in corpus["records"]}
    encoded_ids = np.linspace(0, 63, 8).astype(int).tolist()
    hidden_ids = np.linspace(0, 31, 8).astype(int).tolist()
    pooled_ids = np.linspace(0, 255, 12).astype(int).tolist()
    data["cnn_diagram"] = {
        "encoded_ids": encoded_ids,
        "hidden_ids": hidden_ids,
        "pooled_ids": pooled_ids,
        "models": {},
        "disclosure": (
            "Representative neurons and actual sampled weights; animated flow is schematic."
        ),
    }
    maximum_error = 0.0
    with torch.inference_mode():
        for kind in ("cnn_baseline", "cnn_augmented"):
            model_path = ROOT / f"results/model-v1/{kind}.pt"
            saved = torch.load(model_path, map_location="cpu", weights_only=True)
            model = make_model(kind).eval()
            model.load_state_dict(saved["state_dict"])
            data["cnn_diagram"]["models"][kind] = {
                "encode_weights": model.encoder.layers[8]
                .weight[encoded_ids][:, pooled_ids]
                .tolist(),
                "fuse_weights": model.head[0].weight[hidden_ids][:, encoded_ids].tolist(),
                "aux_weights": model.head[0].weight[hidden_ids][:, 64:].tolist(),
                "output_weights": model.head[2].weight[0, hidden_ids].tolist(),
                "kernels": [model.encoder.layers[i].weight[0, 0].tolist() for i in (0, 2, 4)],
                "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            }
            for example in data["examples"]:
                row = lookup[(example["episode"], example["step"])]
                image = Image.open(ROOT / row["image_path"])
                x = torch.from_numpy(preprocess(image)[None])
                aux = torch.from_numpy(auxiliary(row["speed_kmh"], row["navigation_command"])[None])
                z = x
                for index, layer in enumerate(model.encoder.layers):
                    z = layer(z)
                    if index == 6:
                        example["vectors"][kind]["pooled"] = z.flatten().tolist()
                output = float(model.head(torch.cat([z, aux], 1))[0, 0] / 5)
                error = abs(output - example["predictions"][kind])
                maximum_error = max(maximum_error, error)
                assert error < 1e-6
                assert np.allclose(z[0].numpy(), example["vectors"][kind]["encoded"], atol=1e-6)
                example["diagram_aux"] = aux[0].tolist()
    data["inference_verification"]["cnn_diagram_prediction_max_difference"] = maximum_error
    data["inference_verification"]["cnn_diagram_sampled_weights_from_checkpoints"] = True
    path.write_text("window.NEURODRIVE=" + json.dumps(data, separators=(",", ":")) + ";\n")
    provenance_path = OUT / "evidence/provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["checks"] = data["inference_verification"]
    provenance["cnn_diagram_export_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        json.dumps(
            {
                "examples": len(data["examples"]),
                "max_difference": maximum_error,
                "pooled_values_per_example_per_model": 256,
                "sampled_dense_connections_per_model": 200,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
