"""Extract the G1 action graph from an upstream motion export."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx.utils import Extractor


def export_actor(source: Path, output: Path) -> float:
    if source.resolve() == output.resolve():
        raise ValueError("The source and output must be different files.")
    source_model = onnx.load(source, load_external_data=False)
    actor = Extractor(source_model).extract_model(["obs", "time_step"], ["actions"])
    # Keep the observation and joint metadata while dropping the cloud run path.
    onnx.helper.set_model_props(
        actor,
        {
            item.key: item.value
            for item in source_model.metadata_props
            if item.key != "run_path"
        },
    )
    onnx.checker.check_model(actor)
    output.parent.mkdir(parents=True, exist_ok=True)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session_args = {"sess_options": options, "providers": ["CPUExecutionProvider"]}
    original = onnxruntime.InferenceSession(str(source), **session_args)
    rng = np.random.default_rng(0)
    maximum_error = 0.0
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        onnx.save(actor, staged)
        candidate = onnxruntime.InferenceSession(str(staged), **session_args)
        for frame, scale in enumerate(np.linspace(0.0, 1.0, 64)):
            packet = {
                "obs": rng.standard_normal((1, 1570), dtype=np.float32)
                * np.float32(scale),
                "time_step": np.asarray([[frame]], dtype=np.float32),
            }
            (expected,) = original.run(["actions"], packet)
            (actual,) = candidate.run(["actions"], packet)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
            maximum_error = max(maximum_error, float(np.abs(actual - expected).max()))
        staged.replace(output)
    return maximum_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    error = export_actor(args.source, args.output)
    print(f"Checked 64 inputs. Max absolute action difference {error:.3g}.")


if __name__ == "__main__":
    main()
