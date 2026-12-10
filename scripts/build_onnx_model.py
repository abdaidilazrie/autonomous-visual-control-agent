from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper

from src.capture import SimulatedSceneSpec, SyntheticEnvironmentSimulator
from src.perception import DEFAULT_ONNX_PATH, UI_STATES


def build_and_save_onnx_model(output_path: Path | str = DEFAULT_ONNX_PATH) -> Path:
    """
    Fit a multi-class linear + softmax UI-state classifier over 16x16x3 RGB features
    and export a standard ONNX graph (Gemm -> Softmax) for ONNX Runtime inference.
    """
    sim = SyntheticEnvironmentSimulator(width=640, height=360)
    rng = np.random.default_rng(42)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for class_idx, state_name in enumerate(UI_STATES):
        for _ in range(40):
            spec = SimulatedSceneSpec(
                ui_state=state_name,
                hp_ratio=float(rng.uniform(0.15, 1.0)),
                hazard_active=bool(rng.random() < 0.35),
                proc_buff_active=bool(rng.random() < 0.40),
                energy_count=int(rng.integers(20, 200)),
            )
            frame = sim.render(spec)
            noise = rng.normal(0.0, 4.0, size=frame.shape)
            noisy_frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            small = cv2.resize(noisy_frame, (16, 16), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            X_list.append(rgb.reshape(-1))
            y_list.append(class_idx)

    X = np.vstack(X_list).astype(np.float32)  # (200, 768)
    Y_onehot = np.eye(len(UI_STATES), dtype=np.float32)[y_list]  # (200, 5)

    # Closed-form Ridge regression weights (scaled for sharp softmax posteriors)
    reg = 1e-2 * np.eye(X.shape[1], dtype=np.float32)
    W = np.linalg.solve(X.T @ X + reg, X.T @ Y_onehot) * 8.0
    b = np.mean(Y_onehot - (X @ (W / 8.0)), axis=0).astype(np.float32)

    # Construct ONNX Graph: input (N, 768) -> Gemm -> Softmax -> probs (N, 5)
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 768])
    output_tensor = helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, len(UI_STATES)])

    w_init = helper.make_tensor("W", TensorProto.FLOAT, list(W.shape), W.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, list(b.shape), b.flatten().tolist())

    gemm_node = helper.make_node("Gemm", inputs=["input", "W", "B"], outputs=["logits"])
    softmax_node = helper.make_node("Softmax", inputs=["logits"], outputs=["probs"], axis=1)

    graph = helper.make_graph(
        nodes=[gemm_node, softmax_node],
        name="UIStateClassifierGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[w_init, b_init],
    )

    model = helper.make_model(graph, producer_name="autonomous-visual-control-agent")
    model.opset_import[0].version = 13
    onnx.checker.check_model(model)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"Exported verified ONNX UI classifier to: {out_path}")
    return out_path


if __name__ == "__main__":
    build_and_save_onnx_model()
