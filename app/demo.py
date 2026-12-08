"""Gradio demo: upload an image, get P(fake), verdict and a Grad-CAM heatmap.
Run from the repo root: python -m app.demo --project-root /path/to/genimage_project"""
# Refs: Gradio (gradio.app), Grad-CAM arXiv 1610.02391
from __future__ import annotations

from pathlib import Path

import gradio as gr

from app.common import base_args, build_service

NOTE = """Scores are P(fake) from detectors trained on real ImageNet photos vs **Stable Diffusion 1.4** fakes only.
Every upload is center cropped, resized to 224 and saved as JPEG q96 first, same as training.
They work well on SD-style generators and much worse on others (mean unseen AUROC 0.83 at best).
Heavy compression or blur pushes scores towards *real*. Treat the result as a hint, not proof."""


def make_ui(svc):
    names = list(svc.detectors)
    labels = {svc.detectors[n].label: n for n in names}
    can_cam = any(getattr(d, "can_explain", False) for d in svc.detectors.values())

    def run(path, model_label, thr, explain):
        if path is None:
            return None, "Upload an image first.", None, None
        raw = Path(path).read_bytes()
        r = svc.predict(raw, labels[model_label], thr, explain=explain and can_cam, source="demo")
        p = r["p_fake"]
        inp = r["input"]
        md = (f"### Verdict: **{r['verdict'].upper()}**  (P(fake) = {p:.3f}, threshold {r['threshold']:.2f})\n\n"
              f"- model: {svc.detectors[r['model']].label}, version `{r['model_version']}`\n"
              f"- upload: {inp['format']} {inp['width']}x{inp['height']}, {inp['bytes'] / 1024:.0f} KB"
              + (f", JPEG q~{inp['jpeg_quality']:.0f}" if inp["jpeg_quality"] else "") + "\n"
              f"- latency: {r['latency_ms']:.0f} ms, request `{r['request_id'][:8]}`")
        if "gradcam" in r and r["gradcam_model"] != r["model"]:
            md += f"\n- heatmap from {svc.detectors[r['gradcam_model']].label} (P(fake) {r['gradcam_p_fake']:.3f})"
        return {"fake": p, "real": 1 - p}, md, r["processed"], r.get("gradcam")

    with gr.Blocks(title="GenImage fake detector") as ui:
        gr.Markdown("# Real or AI-generated?\n" + NOTE)
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="filepath", label="Upload image", sources=["upload", "clipboard"])
                model = gr.Dropdown(list(labels), value=list(labels)[0], label="Model")
                thr = gr.Slider(0.05, 0.95, value=svc.threshold, step=0.05, label="Threshold for 'fake'")
                cam = gr.Checkbox(value=can_cam, interactive=can_cam,
                                  label="Grad-CAM heatmap (ResNet only)" if can_cam else "Grad-CAM (no ResNet loaded)")
                btn = gr.Button("Check image", variant="primary")
            with gr.Column():
                lab = gr.Label(label="P(fake)", num_top_classes=2)
                info = gr.Markdown()
                with gr.Row():
                    proc = gr.Image(label="What the model sees (224 px, JPEG q96)", interactive=False)
                    heat = gr.Image(label="Grad-CAM: regions pushing to 'fake'", interactive=False)
        btn.click(run, [img, model, thr, cam], [lab, info, proc, heat])
    return ui


def main():
    ap = base_args("GenImage fake detector demo")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio.live link (needed on Colab)")
    a = ap.parse_args()
    svc, _ = build_service(a.project_root, a.models, a.device, not a.no_log, a.allow_untrained)
    make_ui(svc).launch(server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
