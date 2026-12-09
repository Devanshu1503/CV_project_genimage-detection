# MLOps: deployment, monitoring and retraining

How we would run our detector as a service, and how we would keep it working as new generators come out. The code for every box in the diagram is in this repo (`src/inference.py`, `src/monitoring.py`, `app/`). Notebook 09 runs the monitoring on our real prediction files and starts the demo.

## 1. Use case

A content platform wants a "this image is probably AI-generated" hint for uploaded photos. A human moderator makes the final call. Our results say why it can only be a hint:

- trained on SD1.4 only, the best model reaches mean AUROC 0.834 on the 7 unseen generators (CLIP + LR + aug, nb 08)
- re-saved or resized uploads push scores towards "real" (nb 06)

So the service returns a score, a verdict with an "uncertain" band, and a heatmap on request. It never returns a bare yes/no.

## 2. Architecture

```mermaid
flowchart LR
    U[User / platform] -->|image upload| API[FastAPI server<br/>app/api.py]
    U -->|browser| UI[Forensics Lab UI<br/>app/static, served by app/api.py<br/>Gradio demo app/demo.py for Colab]
    API --> PRE
    UI --> PRE
    subgraph SVC[Service, src/inference.py]
      PRE[Preprocess<br/>RGB, center crop, 224 px, JPEG q96<br/>same as training] --> CH[Deployed model<br/>CLIP ViT-L/14 + LR + aug]
      PRE --> EX[Explainer<br/>ResNet-50 + aug, Grad-CAM]
      CH --> V[Score + threshold<br/>real / uncertain / fake]
    end
    V --> U
    EX -.on request.-> U
    V --> LOG[(Prediction log<br/>jsonl per day, no pixels)]
    REG[(Model registry<br/>checkpoints + sha256 version<br/>config.yaml)] --> CH
    REG --> EX
    LOG --> MON[Monitoring job, daily<br/>src/monitoring.py]
    CAN[(Canary sets<br/>new generator fakes + real photos)] --> MON
    MON -->|alert| TEAM[On-call / retrain]
    TEAM --> TR[Retraining pipeline<br/>notebooks 03 / 08]
    TR --> EVAL[Fixed benchmark<br/>8 generators x 14 conditions]
    EVAL -->|promotion rule| REG
```

| Box | Code | Notes |
|---|---|---|
| Preprocess | `inference.preprocess_upload` | In-memory version of `image_utils.process_file`. A test checks it gives the same pixels as our training images (`tests/test_inference.py`). This matters: without it, a PNG upload is a different input than anything the model trained on. |
| Deployed model | `ProbeDetector` (CLIP) | Proposal: CLIP + aug, the damage-trained version of the Problem 1a champion (CLIP was promoted over ResNet-50 on unseen generators, 0.839 vs 0.728). Best mean unseen AUROC clean (0.834) and under "social" damage (0.773), nb 08. Not the same as the champion / challenger labels in Problems 1a and 1b. |
| Explainer | `ResNetDetector.explain` | Our own Grad-CAM (`src/gradcam.py`). CLIP + LR has no conv layer to explain, so the heatmap comes from ResNet-50 + aug and the UI says so. |
| Verdict | `inference.verdict` | `threshold` 0.5 and `uncertain_band` 0.1 in `config.yaml > mlops`. |
| Prediction log | `inference.PredictionLog` | One json line per request: time, request id, model + version, P(fake), verdict, latency, upload sha256 / format / size / JPEG quality. No pixels are stored, so no user photos are kept. |
| Model registry | `config.yaml > mlops.models` + `checkpoints/` | Version = first 12 hex of the checkpoint sha256, returned with every prediction. |
| Monitoring | `monitoring.drift_report`, `drift_over_time` | See section 4. |
| Promotion rule | `monitoring.promotion_decision` | See section 6. |

API (`uvicorn app.api:app`, the lab UI is at `/`):

- `GET /health` lists the loaded models and their status
- `GET /api/models` model cards for the UI (role, AUROC from FINDINGS, status, version)
- `POST /api/analyze` several models on one upload, optional damage steps, returns verdicts, the 224 px model input, Grad-CAM and FFT images
- `POST /api/stress` P(fake) per model across a JPEG / resize / blur / noise / re-upload sweep
- `GET /api/samples` fixed gallery of held-out test images (seed 42) for demos
- `POST /predict?model=clip_aug&explain=true` with a `file` upload. Returns JSON with `p_fake`, `verdict`, `model_version`, `latency_ms`, `input` and an optional `gradcam_png_base64`.

### Serving choices

- **Real-time vs batch.** Uploads need an answer in about a second, so we serve in real time. Re-scoring old images after a model update can run as a batch job with the same `Service` class.
- **CPU vs GPU.** ResNet-50 (25M parameters) is fine on CPU. CLIP ViT-L/14 (about 300M parameters in the image encoder) wants a GPU for real traffic. Measured on a T4 in notebook 09, end to end from the raw file: ResNet-50 + aug p50 19 ms / p95 36 ms (53 ms p95 with Grad-CAM), CLIP ViT-L/14 + aug p50 64 ms / p95 71 ms. A cheaper setup would run ResNet-50 + aug on CPU first and send only uncertain cases to CLIP.
- **Packaging.** A Docker image with the repo, `requirements.txt` and the checkpoints pulled from the registry at startup. For more speed: export to ONNX / TorchScript, fp16 on GPU, and batch the requests.
- **Same code path.** The lab UI, the Gradio demo and the API all call `Service`, so what we demo is what we deploy.
- **Startup.** Models load in a background thread, cheapest first (ResNet, then DINOv2, then CLIP ViT-L, whose backbone is shared by CLIP and CLIP + aug). The UI shows each model's status while it loads.

## 3. What can go wrong (from our own results)

| Risk | Evidence | What we do |
|---|---|---|
| New generator not seen in training | ResNet fake accuracy on ADM 0.07, GLIDE 0.10, BigGAN 0.01 (nb 03) | Canary sets, retrain on new fakes |
| Uploads are compressed or resized | One JPEG 50 re-save: SD1.4 fake accuracy 0.96 -> 0.48 (nb 06) | Trained with augmentation (nb 08), monitor the upload JPEG quality |
| Format shortcut | Raw files are 100% separable by metadata (nb 02) | Always re-encode on input, monitor the format mix |
| Scores drift to "real" | Damage moves all scores down (nb 06) | PSI + fake-rate alerts, recalibrate the threshold |
| Training-serving skew from the image library | Conda's Pillow decodes JPEGs with libjpeg 9, Colab's with libjpeg-turbo. On the same files CLIP scores moved by 0.05 on average (up to 0.46) and 3-6% of calls flipped. With libjpeg-turbo the gap is 0.0005 and 100% of calls match | Ship the PyPI Pillow wheel, check the JPEG codec at startup (`inference.jpeg_backend`, shown in `/health` and as a UI warning) |
| Smooth real photos called fake | Grad-CAM errors on smooth surfaces (nb 04) | Uncertain band, human review |

## 4. Monitoring

Daily job over the prediction log (`drift_over_time`), per model:

1. **Score drift.** PSI of the live P(fake) distribution against a reference: the deployed model's scores on our clean test set. Bins are quantiles of the reference. Below 0.1 is ok, 0.1 to 0.25 is a warning, above 0.25 is an alert. We also log the KS statistic.
2. **Share called fake.** An alert if it moves by more than 0.10 from the reference. We have no labels in production, so this is the most direct signal. A drop means new fakes are slipping through or uploads got more compressed (both seen in nb 06).
3. **Input mix.** Upload format (JPEG/PNG/WEBP), size and JPEG quality, all from the log. An alert if the format mix moves (TV distance >= 0.2). A platform switching to WEBP would change what the model sees.
4. **Canary sets (early warning).** Every month, generate about 500 fakes with the newest public generators (for example SDXL-Turbo, nb 07 plan), add 500 fresh real photos, and score them with the same pipeline. If AUROC on a canary falls below 0.75, retrain.
5. **Labelled sample.** Moderators label about 1% of traffic, oversampling the uncertain band. This gives real accuracy, F1 and real/fake accuracy over time with `evaluate.compute_metrics`.
6. **Service health.** p95 latency, error rate (bad uploads, 413/415), GPU memory.

Notebook 09 tests the drift rules on our saved scores. The reference is clean, and the "live" windows are our 13 degradation conditions and a stream where the fakes come from unseen generators. This shows which shifts the monitor would actually catch. Results:

- For CLIP + aug only blur 2 (warn) and noise 5 / 10 (alert, PSI 0.34 / 0.53) are flagged. Less robust models raise more alarms (plain CLIP 5 conditions, ResNet-50 10 of 13), so alarms appear where the models break.
- It can miss real quality loss: CLIP + aug at JPEG 50 stays ok (PSI 0.015) while mean unseen AUROC drops 0.834 to 0.738. This is why the plan keeps the labelled sample and canary sets.
- New generators are caught without labels: with SD1.4 traffic as reference, SD1.5 stays ok and every other generator raises an alert, mostly because the share called fake drops (ADM 0.12, BigGAN 0.13 vs 0.47).

## 5. Retraining plan

Triggers (any one):

- a drift alert two days in a row that is not explained by a known traffic change
- canary AUROC < 0.75, or a drop of more than 0.05 since the last release
- the labelled sample shows fake accuracy < 0.7 for 2 weeks
- a scheduled quarterly retrain even without alerts, since new generators keep coming out

Pipeline (the notebooks we already have, run in order):

1. Add the new fakes (canary + labelled misses) and new real photos to the manifest. Use the same preprocessing (`process_file`) and the same leakage checks (md5 + pHash, nb 01).
2. Retrain with augmentation (nb 08): random resize, blur, JPEG; ResNet fine-tune; CLIP features + logistic regression.
3. Evaluate on the fixed benchmark: 8 GenImage generators x 14 conditions (nb 06 / 08), plus all canary sets. Same metrics as always (`src/evaluate.py`), bootstrap CIs (`src/stats.py`).
4. Apply the promotion rule (section 6). If it passes, run the challenger in shadow mode for a week: it scores live traffic but its answers are only logged.
5. Promote by switching `mlops.champion` (the deployed model) in the config. Keep the old checkpoint for rollback.

## 6. Champion / challenger promotion rule

`monitoring.promotion_decision`, thresholds in `config.yaml > mlops.promotion`. A challenger replaces the champion only if all of these hold:

- mean unseen AUROC goes up by at least 0.01, **and** the 95% CI lower bound of the paired bootstrap gain is above 0 (`stats.paired_diff_table`)
- SD1.4 (seen) AUROC drops by at most 0.01
- the worst degradation condition (mean unseen AUROC) drops by at most 0.02
- p95 latency stays under 500 ms

Notebook 09 runs this rule on our own models. It checks whether CLIP + LR + aug should have replaced CLIP + LR, using the nb 06/08 scores. Result: **neither + aug model passes**. CLIP + aug vs CLIP: mean unseen AUROC -0.005 (CI low -0.011). ResNet-50 + aug vs ResNet-50: -0.017 (CI low -0.024). The + aug models win under damage instead (worst condition +0.018 / +0.075, social +0.043 / +0.021), which this rule does not reward. See the open decision below.

**Open decision for the team:** the team promoted CLIP to champion in Problem 1a (slides). The proposed deployed model, CLIP + aug, does not pass our own clean-data rule against plain CLIP. Either deploy plain CLIP, or add a robustness path to the rule (for example: promote if clean mean unseen AUROC drops by at most 0.01 and the worst-condition or social AUROC rises by at least 0.02).

## 7. Versioning and reproducibility

- **Data.** Manifests (`processed_index.csv`, `splits.csv`) with md5 and pHash per image, plus sampling seed 42. A dataset version is the manifest hash.
- **Code.** Git commit. Notebooks only call `src/`.
- **Environment.** Python packages pinned in the Docker image, including the JPEG codec (libjpeg-turbo, like Colab). A different decoder changes the pixels the model sees.
- **Config.** `config.yaml` (preprocessing, hyperparameters, thresholds) is saved with each run.
- **Models.** Checkpoint sha256 (`model_version` in every response and log line). `best.pt` stores epoch and val AUROC.
- **Metrics.** The results CSVs per model x generator x condition, kept per release.

So any logged prediction can be traced back to the exact model, config and training data.

## 8. How to run

Local (needs the `genimage_project` folder, for example via Google Drive for Desktop):

```bash
pip install -r requirements.txt
GENIMAGE_PROJECT_ROOT="/path/to/genimage_project" uvicorn app.api:app --port 8000
```

Then open http://localhost:8000 for the Forensics Lab:

- **Model cards (left):** switch any of the 5 trained models on or off. Each card shows its test AUROC from FINDINGS and its load status.
- **Verdicts:** P(fake) gauge, verdict and latency per model, plus a consensus banner and ground truth for test samples.
- **Viewer:** the original, the exact 224 px model input, a Grad-CAM overlay with an opacity slider (ResNet models), and the FFT spectrum (EDA finding from nb 02).
- **"Would it survive social media?":** P(fake) across JPEG / resize / blur / noise / re-upload damage for every selected model, with the level where each model flips. Click a point to re-score that damaged version.
- **"Beat the model":** guess on held-out test samples before the reveal, with a scoreboard of you against each model.

Other entry points:

```bash
curl -F file=@photo.jpg "http://localhost:8000/predict?explain=false"
python -m app.demo --project-root "/path/to/genimage_project"
```

Without checkpoints, `GENIMAGE_ALLOW_UNTRAINED=1` starts everything with **stand-in** scorers (image sharpness, not trained models). The UI marks them with a warning, so only use them to check the interface.

Colab: notebook 09 loads the checkpoints from Drive, measures latency, runs the monitoring analysis and starts the Gradio demo with a public `gradio.live` link.

## References

- Gradio (gradio.app), FastAPI (fastapi.tiangolo.com), used as libraries
- Yurdakul 2018, Statistical properties of the population stability index (PSI thresholds 0.1 / 0.25)
- Wang et al. 2020, arXiv 1912.11035 (augmentation for retraining)
- Grommelt et al. 2024, arXiv 2403.17608 (format bias, why we re-encode on input)
- Selvaraju et al. 2017, Grad-CAM, arXiv 1610.02391
- Sculley et al. 2015, Hidden Technical Debt in Machine Learning Systems (monitoring and versioning ideas)
