# MLOps: deployment, monitoring and retraining

How we would run our detector as a service, and how we would keep it working as new generators come out. The serving, logging, drift and promotion code is in this repo (`src/inference.py`, `src/monitoring.py`, `app/`) and has tests. Parts of the plan that are not built yet are marked **planned**. Notebook 09 runs the monitoring on our real prediction files and starts the demo.

## 1. Use case

A content platform wants a "this image is probably AI-generated" hint for uploaded photos. A human moderator makes the final call. Our results say why it can only be a hint:

- trained on SD1.4 only, the best detector (CLIP + LR, nb 03) reaches mean AUROC 0.839 on the 7 unseen generators. Its damage-trained version CLIP + aug gets 0.834 clean and 0.773 after a re-upload (nb 08)
- real photos that do not look like ImageNet get flagged: CLIP + aug called 18 of 40 real web photos fake
- re-saved or resized uploads push scores towards "real" (nb 06)

So the service returns a score, a verdict with an "uncertain" band, and a heatmap on request. It never returns a bare yes/no.

## 2. Architecture

![MLOps architecture](figures/mlops_detailed.svg)

Slide version: `docs/figures/mlops_detailed.png` (3840 x 2160, not in git because `*.png` is ignored). Regenerate both with `python docs/figures/make_mlops_detailed.py`. Same flow as a text diagram:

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
| Deployed model | `ProbeDetector` (CLIP) | `mlops.deployed: clip_aug`, a proposal for the team to confirm. It is the damage-trained version of the Problem 1a champion CLIP (promoted over ResNet-50 on unseen generators, 0.839 vs 0.728). Clean it is 0.005 below plain CLIP (0.834 vs 0.839), after a re-upload 0.043 above (0.773 vs 0.730), so it passes the robustness path of the promotion rule (section 6). Not the same as the champion / challenger labels of Problems 1a and 1b. |
| Explainer | `ResNetDetector.explain` | Our own Grad-CAM (`src/gradcam.py`). CLIP + LR has no conv layer to explain, so the heatmap comes from ResNet-50 + aug and the UI says so. |
| Verdict | `inference.verdict` | `threshold` 0.5 and `uncertain_band` 0.1 in `config.yaml > mlops`. At 0.5, CLIP + aug calls 6.7% of the real SD1.4 validation photos fake and catches 93% of SD1.4 test fakes. `monitoring.threshold_at_fpr` gives the threshold for a target false alarm rate (0.66 for 5% on validation) if the team prefers fewer false alarms. |
| Prediction log | `inference.PredictionLog` | One json line per request: time, request id, source (api / lab / demo), model + version, P(fake), verdict, latency, upload sha256 / format / size / JPEG quality, serving-config hash and git commit (`inference.run_info`). Failed requests (400 / 413 / 415 / 503) are logged too. No pixels are stored, so no user photos are kept. |
| Model registry | `config.yaml > mlops.models` + `checkpoints/` on Drive | Version = first 12 hex of the checkpoint sha256, returned with every prediction. A real registry (for example MLflow) is planned. |
| Monitoring | `monitoring.drift_report`, `drift_over_time` | See section 4. |
| Promotion rule | `monitoring.promotion_decision` | See section 6. |

API (`uvicorn app.api:app`, the lab UI is at `/`):

- `GET /health` model status, JPEG codec, config hash and commit. Returns 200 once the deployed model is loaded, 503 before that (for a load balancer)
- `GET /api/models` model cards for the UI (role, AUROC from FINDINGS, status, version)
- `POST /api/analyze` several models on one upload, optional damage steps, returns verdicts, the 224 px model input, Grad-CAM and FFT images
- `POST /api/stress` P(fake) per model across a JPEG / resize / blur / noise / re-upload sweep
- `GET /api/samples` fixed gallery of held-out test images (seed 42) for demos, files via `GET /api/sample?id=...&kind=thumb|raw`
- `POST /predict?model=clip_aug&explain=true` with a `file` upload. Uses the deployed model unless `model` is given and never falls back to another one (503 while it loads). Returns JSON with `p_fake`, `verdict`, `model_version`, `latency_ms` (score only), `latency_total_ms` (with Grad-CAM), `input`, `config_sha`, `code` and an optional `gradcam_png_base64`.
- Bad input gets a clear error: 413 over 20 MB, 415 not an image, 400 bad damage steps (kinds jpeg / resize / blur / noise, bounded levels, at most 4), 422 threshold outside 0-1.

### Serving choices

- **Real-time vs batch.** Uploads need an answer in about a second, so we serve in real time. Re-scoring old images after a model update can run as a batch job with the same `Service` class.
- **CPU vs GPU.** ResNet-50 (25M parameters) is fine on CPU. CLIP ViT-L/14 (about 300M parameters in the image encoder) wants a GPU for real traffic. Measured on a T4 in notebook 09, end to end from the raw file: ResNet-50 + aug p50 19 ms / p95 36 ms (53 ms p95 with Grad-CAM), CLIP ViT-L/14 + aug p50 64 ms / p95 71 ms. A cheaper setup would run ResNet-50 + aug on CPU first and send only uncertain cases to CLIP.
- **Packaging (planned).** A Docker image with the repo, pinned package versions (including Pillow with libjpeg-turbo, section 3) and the checkpoints pulled at startup. Not built yet: today the service runs with `uvicorn` as in section 8. For more speed: export to ONNX / TorchScript, fp16 on GPU, and batch the requests.
- **Same code path.** The lab UI, the Gradio demo and the API all call `Service`, so what we demo is what we deploy.
- **Startup.** Models load in a background thread, cheapest first (ResNet, then DINOv2, then CLIP ViT-L, whose backbone is shared by CLIP and CLIP + aug). The UI shows each model's status while it loads. Endpoints are plain functions that FastAPI runs in a thread pool, so a long GPU call does not block `/health`.

## 3. What can go wrong (from our own results)

| Risk | Evidence | What we do |
|---|---|---|
| New generator not seen in training | ResNet fake accuracy on ADM 0.07, GLIDE 0.10, BigGAN 0.01 (nb 03) | Canary sets, retrain on new fakes |
| Uploads are compressed or resized | One JPEG 50 re-save: SD1.4 fake accuracy 0.96 -> 0.48 (nb 06) | Trained with augmentation (nb 08), monitor the upload JPEG quality |
| Format shortcut | Raw files are 100% separable by metadata (nb 02) | Always re-encode on input, monitor the format mix |
| Scores drift to "real" | Damage moves all scores down (nb 06) | PSI + fake-rate alerts, recalibrate the threshold |
| Training-serving skew from the image library | Conda's Pillow decodes JPEGs with libjpeg 9, Colab's with libjpeg-turbo. On 64 test images CLIP scores moved by 0.05 on average (up to 0.46) and 2-7% of the calls flipped. With libjpeg-turbo, 400 re-scored test images match the notebook scores within about 0.001 (CLIP 0.0009) with 99.5-100% the same call | Use the PyPI Pillow wheel (section 8), check the JPEG codec at startup (`inference.jpeg_backend`, shown in `/health` and as a UI warning) |
| Library import crash | In Anaconda on macOS, transformers 4.x imports TensorFlow while loading CLIP / DINOv2 and the process segfaults without an error | `app/common.py` sets `USE_TF=0` before anything loads transformers (the project only uses PyTorch) |
| Real photos unlike ImageNet called fake | 40 real web photos (yoga poses): called fake by CLIP + aug 18, CLIP 21, DINOv2 16, ResNet-50 + aug 4, ResNet-50 3 | Uncertain band and human review, add more varied real photos when retraining, ResNet-50 + aug as a cheap first opinion |
| Smooth real photos called fake | Grad-CAM errors on smooth surfaces (nb 04) | Uncertain band, human review |

## 4. Monitoring

Daily job over the prediction log (`drift_over_time`), per model:

Only real traffic counts: `monitoring.live_traffic` keeps `source == "api"` rows that were scored, and drops lab stress-test copies and failed requests. Each model is compared with its own reference scores. Running it every day (cron) and sending the alerts is planned.

1. **Score drift.** PSI of the live P(fake) distribution against a reference: that model's scores on our clean test set. Bins are quantiles of the reference. Below 0.1 is ok, 0.1 to 0.25 is a warning, above 0.25 is an alert. We also log the KS statistic.
2. **Share called fake.** An alert if it moves by more than 0.10 from the reference. We have no labels in production, so this is the most direct signal. A drop means new fakes are slipping through or uploads got more compressed (both seen in nb 06).
3. **Input mix.** The upload format mix (JPEG / PNG / WEBP) is compared with a reference and gives a warning at TV distance >= 0.2 (`mlops.drift.format_tv_warn`). A platform switching to WEBP would change what the model sees. Size and JPEG quality are logged per request, checking them automatically is planned.
4. **Canary sets (early warning, planned).** Every month, generate about 500 fakes with the newest public generators, add 500 fresh real photos, and score them with the same pipeline. If AUROC on a canary falls below 0.75, retrain. Problem 2 (nb 07) is a first canary: the Problem 1a detectors still catch SDXL-Turbo and SD-Turbo fakes well (AUROC 0.94-0.98), but miss more SDXL-Turbo fakes (ResNet-50 catches 0.70 vs 0.81).
5. **Labelled sample (planned).** Moderators label about 1% of traffic, oversampling the uncertain band. This gives real accuracy, F1 and real/fake accuracy over time with `evaluate.compute_metrics`.
6. **Service health.** p95 of `latency_ms` / `latency_total_ms` and the error rate, both from the log (failed requests are logged), plus GPU memory.

Notebook 09 tests the drift rules on our saved scores. The reference is clean, and the "live" windows are our 13 degradation conditions and a stream where the fakes come from unseen generators. This shows which shifts the monitor would actually catch. Results:

- For CLIP + aug only blur 2 (warn) and noise 5 / 10 (alert, PSI 0.34 / 0.53) are flagged. Plain CLIP is flagged on 5 conditions, ResNet-50 on 10 of 13. Alarms follow score shifts, not accuracy: ResNet-50 + aug, the weakest on unseen generators (0.711), raises only 2 flags because its scores barely move.
- It can miss real quality loss: CLIP + aug at JPEG 50 stays ok (PSI 0.015) while mean unseen AUROC drops 0.834 to 0.738. This is why the plan keeps the labelled sample and canary sets.
- New generators can be seen without labels, but only when they are a large part of the traffic. In nb 09 the live window is half fakes, all from one generator (and `min_window` 100): SD1.5 stays ok and every other generator alerts, mostly because the share called fake drops (ADM 0.12, BigGAN 0.13 vs 0.47 for SD1.4 traffic). An alert is not always a failure: Wukong alerts although CLIP + aug still separates it well (AUROC 0.924).
- With realistic traffic it is much weaker. Replacing 5% or 10% of the SD1.4 fakes with new-generator fakes keeps every generator ok (only BigGAN at 10%). Alerts start at 25% for ADM, BigGAN, VQDM and GLIDE and at 50% for Midjourney and Wukong (same saved scores, `monitoring.drift_report`). So small or slow shifts need the canary sets.

## 5. Retraining plan

Triggers (any one):

- a drift alert two days in a row that is not explained by a known traffic change
- canary AUROC < 0.75, or a drop of more than 0.05 since the last release
- the labelled sample shows real or fake accuracy more than 0.10 below the deployed model's benchmark level for 2 weeks (CLIP + aug: real 0.93, SD1.4 fakes 0.93, all 8 generators 0.55). A fixed bar like 0.7 would fire on day one
- a scheduled quarterly retrain even without alerts, since new generators keep coming out

Pipeline (the notebooks we already have, run in order):

1. Add the new fakes (canary + labelled misses) and new real photos to the manifest. Use the same preprocessing (`process_file`) and the same leakage checks (md5 + pHash, nb 01).
2. Retrain with augmentation (nb 08): random resize, blur, JPEG; ResNet fine-tune; CLIP features + logistic regression.
3. Evaluate on the fixed benchmark: 8 GenImage generators x 14 conditions (nb 06 / 08), plus all canary sets. Same metrics as always (`src/evaluate.py`), bootstrap CIs (`src/stats.py`).
4. Apply the promotion rule (section 6). If it passes, run the candidate in shadow mode for a week (planned): it scores live traffic but its answers are only logged.
5. Promote by switching `mlops.deployed` in the config. Keep the old checkpoint for rollback.

## 6. Promotion rule (deployed model vs candidate)

`monitoring.promotion_decision`, thresholds in `config.yaml > mlops.promotion`. A candidate replaces the deployed model only if every check of **one** path passes:

- **Accuracy path** (better on new generators): mean unseen AUROC up by at least 0.01, and the 95% CI lower bound of the paired bootstrap gain above 0 (`stats.paired_diff_table`)
- **Robustness path** (about as good clean, clearly better after a re-upload): clean mean unseen AUROC down by at most 0.01, and mean unseen AUROC under the "social" re-upload (resize 0.75 + JPEG 75) up by at least 0.02
- **Both paths:** SD1.4 (seen) AUROC down by at most 0.01, the worst of the 14 conditions (mean unseen AUROC) down by at most 0.02, p95 latency under 500 ms

Result on our own models (nb 06 / 08 scores, nb 09 latency):

| Candidate vs current | Clean unseen gain [CI low] | Re-upload gain | SD1.4 | Worst condition | Result |
|---|---|---|---|---|---|
| CLIP + aug vs CLIP | -0.005 [-0.011] | +0.043 | 0.985 -> 0.979 | 0.719 -> 0.737 | **promote** (robustness path) |
| ResNet-50 + aug vs ResNet-50 | -0.017 [-0.024] | +0.021 | 0.991 -> 0.986 | 0.619 -> 0.694 | stay (clean drop 0.017 > 0.01) |

The nb 09 Colab run used the first version of the rule (accuracy path only), where neither model passed. The robustness path was added afterwards and checked on the same saved scores. **For the team to confirm:** deploy CLIP + aug as above, or plain CLIP if clean accuracy matters most (it wins by 0.005).

## 7. Versioning and reproducibility

- **Data.** Manifests (`processed_index.csv`, `splits.csv`) with md5 and pHash per image, plus sampling seed 42. Using the manifest hash as a dataset version is planned.
- **Code.** Git commit, written into every log line (`code`). Notebooks only call `src/`.
- **Environment.** `requirements.txt` has lower bounds only. Two things matter: the JPEG codec (libjpeg-turbo, like Colab, checked at startup) and scikit-learn for the `.joblib` probes (trained with 1.6.1; newer versions load them with a warning, and the 400-image check matched). Pinning everything in a Docker image is planned.
- **Config.** `config.yaml` is in git. A hash of the serving part (preprocessing + `mlops`) is written into every log line (`config_sha`).
- **Models.** Checkpoint sha256 (`model_version` in every response and log line). `best.pt` stores epoch and val AUROC.
- **Metrics.** The results CSVs per model x generator x condition, kept per release.

So a logged prediction can be traced to the exact checkpoint, serving config and code commit, and from the checkpoint to the notebook run and manifests that trained it.

## 8. How to run

Local (needs the `genimage_project` folder, for example via Google Drive for Desktop):

```bash
pip install -r requirements.txt
pip install --force-reinstall --no-deps pillow   # Anaconda only: get the PyPI wheel with libjpeg-turbo
GENIMAGE_PROJECT_ROOT="/path/to/genimage_project" uvicorn app.api:app --port 8000
```

The second line matters in Anaconda: conda's Pillow already satisfies `requirements.txt` but decodes JPEGs differently from Colab, which shifts CLIP scores (section 3). The server prints a warning, and the lab shows one, if the codec is wrong. Set `GENIMAGE_NO_LOG=1` to test without writing prediction logs to the shared folder.

Then open http://localhost:8000 for the Forensics Lab:

- **Model cards (left):** switch any of the 5 trained models on or off, grouped as Problem 1a and Problem 1b with the champion / challenger roles. The deployed model is selected by default and marked DEPLOYED. Each card shows its test AUROC from FINDINGS and its load status.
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

Colab: notebook 09 loads the checkpoints from Drive, measures latency, runs the monitoring analysis and starts the Gradio demo with a public `gradio.live` link. Its setup cell checks out `BRANCH` (set it to `main` after PR #4 is merged).

## References

- Gradio (gradio.app), FastAPI (fastapi.tiangolo.com), used as libraries
- Yurdakul 2018, Statistical properties of the population stability index (PSI thresholds 0.1 / 0.25)
- Wang et al. 2020, arXiv 1912.11035 (augmentation for retraining)
- Grommelt et al. 2024, arXiv 2403.17608 (format bias, why we re-encode on input)
- Selvaraju et al. 2017, Grad-CAM, arXiv 1610.02391
- Sculley et al. 2015, Hidden Technical Debt in Machine Learning Systems (monitoring and versioning ideas)
