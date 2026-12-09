# Detecting AI-generated images on GenImage

UChicago MSADS, Advanced Computer Vision (ADSP 31023), team project.

## What this is

Problem 1 is detection: is an image real or AI-generated?

- 1a, unseen generators: we train on Stable Diffusion 1.4 images only and test on all 8 generators in GenImage. We compare a fine-tuned ResNet-50 against frozen CLIP and DINOv2 features with a linear classifier on top, using AUROC per generator.
- 1b, damaged images: we test the same detectors on JPEG-compressed, resized, blurred and noisy images, then retrain them with augmentation.

Problem 2 is generation: two text-to-image models (SDXL-Turbo vs SD-Turbo) make fakes from the same prompts, compared on realism (KID), prompt match (CLIP), speed, and whether the Problem 1 detectors catch them.

## Data and why we sample it

GenImage (Zhu et al. 2023) has real ImageNet photos plus fakes from 8 generators: SD1.4, SD1.5, Midjourney, Wukong, ADM, GLIDE, VQDM and BigGAN. It's about 656 GB of split zip files. That doesn't fit on Colab's disk or in our Drive, so we leave the zips on Drive and use 7z to pull out only the files we sample:

- SD1.4 train pool: 5000 real + 5000 fake
- test: 500 real + 500 fake for each of the 8 generators

That's 18,000 images, about 5 GB. We also check for leakage between train and test by filename and by image hash. Details are in [docs/DATA.md](docs/DATA.md).

## The bias we found

In GenImage every real image is a JPEG and every fake is a PNG at a fixed size per generator. This was pointed out by Grommelt et al. 2024. A model can just learn "JPEG means real" and never look at the actual image.

We checked it ourselves. A small decision tree that only sees file metadata (format, width, height, file size, JPEG quality) gets 100% accuracy. So we preprocess every image the same way: RGB, center crop, resize to 224, save as JPEG quality 96. After that the same test drops to 50%, which is chance.

## How to run

All notebooks run on Google Colab. The first cell of each one does the setup:

- clones or pulls this repo
- mounts Drive
- installs only the packages that are missing (it doesn't touch Colab's torch, numpy and so on)
- sets the random seeds

One-time Drive setup:

1. Add a shortcut to the shared GenImage folder in your My Drive and name it `genimage`.
2. Notebook 01 writes everything to `MyDrive/genimage_project/`. Whoever ran it shares that folder with the team. Everyone else adds a shortcut to it named `genimage_project`, and can then start at notebook 02 or 03.

Paths are in [configs/config.yaml](configs/config.yaml) if your shortcuts have other names.

| Notebook | Runtime | What it does |
|---|---|---|
| [01_build_dataset](notebooks/01_build_dataset.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/01_build_dataset.ipynb) | CPU | lists the zips, samples, extracts the sample, checks for duplicates and leakage |
| [02_eda_and_preprocess](notebooks/02_eda_and_preprocess.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/02_eda_and_preprocess.ipynb) | CPU | EDA, bias checks, preprocessing, train/val/test split |
| [03_problem1_baselines](notebooks/03_problem1_baselines.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/03_problem1_baselines.ipynb) | T4 GPU | CLIP and DINOv2 linear probes vs ResNet-50, results per generator |
| [04_problem1_gradcam](notebooks/04_problem1_gradcam.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/04_problem1_gradcam.ipynb) | T4 GPU | Grad-CAM heatmaps for the ResNet-50, bootstrap confidence intervals for the Problem 1 AUROCs |
| [05_raw_vs_processed](notebooks/05_raw_vs_processed.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/05_raw_vs_processed.ipynb) | T4 GPU | trains the same ResNet-50 on the raw files (original formats and sizes) and tests it on raw and processed images |
| [06_problem1b_degradation](notebooks/06_problem1b_degradation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/06_problem1b_degradation.ipynb) | T4 GPU | scores the 3 Problem 1 models on JPEG-compressed, resized, blurred and noisy test images |
| [07_problem2_generation](notebooks/07_problem2_generation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/07_problem2_generation.ipynb) | T4 GPU | makes 500 images each with SDXL-Turbo and SD-Turbo, compares realism, prompt match, speed and detectability |
| [08_problem1b_augmentation](notebooks/08_problem1b_augmentation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/08_problem1b_augmentation.ipynb) | T4 GPU | retrains ResNet-50 and the CLIP probe on JPEG / resized / blurred images and reruns the damage tests |
| [09_mlops_monitoring_demo](notebooks/09_mlops_monitoring_demo.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devanshu1503/CV_project_genimage-detection/blob/main/notebooks/09_mlops_monitoring_demo.ipynb) | T4 GPU | latency, drift monitor on our saved scores, promotion rule, Gradio demo with a public link |

For notebooks 03-09, pick Runtime > Change runtime type > T4 GPU first.

Everything is resumable. If Colab disconnects, run all again and finished steps get skipped. ResNet training continues from its last checkpoint.

## Colab + Drive rules

Colab uploads Drive writes in the background, and a new session can miss files the old one wrote.

- Don't use "Disconnect and delete runtime" while files are being written to Drive.
- If something hangs, use Runtime > Interrupt execution instead.
- Run the last cell of each notebook ("Run before closing the tab") before you close the tab.
- If files seem to be missing, open Drive in the browser and look for duplicate folders with the same name (for example two `raw_subset/` folders). Merge them by hand, because Colab can't see the duplicates.

## Repo layout

```
configs/config.yaml   all paths, sample sizes and hyperparameters
src/                  the actual code, the notebooks just call it
app/                  FastAPI server + Forensics Lab UI (api.py, static/), Gradio demo (demo.py), see docs/MLOPS.md
notebooks/            01-09 (clean, no outputs)
executed_notebooks/   our Colab runs with outputs
tests/                pytest, runs locally without the data
docs/                 DATA.md, FINDINGS.md, NEXT_STEPS.md, PROJECT_CONTEXT.md, MLOPS.md
```

To run the tests locally: `pip install -r requirements.txt`, then `python -m pytest -q`.

To run the Forensics Lab UI locally: `GENIMAGE_PROJECT_ROOT=/path/to/genimage_project uvicorn app.api:app --port 8000`, then open http://localhost:8000. The project root is the shared Drive folder, for example via Google Drive for Desktop. See [docs/MLOPS.md](docs/MLOPS.md#8-how-to-run).

## Status

- Notebook 01 (dataset) and notebook 02 (EDA + preprocessing) are done.
- Notebook 03 (Problem 1a baselines) is done. Mean AUROC on the 7 unseen generators: CLIP + LR 0.839, ResNet-50 0.728, DINOv2 + LR 0.707.
- Notebook 04 (Problem 1a, Grad-CAM + confidence intervals) is done. CLIP's lead on unseen generators is significant (+0.111, 95% CI [0.100, 0.123]).
- Notebook 05 (raw vs processed) is done. Trained on the raw files the ResNet-50 scores AUROC 1.000 on SD1.4, but only 0.887 once format and size are matched.
- Notebook 06 (Problem 1b, degradation tests) is done. AUROC holds up, but at the 0.5 cutoff a JPEG 50 re-save drops ResNet-50's fake accuracy on SD1.4 from 0.96 to 0.48.
- Notebook 07 (Problem 2, generation) is done. SDXL-Turbo follows prompts better (CLIP class top-1 0.876 vs 0.808) and its fakes are harder to catch, SD-Turbo is 2.3x faster with similar realism (KID).
- Notebook 08 (Problem 1b, augmentation retraining) is done. ResNet-50 + augmentation catches 0.93 of SD1.4 fakes at JPEG 50 (0.48 before) and 0.91 with blur (0.26 before).
- All results are in [docs/FINDINGS.md](docs/FINDINGS.md).
- MLOps: deployment design, monitoring and retraining plan in [docs/MLOPS.md](docs/MLOPS.md). Code in `src/inference.py`, `src/monitoring.py` and `app/` (FastAPI + the Forensics Lab UI). Notebook 09 is done: T4 latency ResNet-50 + aug 19 ms, CLIP + aug 64 ms (p50); the drift monitor flags big shifts (new generators, noise) but not small ones. The proposed deployed model, CLIP + aug, passes the robustness path of the promotion rule.
- Next up: the team confirms the deployed model (docs/MLOPS.md section 6), report and slides. See [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md).

Notebooks 06 and 08 were called problem2 before Problem 2 became generation. Their Drive output folders keep the old names (`results/problem2/`, `results/problem2b/`, `checkpoints/problem2b/`, `features/problem2/`, `features/problem2b/`) so the saved runs still load.

## Team

- Mahima Goyal
- Devanshu Khadka
- Sadaf Khan
- Sameeksha Kini
- Anuradha Rakh

## References

- Zhu et al. 2023, GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image, arXiv 2306.08571
- Grommelt et al. 2024, Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets, arXiv 2403.17608
- Ojha et al. 2023, Towards Universal Fake Image Detectors that Generalize Across Generative Models, arXiv 2302.10174
- Sauer et al. 2023, Adversarial Diffusion Distillation (SDXL-Turbo, SD-Turbo), arXiv 2311.17042
- Heusel et al. 2017, FID, arXiv 1706.08500; Binkowski et al. 2018, KID, arXiv 1801.01401
- Hessel et al. 2021, CLIPScore, arXiv 2104.08718
- Selvaraju et al. 2017, Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization, arXiv 1610.02391
- Wang et al. 2020, CNN-generated images are surprisingly easy to spot... for now, arXiv 1912.11035
- Frank et al. 2020, Leveraging Frequency Analysis for Deep Fake Image Recognition, arXiv 2003.08685
- He et al. 2016 (ResNet), arXiv 1512.03385
- Radford et al. 2021 (CLIP), arXiv 2103.00020
- Oquab et al. 2023 (DINOv2), arXiv 2304.07193
