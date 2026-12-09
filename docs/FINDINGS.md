# Findings so far

Results from our Colab runs. The executed notebooks with all outputs are in [executed_notebooks/](../executed_notebooks/).

## Notebook 01: building the subset

- We read the full GenImage dataset (656 GB of split zips on Drive) in place with 7z, without extracting it.
- We sampled 18,000 images, 4.91 GB in total:
  - SD1.4 train pool: 5000 real + 5000 fake
  - test: 500 real + 500 fake for each of the 8 generators
- 0 corrupt files and 0 dropped files.
- 0 real filenames are shared across generators or between train and val, so we found no filename leakage.
- We found 2 near-duplicate pairs, both between SD1.4 and SD1.5 test fakes. They are probably the same prompt and seed, since SD1.5 is fine-tuned from SD1.4. Both are test images, so this isn't leakage and we kept them.
- Extraction from Drive took about 0.5 s/image with 4-6 parallel 7z workers, vs 1.4 s/image with 1 worker.
- When we deleted a Colab runtime mid-run, Drive sync lost some writes and the next session made a duplicate `raw_subset/` folder. We fixed it with `flush_drive()` at the end of every notebook and a rerun. The extraction is resumable, so the rerun only did the missing files.

## Notebook 02: EDA and preprocessing

- Format bias: all 9000 real images are JPEG (median quality 96) and all 9000 fakes are PNG.
- Size bias: every generator outputs one fixed size, while real images are mostly 500x375.

  | Generator | Size |
  |---|---|
  | SD1.4, SD1.5, Wukong | 512 |
  | Midjourney | 1024 |
  | ADM, GLIDE, VQDM | 256 |
  | BigGAN | 128 |

- Shortcut test on metadata only: a decision tree learned the rule "is_jpeg means real" and got 100% accuracy without looking at a single pixel.
- After our preprocessing (center crop, resize to 224, JPEG q96 for every image), the same test drops to 50%, which is chance.
  - With file size added it gets 52-56%. That's content-driven, because JPEG size depends on how smooth the image is.
- Pixel statistics: brightness differs only a little between real and fake (KS D = 0.079).
- Frequency spectra:
  - BigGAN shows a grid of FFT peaks, which are GAN upsampling artifacts.
  - GLIDE is smoother than real images.
  - SD1.4, SD1.5 and Wukong have extra high-frequency energy, and it survives preprocessing.
- Outliers: 149 tiny real images, 170 grayscale real images and 17 grayscale Midjourney images. We kept all of them.
- Splits:
  - train 4000 + 4000 (SD1.4)
  - val 1000 + 1000 (SD1.4)
  - test 500 + 500 for each of the 8 generators

## Notebook 03: Problem 1a baselines

All three models are trained on SD1.4 only. The table shows AUROC on each test set.

| Generator | ResNet-50 | CLIP ViT-L/14 + LR | DINOv2 ViT-B/14 + LR |
|---|---|---|---|
| SD1.4 (seen) | 0.991 | 0.985 | 0.935 |
| SD1.5 | 0.995 | 0.987 | 0.937 |
| Midjourney | 0.833 | 0.930 | 0.870 |
| Wukong | 0.989 | 0.946 | 0.914 |
| ADM | 0.624 | 0.756 | 0.526 |
| GLIDE | 0.615 | 0.871 | 0.721 |
| VQDM | 0.613 | 0.735 | 0.584 |
| BigGAN | 0.424 | 0.646 | 0.397 |
| Mean unseen (7) | 0.728 | 0.839 | 0.707 |

- On SD1.4 val, ResNet-50 got AUROC 0.993 and accuracy 0.968. Its val AUROC went up every epoch (0.985 -> 0.993), and the best was epoch 5. Each epoch took about 35 s on a T4.
- The linear probes both picked C = 0.01. On SD1.4 val, CLIP got AUROC 0.989 / accuracy 0.942 and DINOv2 got 0.937 / 0.858.
- All three models do well on SD1.4, SD1.5 and Wukong, which are similar latent diffusion models.
- The CLIP challenger generalizes best, beating the ResNet-50 champion by 0.11 mean unseen AUROC. DINOv2 is weakest overall.
- Real-image accuracy stays at 0.93-0.96 on every test set for ResNet and CLIP. The errors are fakes being called real.
- ResNet's accuracy on fakes collapses on unseen generators:

  | Generator | ResNet fake accuracy |
  |---|---|
  | ADM | 0.07 |
  | GLIDE | 0.10 |
  | VQDM | 0.11 |
  | BigGAN | 0.01 |
  | Midjourney | 0.45 |

- BigGAN AUROC is below 0.5 for ResNet and DINOv2. This is likely because the 128 px BigGAN images get upscaled (blurred) and lack the high-frequency traces the models learned from SD.

## Notebook 04: Grad-CAM and confidence intervals (Problem 1a)

Bootstrap 95% confidence intervals for the notebook 03 AUROCs (1000 resamples, reals and fakes resampled separately).

| Model | SD1.4 (seen) | Mean unseen (7) |
|---|---|---|
| ResNet-50 | 0.991 [0.985, 0.995] | 0.728 [0.716, 0.738] |
| CLIP ViT-L/14 + LR | 0.985 [0.978, 0.990] | 0.839 [0.830, 0.848] |
| DINOv2 ViT-B/14 + LR | 0.935 [0.919, 0.948] | 0.707 [0.696, 0.718] |

- Intervals are about ±0.01 on SD1.4, SD1.5 and Wukong, and up to ±0.035 on ADM, GLIDE, VQDM and BigGAN.
- The mean unseen intervals don't overlap, so the Problem 1 ranking is not test-set noise.
- BigGAN is below 0.5 for the whole interval for ResNet-50 (0.424 [0.391, 0.462]) and DINOv2 (0.397 [0.362, 0.433]). These models rank BigGAN fakes as more real than real photos.
- Paired tests (same resampled images for both models), CLIP minus ResNet-50:

  | Generator | Difference [95% CI] |
  |---|---|
  | SD1.4 (seen) | -0.006 [-0.013, 0.001], tied |
  | SD1.5 | -0.007, ResNet better |
  | Wukong | -0.043, ResNet better |
  | Midjourney | +0.097 |
  | VQDM | +0.122 |
  | ADM | +0.133 |
  | BigGAN | +0.222 |
  | GLIDE | +0.256 |
  | Mean unseen | +0.111 [0.100, 0.123] |

- CLIP beats DINOv2 on all 8 generators. ResNet-50 vs DINOv2 is mixed: ResNet is ahead on mean unseen (+0.020), DINOv2 on Midjourney and GLIDE.
- Grad-CAM (our own implementation, on `layer4[-1]`):
  - Fakes the ResNet catches (SD1.4, SD1.5, Wukong, Midjourney) give one compact blob in the middle of the image.
  - Missed ADM, GLIDE, VQDM and BigGAN fakes look like real photos to it, with no concentrated "fake" evidence at all.
  - 2 of the 4 most confident real-called-fake errors on SD1.4 are smooth surfaces (a yellow bowl, a cup of coffee). Smooth clean texture seems to be part of what it learned as "fake".
- Deletion test (blank 20% of a caught fake):
  - Blanking the heatmap region lowers P(fake) about 3x more than blanking a random box of the same size on the SD family (SD1.4 0.32 vs 0.11), and 2x on Midjourney. So the heatmaps point at what the model uses.
  - But SD1.4 fakes still score 0.66 with that region blanked. Most of the evidence is spread over the whole image, which fits the high-frequency finding from notebook 02.
  - Blanking 20% scattered single pixels instead drops SD1.4 fakes from 0.98 to 0.12. The ResNet is very sensitive to high-frequency disruption.

## Notebook 06: degradation tests (Problem 1b)

We scored the 3 Problem 1 models on 14 versions of the test sets: clean, JPEG quality 95/85/75/60/50, resize 0.5/0.75/1.5 (then back to 224), blur 1/2, noise 5/10, and "social" (resize 0.75 + JPEG 75). Real and fake images get the same damage. No retraining.

- The clean version matches notebook 03 within 0.0001 AUROC.
- AUROC on SD1.4 (seen) stays above 0.89 for every model and condition. ResNet-50 goes from 0.991 to 0.950 at JPEG 50.
- But the 0.5 cutoff breaks. Damage pushes every score towards "real":

  | SD1.4 fake accuracy | Clean | JPEG 50 | Blur 2 | Noise 10 |
  |---|---|---|---|---|
  | ResNet-50 | 0.96 | 0.48 | 0.26 | 0.13 |
  | CLIP + LR | 0.95 | 0.48 | 0.40 | 0.28 |

  Real accuracy stays at 0.95-1.0. So one JPEG re-save hides about half the fakes, while real photos are still called real.
- Mean unseen AUROC:

  | Model | Clean | JPEG 85 | JPEG 50 | Resize 1.5 | Blur 2 | Noise 10 | Social |
  |---|---|---|---|---|---|---|---|
  | ResNet-50 | 0.728 | 0.729 | 0.688 | 0.619 | 0.650 | 0.727 | 0.681 |
  | CLIP + LR | 0.839 | 0.768 | 0.732 | 0.779 | 0.719 | 0.764 | 0.730 |
  | DINOv2 + LR | 0.707 | 0.674 | 0.680 | 0.692 | 0.684 | 0.621 | 0.681 |

- CLIP is still best on unseen generators under every condition, but it loses the most. Its lead over ResNet-50 shrinks from +0.111 to about +0.04. Most of the drop already happens at JPEG 85.
- ResNet-50 is hurt most by enlarging (resize 1.5: ADM 0.46, GLIDE 0.41, BigGAN 0.26). Upscaling smooths away the fine detail it relies on.
- DINOv2 changes least but starts lowest. Noise is its weak spot.
- ResNet-50 on BigGAN goes from 0.42 to 0.68 with noise 10. Noise removes the detail that made BigGAN look "extra real" to it.

## Notebook 08: augmentation retraining (Problem 1b)

We retrained ResNet-50 and the CLIP probe on damaged training images: each train image gets random resize (0.5-1.5x), blur (sigma 0.1-2) and JPEG (quality 60-100), each with 50% chance (idea from Wang et al. 2020). For ResNet the damage is new every time an image is loaded. For CLIP we damage each train image once, extract features, and refit the logistic regression. Val and test stay clean. Noise is not in the training damage, so the noise conditions test damage the models never saw. Then both were scored on the same 14 conditions as notebook 06.

- ResNet-50 + aug: best epoch 4, val AUROC 0.988. CLIP probe: best C = 10, val AUROC 0.984.
- The 0.5 cutoff problem from notebook 06 is mostly fixed:

  | SD1.4 fake accuracy | Clean | JPEG 50 | Blur 2 | Noise 10 |
  |---|---|---|---|---|
  | ResNet-50 | 0.96 | 0.48 | 0.26 | 0.13 |
  | ResNet-50 + aug | 0.96 | 0.93 | 0.91 | 0.53 |
  | CLIP + LR | 0.95 | 0.48 | 0.40 | 0.28 |
  | CLIP + LR + aug | 0.93 | 0.87 | 0.86 | 0.43 |

- Mean unseen AUROC:

  | Model | Clean | JPEG 85 | JPEG 50 | Resize 1.5 | Blur 2 | Noise 10 | Social |
  |---|---|---|---|---|---|---|---|
  | ResNet-50 | 0.728 | 0.729 | 0.688 | 0.619 | 0.650 | 0.727 | 0.681 |
  | ResNet-50 + aug | 0.711 | 0.718 | 0.706 | 0.701 | 0.694 | 0.705 | 0.702 |
  | CLIP + LR | 0.839 | 0.768 | 0.732 | 0.779 | 0.719 | 0.764 | 0.730 |
  | CLIP + LR + aug | 0.834 | 0.807 | 0.738 | 0.817 | 0.737 | 0.758 | 0.773 |

- ResNet-50 + aug stays around 0.70 on unseen generators under every damage (it fell to 0.62-0.65 on resize and blur before). CLIP gains 0.04-0.08 on resize, blur and mild JPEG, but almost nothing at JPEG 50.
- Noise was not trained on but still helped a bit (ResNet fake accuracy at noise 5: 0.44 to 0.82). At noise 10 both models still miss many fakes, and noise AUROC on unseen generators did not improve.
- Costs: clean results dip a little (mean unseen AUROC: ResNet 0.728 to 0.711, CLIP 0.839 to 0.834). ResNet real accuracy on SD1.4 goes from 0.95 to 0.91. The old models looked good on real photos under damage partly because they called almost everything real.
- Augmentation does not help with new generators. On clean images ResNet + aug is still near chance on ADM (0.55), GLIDE (0.64), VQDM (0.56) and BigGAN (0.51). CLIP + aug is still the better model there (mean unseen 0.834 vs 0.711).
- ResNet + aug is the most stable on SD1.4 (the seen generator), CLIP + aug is best on unseen ones.
- One training run, no confidence intervals for these differences. Differences of 0.04 or more are probably real, smaller ones are not checked.
- Code: `RandomDegrade` (the augmentation) is defined in the notebook. Outputs are in `results/problem2b/`, `checkpoints/problem2b/` and `figures/08_*`.
  
## 05 Raw vs processed training
*   Setup: in the raw training pool every real is a JPEG (4000) and every fake is a PNG (4000). Fakes are all 512 x 512, reals range from 39 to 3543 px wide (median 500 x 375). So both file format and image size give the label away.
*   Training: the raw model reached val AUROC 0.9997 at epoch 4 (best epoch, 5 epochs, about 90 s each). Notebook 03's processed model reached 0.9933 (best epoch 5). Raw images are the easier task.
*   Raw model on the raw test set: SD1.4 AUROC 1.000, fake accuracy 0.994, real accuracy 0.988. Mean unseen AUROC is 0.913, but fake accuracy at 0.5 on unseen generators is only 0.585.
*   The file format alone is not the main shortcut. With the fakes re-saved as JPEG q96 (still raw sizes), SD1.4 AUROC only goes from 1.000 to 0.996 (fake accuracy 0.994 to 0.950) and mean unseen AUROC from 0.913 to 0.900.
*   Most of the drop comes with the processed images (center crop, resize to 224, JPEG q96): SD1.4 AUROC 0.887, fake accuracy 0.718, real accuracy 0.896. Raw minus processed AUROC for the raw model is +0.113 on SD1.4 (95% CI 0.093 to 0.134) and +0.147 on mean unseen (0.136 to 0.157). We cannot separate image size from the resizing step itself with this design.
*   Processed model on the raw test set: SD1.4 AUROC 0.961 vs 0.991 on processed (raw minus processed -0.030, CI -0.041 to -0.020). Fake accuracy at 0.5 falls from 0.960 to 0.590 while real accuracy stays at 0.992, so scores shift towards real, like the threshold problem in notebook 06. Unseen generators are actually easier on raw for this model (mean AUROC 0.791 vs 0.728, +0.064, CI 0.054 to 0.074) but fake accuracy there is only 0.207.
*   Raw vs processed model on the processed test set: the raw model is worse on SD1.4 (AUROC 0.887 vs 0.991, diff -0.104, CI -0.124 to -0.085) and better on mean unseen (0.766 vs 0.728, +0.039, CI 0.027 to 0.051). Per generator it is better on ADM, GLIDE, VQDM and BigGAN and worse on the SD family, Wukong and Midjourney. We did not test why.
*   BigGAN (128 px) is the weak case for the raw model on the raw test set (AUROC about 0.68, vs about 0.89 for the processed model). The processed model is below chance on processed BigGAN (about 0.43). This fits a size effect, but we have not tested it.
*   Takeaway: raw SD1.4 results (AUROC 1.000) overstate the detector, since the same model gets 0.887 once the format and size differences are removed. In our run most of the loss came from the crop and resize step, not from the PNG vs JPEG label.
*   Caveats: one training run per model, so the unseen-generator differences of about 0.04 have not been checked across seeds. Raw BigGAN images are zero-padded by the center crop. Processing also changes how the fakes are resampled, so "size" here means the whole crop and resize step.

## Notebook 07: image generation (Problem 2)

SDXL-Turbo vs SD-Turbo, both 1-step distilled diffusion models used as released. Same 500 ImageNet-class prompts ("a photo of a {class}") and seeds for both, images processed like the reals (crop, 224, JPEG q96), compared against 1000 real test photos.

- Generation: 500 images per model from the same 500 prompts and seeds, 0 flat/black images, all 512 px.
- Speed and memory (T4, fp16, 1 step, batch 1): SD-Turbo 0.32 s/image and 3.0 GB, SDXL-Turbo 0.73 s/image and 7.5 GB. SD-Turbo is 2.3x faster with 40% of the memory.
- Realism (KID x1000 vs 1000 real test photos, lower = more real): SD-Turbo 5.3 ± 1.6, SDXL-Turbo 8.2 ± 2.4, real vs real 0.0 ± 0.6. SD-Turbo is slightly closer to the real photos, but the error bars overlap, so realism is roughly a tie. One untested guess: SDXL-Turbo images look polished and stock-photo like, while ImageNet photos are everyday amateur shots.
- FID is not usable here: real vs real came out at 111, worse than both generators (96). FID is biased at 500 images and the floor used different sample sizes (500 vs 500 instead of 1000 vs 500), so we report KID instead.
- Prompt match: SDXL-Turbo is better on every measure. CLIP score 28.5 vs 27.5, class top-1 0.876 vs 0.808, top-5 0.988 vs 0.958. Paired differences (same prompts): +1.0 [0.8, 1.2], +0.068 [0.034, 0.104], +0.030 [0.014, 0.048], all significant.
- Worst prompt matches: SDXL-Turbo's misses are near misses (patas -> dhole, ladle -> wooden spoon). SD-Turbo's misses are the wrong object or a painting-like image (slot -> tobacco shop, admiral butterfly -> mud turtle).
- Detectability: both are easy for the Problem 1 detectors (AUROC 0.94-0.98), much easier than ADM, GLIDE, VQDM or BigGAN. Both Turbo models come from the Stable Diffusion family, so the SD fingerprint learned in Problem 1 still works.
- But SDXL-Turbo fakes get through more often: ResNet-50 catches 0.70 [0.66, 0.74] vs 0.81 [0.78, 0.84] for SD-Turbo (no overlap). CLIP probe catches 0.89 [0.86, 0.91] vs 0.94 [0.91, 0.96].
- Champion: SDXL-Turbo, for better prompt following and fakes that are harder to catch. Challenger: SD-Turbo, 2x faster, a third of the memory, similar realism.
- Caveats: one run, 500 images per model, no human ratings. CLIP is used both to score prompt match and as one of the detectors, so CLIP-based numbers can favour images CLIP likes.

## Notebook 09: MLOps checks

- Latency on a T4, raw file in, verdict out (50 test files): ResNet-50 + aug p50 18.8 ms / p95 35.7 ms, with Grad-CAM 40.6 / 53.3 ms. CLIP ViT-L/14 + LR + aug 63.5 / 70.9 ms.
- Drift monitor (PSI + share called fake) on the nb 06 / 08 damage: CLIP + aug is only flagged on blur 2 and noise 5 / 10. Plain CLIP is flagged on 5 conditions, ResNet-50 on 10 of 13. Alarms follow score shifts, not accuracy: ResNet-50 + aug, the weakest on unseen generators, raises only 2.
- The monitor misses some quality loss: CLIP + aug at JPEG 50 stays ok while mean unseen AUROC drops from 0.834 to 0.738.
- New generators trigger the monitor without labels: every generator except SD1.5 raises an alert against SD1.4 traffic. The share called fake drops to 0.12 (ADM), 0.13 (BigGAN), 0.15 (VQDM) vs 0.47 on SD1.4.
- That new-generator test is generous (half of the live window are fakes from one generator). In a realistic mix where 5% or 10% of the fakes come from a new generator, the monitor stays ok for every generator (only BigGAN alerts at 10%). Alerts start at 25% for ADM, BigGAN, VQDM and GLIDE and at 50% for Midjourney and Wukong. Small shifts need the canary sets.
- Promotion rule: neither + aug model beats its baseline on clean mean unseen AUROC (CLIP -0.005, CI low -0.011; ResNet -0.017, CI low -0.024). They win under damage instead. A robustness path was added to the rule after the run (clean drop at most 0.01 and re-upload gain at least 0.02): on the same saved scores CLIP + aug passes it (clean -0.005, re-upload +0.043), ResNet-50 + aug does not (clean -0.017).
- Gradio demo with a public share link worked, demo predictions were logged (hashes and scores only).

## Serving checks (local, Forensics Lab)

- The app reproduces the notebook scores: 400 test images (25 real + 25 fake per generator) re-scored from their original files match the saved scores within about 0.001 on average, with 100% the same real/fake call (plain CLIP 99.5%, 2 images sit at 0.5).
- That only held after fixing a decoder mismatch: conda's Pillow decodes JPEGs with libjpeg 9, Colab's with libjpeg-turbo. Pixels differ by about 1 level and CLIP scores moved by 0.05 on average (2-7% of real/fake calls flipped, depending on the model). The app now checks the codec at startup.
- Real photos from outside ImageNet: on 40 web yoga photos, real photos called fake at 0.5: ResNet-50 3/40, ResNet-50 + aug 4/40, DINOv2 16/40, CLIP + aug 18/40, CLIP 21/40. The CLIP models, best on new generators, raise many false alarms on real photos that do not look like ImageNet.
