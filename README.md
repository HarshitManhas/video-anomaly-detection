# Video Anomaly Detection on UCSD Ped2

**How well can a model trained on ordinary pedestrian traffic recognize a surprising frame?**

[Open the live dashboard](https://ped2-anomaly-lab.vercel.app/) · [Run in Google Colab](https://colab.research.google.com/github/HarshitManhas/video-anomaly-detection/blob/main/Project_2_Ped2.ipynb) · [Architecture](#architecture) · [Reference results](#reference-results) · [Run locally](#run-locally) · [Try the viewer](#try-the-viewer)

In test clip 02, a cyclist crosses a pedestrian walkway. The highest Mamba score in the reference run occurs at frame 170, inside the annotated event. In clip 12, the highest score comes at frame 32, well before the event begins at frame 88. These clips show why a forecast error needs interpretation.

## Live dashboard

[Explore all 12 test clips](https://ped2-anomaly-lab.vercel.app/). The public demo plays motion maps derived from changes between frames. Brighter cells indicate more movement. The outline shows the largest current error for the selected method. Use **Jump to peak** to compare clips 02 and 12. Change the cutoff to see how the false alarm rate and recall change.

The site serves precomputed results. [Download weights and results](https://ped2-anomaly-lab.vercel.app/results.zip) and extract the archive in the project root to use the prediction script without training. The ZIP includes the CNN, all four temporal models, thresholds and per-frame scores. The [live metrics](https://ped2-anomaly-lab.vercel.app/metrics.csv) come from the site's own CPU training run and may differ slightly from the earlier reference experiment below. The offline viewer uses the original footage from the separately downloaded dataset.

## Google Colab

Open the [notebook](https://colab.research.google.com/github/HarshitManhas/video-anomaly-detection/blob/main/Project_2_Ped2.ipynb) and choose **Runtime → Run all**. It downloads a checksum-verified 102 MB archive, trains four forecasters and a CNN, evaluates the models and exports `ped2_results.zip`. Set `UPLOAD = True` in the final code cell to review your own short video. Use footage you have permission to process.

The repository contains source code, an unexecuted notebook and the original run's [metrics](reference/metrics.csv) and [thresholds](reference/thresholds.json). Training generates the weights and per-frame scores. The video and interactive viewer are generated locally from the dataset.

## Architecture

```mermaid
flowchart TD
    A[Grayscale frames] --> B[Background difference and two motion channels]
    B --> C[CNN autoencoder trained on normal frames]
    C --> D[4 x 6 grid with 16 features per cell]
    D --> E[Six prior observations at each position]
    E --> F[RNN]
    E --> G[LSTM]
    E --> H[Transformer]
    E --> I[Mamba]
    F & G & H & I --> J[Next-feature prediction error per cell]
    J --> K[Average the two largest errors]
    K --> L[Trailing five-frame mean and alert]
```

Each model predicts the next observation from the previous six. No anomaly labels enter the loss. The CNN, background image and normalization statistics come from training clips 01–12. Training windows advance by three frames. Evaluation advances one frame at a time and resets the history at each clip boundary.

The four forecasters share a hidden width of 24 and a linear prediction head design. The Transformer uses four attention heads. The educational Mamba block uses a causal convolution and an explicit selective scan with four state dimensions per channel.

| Clips | Purpose |
| --- | --- |
| Normal 01–12 | Fit the CNN and four sequence models |
| Normal 13–14 | Choose each forecaster's checkpoint by validation MSE |
| Normal 15–16 | Set a separate 95th percentile cutoff for each method |
| Test 01–12 | Evaluate frame scores against the supplied annotations |

## Reference results

The original CPU experiment used seed 42 and five epochs per network. Of 1,938 scored frames, 1,606 (82.9%) were labeled anomalous and 332 normal. We excluded six warm-up frames per test clip. Scores were pooled across clips without per-test-video normalization. Adjacent frames are correlated.

| Method | AUROC | Average precision | Recall | Normal frames flagged |
| --- | ---: | ---: | ---: | ---: |
| Motion only | 0.764 | 0.938 | 100.0% | 310 / 332 |
| CNN + Persistence | 0.809 | 0.952 | 94.3% | 250 / 332 |
| CNN + RNN | 0.802 | 0.952 | 98.8% | 308 / 332 |
| CNN + LSTM | 0.820 | 0.956 | 98.7% | 300 / 332 |
| CNN + Transformer | 0.797 | 0.950 | 98.2% | 300 / 332 |
| CNN + Mamba | **0.835** | **0.962** | 97.6% | 253 / 332 |

**The main failure is calibration.** Mamba ranked frames best in this run. At its original cutoff, it flagged 1,567 of 1,606 anomalous frames and 253 of 332 normal frames. Doubling the threshold reduced false alarms to 9 but also reduced detections to 743. This second comparison is exploratory because it uses the same test observations.

Persistence simply repeats the last CNN representation. Its AUROC exceeded both the RNN and Transformer in this experiment. More seeds, diverse calibration footage and new test scenes would be needed to make a general claim. A high forecast error cannot establish danger or intent.

## Run locally

Use Python 3.12 with FFmpeg and ffprobe on your PATH. FFmpeg needs libx264 support for silent MP4 export.

```bash
git clone https://github.com/HarshitManhas/video-anomaly-detection.git
cd video-anomaly-detection
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
python viewer.py
```

On Windows use `.venv/Scripts/Activate.ps1` in PowerShell. Train first or extract the live results ZIP before running the tests, viewer or prediction script. The five tests check target timing, absence of future-frame leakage, minimum clip length, reported metrics and replay of all scored frames. The replay test requires the archive downloaded by training. The reference run used two CPU threads. Device and library differences may affect results.

## Try the viewer

1. Open the generated `Ped2_explorer.html` in your browser. The viewer embeds downscaled frames and scores for all 12 clips. No server is required.
2. Select **Mamba**, choose clip 02 and click **Jump to peak**. The outline marks the cell with the largest current error. The orange strip below the chart shows the dataset annotation.
3. Compare clip 12. Change the cutoff from 1× to 2× and watch the false alarm rate and recall.
4. Switch to **Persistence** and compare its timeline with the learned models.

The box is a coarse diagnostic on a 4 × 6 grid. It cannot reliably locate or track an object. Playback uses 12 fps. Frame numbers match the one-based annotations.

## Score a new video

```bash
python predict.py path/to/clip.mp4 --model Mamba --prefix review
```

This exports `review.csv` with all six scores and an alert column for the selected method, plus a silent `review.mp4`. The default limit is 600 frames. Use `--limit` for 7–3000 frames. The model was trained for one fixed camera. A different viewpoint, frame rate or lighting can cause continuous false alarms.

## Code guide

| File | Purpose |
| --- | --- |
| [Project_2_Ped2.ipynb](Project_2_Ped2.ipynb) | Self-contained Colab lab with plots and video export |
| [detector.py](detector.py) | Data loading, CNN, sequence models, calibration and scoring |
| [train.py](train.py) | Generate checkpoints, training history, thresholds, predictions and metrics |
| [predict.py](predict.py) | Score a new video and export an annotated MP4 and CSV |
| [viewer.py](viewer.py) | Build the offline viewer and an example MP4 |
| [test_detector.py](test_detector.py) | Five regression tests |

## Dataset and credits

V. Mahadevan, W. Li, V. Bhalodia and N. Vasconcelos. *Anomaly Detection in Crowded Scenes*. CVPR, 2010. [UCSD dataset page](https://www.svcl.ucsd.edu/projects/anomaly/) · [Ped2 JPEG archive](https://huggingface.co/datasets/123zdm/ped2_datasets) · [MNAD reference labels](https://github.com/cvlab-yonsei/MNAD/blob/master/data/frame_labels_ped2.npy).

All 2,010 labels matched the independent MNAD array in the reference run. The dataset is downloaded separately. Review the source usage terms before redistributing footage or generated previews.
