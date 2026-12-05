# CARSPINN | Quantitative CARS-to-Raman recovery

> **Development disclosure.** I published this project after the experiments. I did not upload its code and results to GitHub as the work progressed. I used AI-assisted programming. My responsibilities included manually checking the implementation, analyzing the results, correcting the workflow and reviewing the physical model.

A coherent anti-Stokes Raman scattering (CARS) cube is fast to acquire, but its intensities mix the resonant response with a nonresonant background. A retrieval model trained on independently min–max-normalized spectra can recover peak shapes while losing the amplitude differences needed to compare pixels. This research extension of [RamPINN](https://github.com/RamPINN/rampinn) asks how much of that quantitative information can be recovered at low signal levels.

The 1D pipeline combines a physical synthetic generator, a scale-equivariant wrapper around the upstream network, and a padded Kramers–Kronig loss that couples the recovered Raman spectrum to the estimated background. The (2+1)D variant uses neighboring pixels as well as the spectral dimension. The original min–max pipeline remains available as a comparison.

I worked on the computational pipeline as a visiting researcher in Prof. Ji-Xin Cheng’s group at Boston University. The lab acquired the measured cell cube. My work covered the synthetic generator, amplitude-preserving model and loss, empirical noise models and the spatial–spectral evaluation.

## Results

| Setting | Saved result | Interpretation |
| --- | --- | --- |
| 1D, known-truth amplitude ladder | Recovered / true band amplitudes of 0.57, 0.93, 1.12 and 1.05 at relative susceptibilities of 0.005, 0.01, 0.02 and 0.03 | The weakest signal is substantially underestimated. |
| 1D, measured cell cube | In-cell pixel noise about 2.2× the KK+PEC reference | The Raman signal in the measured cube has no independent ground truth. |
| First spatial–spectral checkpoint, measured cell cube | Relative pixel noise 0.23× inside cells and 0.09× in the background. Bright-spot half-radius 3.9 px versus 2.1 px for KK+PEC. | Lower apparent noise came with spatial smoothing. A later resolution-matched comparison favored the blurred KK+PEC baseline on contrast-to-noise. |

![Amplitude-recovery ladder for the low-signal CARS experiments](report/figures/stage2_param_ladder.png)

[Band-amplitude values](results/band-amplitude-ladder.csv)

## Run and inspect

```bash
python -m pip install -r requirements.txt
python machine_config.py
python -m pytest -q tests rampinn3d/tests
```

`generate_lowsnr_splits.py` generates seeded synthetic CARS/Raman pairs. The geometry, noise models and physical units are defined in `data_generation.py` and `real_noise_bank.py`. The train and inference entry points read paths and device selections from `machine_config.py`, with `RAMPINN_SYNTHETIC_DIR`, `RAMPINN_REAL_DIR` and `RAMPINN_DEVICE` available as environment overrides. The tests cover the generator, amplitude scaling, physical loss, and spatial–spectral wiring. The notebooks and [technical report](report/CARSPINN_Report.tex) document the training and evaluation paths. The measured-cell runs require their corresponding source cube and checkpoints.

This is a research extension of the [original RamPINN project](https://arxiv.org/abs/2510.06020). The upstream model implementation and [MIT notice](LICENSE) are retained.
