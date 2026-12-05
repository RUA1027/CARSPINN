# CARSPINN | Quantitative CARS-to-Raman recovery

> **Development disclosure.** I published this project after the experiments. I did not upload its code and results to GitHub as the work progressed. I used AI-assisted programming. My responsibilities included manually checking the implementation, analyzing the results, correcting the workflow and reviewing the physical model.

In a CARS microscope, a weak molecular resonance interferes with a much stronger nonresonant background. On the lab's cell sample the main spectral band was about 1% of the background. A useful reconstruction should locate the band and preserve its amplitude from pixel to pixel. An error at the second step can make two cells with different signals look equally bright.

I worked on this inversion as a visiting researcher in Prof. Ji-Xin Cheng's group at Boston University. The group acquired the cell and DMSO spectra. I built the physical data generator, adapted the published RamPINN network, measured the noise in the cell cube and evaluated what the spatial model gained and lost. [RamPINN paper](https://arxiv.org/abs/2510.06020) · [Upstream implementation](https://github.com/RamPINN/rampinn)

## Recovering amplitudes on a common scale

On one early synthetic test, the released model trained with only the Kramers–Kronig constraint produced an almost flat Raman spectrum and still scored 22.5 dB PSNR. Most target channels were close to zero. The released preprocessing also scaled each input and label independently to the same range, erasing the brightness difference I wanted to measure. I kept the upstream 1D U-Net as a baseline and changed the generator, output units and loss together.

The generator draws one to six resonance lines across 200 spectral channels, with separate controls for resonance strength and illumination. It stores a clean spectrum and the true Raman and background amplitudes. In the model, both output heads see a spectrum divided by its mean intensity. Multiplying their outputs by the square root of that mean restores the field-amplitude scale. Within the model's positive-intensity range, multiplying the input intensity by four should double both outputs. That property can be tested before fitting any weights. The physical consistency loss uses the ratio of measured intensity to estimated background amplitude. A tapered extension limits ringing in the Hilbert transform at the ends of the spectrum. [Physical model](physical_model.py) · [Loss implementation](pi_losses.py)

![Training and inference paths for synthetic spectra, measured noise and the experimental cell cube](report/figures/reconstruction-pipeline.png)

The measured cube enters twice. Background tiles supply realistic noise for the synthetic training pairs. At inference, the model receives the full 400 × 400-pixel cube, with 200 spectral channels per pixel.

## What changes when neighboring pixels are available?

I extracted 37,512 background residual spectra. Their lag-one spectral correlation was 0.70. Residuals at neighboring pixels were correlated too, more strongly along x (0.67) than along y (0.48). Drawing an independent spectrum of noise at every pixel destroys that spatial structure. Feeding the spatial network contiguous noise patches preserved correlations of 0.65 and 0.43. Training and evaluation use separate spatial regions, and the scoring mask excludes pixels used for noise sampling. [Noise bank](real_noise_bank.py) · [Spatial sampling](rampinn3d/noise_field3d.py)

![Measured cell cube, noise-sampling tiles, reference band map and spectral autocorrelation](report/figures/data_overview.png)

The outlined tiles in the first panel supply the noise samples. The band map and the cell/background spectra come from the per-pixel Kramers–Kronig retrieval with phase-error correction (KK+PEC). This provides a common reference on the measured sample, where the true Raman spectrum is unknown.

## How much signal did the models recover?

On 1,000 synthetic spectra with parametric noise, the 1D model's predicted integral tracked the true Raman integral with slope 0.745. The left panel plots that integral against the simulated concentration parameter. The model reached R² = 0.557 against 0.616 for the labels themselves. These results use the checkpoint selected by minimum test-set MSE, so the reported test set also influenced model selection.

![Integrated Raman amplitude against resonance strength and recovered integral against its known label](report/figures/stage2_param_ladder.png)

In a separate test I put a single band of known strength on the measured background reference and added measured noise. The 1D noise-bank model recovered only 57% of the weakest band's amplitude. Its ratios at the next three strengths were much closer to one. [Band-amplitude data](results/band-amplitude-ladder.csv)

| Relative resonance strength | 0.005 | 0.010 | 0.020 | 0.030 |
| --- | ---: | ---: | ---: | ---: |
| Recovered / true band amplitude | 0.57 | 0.93 | 1.12 | 1.05 |

![Measured-noise training example showing the CARS input, recovered Raman signal against its label, and estimated background](report/figures/stage2_nbank_epoch80.png)

On the measured cube, in-cell pixel noise for the 1D model was about 2.2 times the KK+PEC reference. The first spatial–spectral checkpoint reduced noise to 0.23 times the reference inside cells and 0.09 times in the background. But a bright spot's half-radius grew from 2.1 to 3.9 pixels. In a later comparison I blurred KK+PEC to the model's resolution. KK+PEC then retained the higher contrast-to-noise ratio. The spatial model also missed a band near channels 170 to 190 that appeared in the reference. The amplitude ratios and measured-cube comparisons are recorded experiment results. Repeating the measured-cube comparison requires the source cube and checkpoints, including a 3D checkpoint outside this release. [Technical report, results and evaluation protocol](report/CARSPINN_Report.tex)

## Run and inspect

```bash
python -m pip install -r requirements.txt
python machine_config.py
python -m pytest -q tests rampinn3d/tests
```

[Generate seeded 1D splits](generate_lowsnr_splits.py) or inspect the [3D training entry point](rampinn3d/train3d.py). The spatial model predicts in overlapping tiles. The [inference tests](rampinn3d/tests/test_r3d_train_infer.py) compare stitched interiors with a whole-image pass and check agreement between tile sizes. To work with your own datasets, set `RAMPINN_SYNTHETIC_DIR`, `RAMPINN_REAL_DIR` and, if needed, `RAMPINN_DEVICE`. The original RamPINN code retains its [MIT notice](LICENSE).
