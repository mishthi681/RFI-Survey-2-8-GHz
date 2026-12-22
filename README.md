# RFI survey, 2–8 GHz

A radio-frequency interference (RFI) survey of 2–8 GHz at 30 antenna pointings, recorded with a spectrum analyser and an LNA. For every pointing, the analysis produces a waterfall, channel occupancy, power spectral density, band occupancy, power distributions and spectral kurtosis. Summary plots show where the interference sits in frequency and which direction it comes from.

![Occupancy of every pointing](results/figures/summary/occupancy_matrix_all_pointings.png)

## Key results

- **2–3.7 GHz is dominated by mobile networks in every direction, including zenith.** LTE Band 1 (2110–2170 MHz), LTE Band 40 (2300–2390 MHz), parts of Band 41 (~2540 and ~2630 MHz) and 5G NR n78 (3400–3600 MHz) are occupied 80–100% of the time, 18–39 dB above the noise floor.
- **The main base station lies to the south-west.** At elevation 0°, Band 40 and n78 are about 15 dB stronger at azimuth 210°–240° than at 60°–120°.
- **Weaker signals come only from low in the southern sky** (azimuth 120°–240°, elevation ≤ 30°), at 2.77, 3.65, 3.97, 4.19, 4.28 and 4.48 GHz and 5 GHz Wi-Fi. They vanish at 60° and zenith, so they're terrestrial. 4.28 GHz (2 × Band 1) and 4.48 GHz (Band 1 + Band 40) may be intermodulation products.
- **4.5–8 GHz is essentially clean** and is the best part of the band for observing.
- **Spectral kurtosis separates signal types:**
  - 5G n78 TDD: SK ≈ 100
  - Wi-Fi bursts: SK 60–200
  - LTE: SK ≈ 13
  - steady carrier at 2036 MHz: SK ≈ 0.04
  - empty channels: SK ≈ 1
- **The analyser used a peak detector.** In clean channels, a Gumbel distribution fits best in 85 of 90 cases, which is the distribution of the maximum of many noise values. Each 6 MHz point is the peak of about 600 slices of 10 kHz. This gives an effective N ≈ 34 for spectral kurtosis and raises the displayed noise floor about 8 dB above the mean noise power.

| Range | Status | Advice |
|---|---|---|
| 2.0–2.7 GHz | LTE / Wi-Fi in all directions | Avoid, or notch-filter before the LNA |
| 2.7–3.3 GHz | Mostly clear; intermittent lines from the south | Usable above El 30° or away from Az 120°–240° |
| 3.3–3.7 GHz | 5G n78, all directions | Avoid |
| 3.7–4.5 GHz | Clear except low south | Usable at El ≥ 60° |
| 4.5–8.0 GHz | Essentially clean | Best for observing |

## Data

| Item | Value |
|---|---|
| Instrument | Spectrum analyser with LNA |
| Span | 2000–8000 MHz, 1001 points (6 MHz per point) |
| RBW / VBW | 10 kHz / 10 kHz |
| Sweeps | ~236 per pointing, one every ~3.8 s (~15 min) |
| Pointings | El 0° (12), El 30° (11), El 60° (6), zenith (1) |
| Dates | 15–16 October 2026 |

Each CSV has a `Timestamp` column followed by 1001 power columns (`Bin_1` … `Bin_1001`, in dBm). `data/pointings.csv` lists every file with its elevation, position number, azimuth, start time and original file name.

**Azimuths:** the files don't record azimuth, so `data/pointings.csv` gives it for each file. Positions were recorded in order, in equal steps: 30° at El 0° (0°–330°) and El 30° (0°–300°, 11 positions), and 60° at El 60° (0°–300°).

## Repository structure

```
data/
  pointings.csv                 file list with elevation, azimuth and start time
  el00/ el30/ el60/ el90/       raw CSV files, one per pointing
src/
  rfi_analysis.py               the full analysis: run this
  original_methods.py           first version of occupancy and SK, kept for comparison
results/
  figures/pointings/            3 figures per pointing (overview, distributions, sk)
  figures/summary/              occupancy matrix, spectrum overview, band vs azimuth, sky map
  tables/                       per-pointing summary, occupancy and SK for every channel, parameters
```

## How to run

```bash
pip install -r requirements.txt
python src/rfi_analysis.py --data data --out results
```

It takes about a minute and recreates everything in `results/`.

## Method

**Noise floor.** For each pointing, the time-median spectrum is median-filtered across frequency (101 points). Channels more than 1 dB above the filtered curve are replaced, and the filter runs again, six times in total. This keeps wide signals such as the 200 MHz n78 band from pulling the floor up. The ends of the spectrum use the nearest value instead of zero padding.

**Occupancy.** The percentage of sweeps in which a channel is more than 5 dB above its noise floor. In RFI-free channels this threshold gives a false-alarm rate of 0.01%. Band occupancy is the mean over each 1 GHz sub-band.

**Power spectral density.** The time-averaged power at each point, averaged in mW and converted back to dBm.

**Power distributions.** For three normally clean channels (2870, 4730, 6836 MHz) and three RFI channels (2414 Wi-Fi, 2138 LTE, 3530 MHz 5G), power is converted to pW. Gamma (χ²), Gaussian and Gumbel distributions are fitted by maximum likelihood and compared using the Kolmogorov–Smirnov distance.

**Spectral kurtosis.** Generalised SK (Nita & Gary 2010) on linear power:

```
R  = M·S₂ / S₁² − 1            (S₁ = Σ power, S₂ = Σ power², over M sweeps)
SK = (M·N + 1) / (M − 1) · R
```

SK is computed in blocks of M = 16 sweeps (~1 min) and averaged over the pointing. This keeps slow gain drift from looking like RFI. The effective N is calibrated so that RFI-free channels (4.6–5.1 and 6–8 GHz) give SK = 1, which yields N ≈ 34. This agrees with a peak detector taking the maximum of ~600 RBW slices per point. The flag limits (0.75 and 4.93) are the 3σ range of SK in those channels.

| SK | Meaning | Example |
|---|---|---|
| ≈ 1 | Noise only | 4.5–8 GHz |
| ≫ 1 | Bursty or switching signal | Wi-Fi, 5G TDD, LTE traffic |
| < 1 | Steady carrier | 2036 MHz |

## Example: El 0°, Az 210°

![Overview](results/figures/pointings/el00_az210_overview.png)
![Power distributions](results/figures/pointings/el00_az210_distributions.png)
![Spectral kurtosis](results/figures/pointings/el00_az210_sk.png)

## More summary plots

![Band level vs azimuth](results/figures/summary/band_vs_azimuth.png)
![Sky maps](results/figures/summary/sky_map.png)
![Spectrum overview](results/figures/summary/spectrum_overview.png)

## Changes from the first version

`src/original_methods.py` holds the first occupancy and SK code. It was replaced for these reasons:
- `scipy.signal.medfilt` pads with zeros, which raises the baseline in the first and last 25 points.
- A 51-point window can't ignore the 34-point-wide n78 band.
- `N_acc = 16` gave SK ≈ 0.5 in empty channels. The data imply N ≈ 31–34.
- The SK limits used √(4/(M·N)). The generalised-SK variance is ≈ 2(1 + 1/N)/M, so those limits were about 3× too narrow.

## Caveats

- Each pointing is a single 15-minute snapshot.
- The saved frequency resolution is 6 MHz per point, even though the RBW was 10 kHz.
- Frequencies assume bin 1 = 2000 MHz and bin 1001 = 8000 MHz.
- The southern pointings at El 0° were recorded early in the morning (05:23–06:12) and were still the busiest, so the excess comes from direction, not network load.
