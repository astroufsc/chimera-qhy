# Stream (live/video) acquisition mode

Status: **implemented** — `acquisition_mode: single | stream | auto` on the
`QHY600` instrument. Every number below was measured on a real QHY600M
(IMX455, USB3, readout mode 1 "High Gain 16BIT", gain 10, SDK 25.9.29.10)
between 2026-08-25 and 2026-08-27, on a host whose clock is GPS-disciplined
via chrony (RMS offset ~3 µs — never the limiting term). The measurement
tools live in [`scripts/`](../scripts/) and are re-runnable on any idle
camera.

## The problem

The plugin's original acquisition path takes one frame at a time:
`ExpQHYCCDSingleFrame` → `GetQHYCCDSingleFrame`. Measured dead time between
the end of one integration and the start of the next
(`scripts/benchmark_acquisition_modes.py`):

| geometry | sensor rows | dead time (s) |
|---|---|---|
| full 9600×6422, 1×1 | 6422 | **2.016 ± 0.031** |
| full, 2×2 | 6422 | 2.097 ± 0.018 |
| 2000×2000 | 2000 | 1.201 ± 0.028 |
| 1000×1000 | 1000 | 1.078 ± 0.012 |
| 500×500 | 500 | 1.014 ± 0.003 |
| 250×250 | 250 | 0.876 ± 0.006 |

The fit is `dead ≈ 0.95 s + 0.20 s per 1000 unbinned rows`, independent of
exposure time and of binning (2×2 is marginally *slower*). Two cheap fixes
were measured and ruled out as a solution: sending parameters once per burst
instead of per frame (2.016 → 1.905 s) and `CONTROL_USBTRAFFIC` 50 → 0
(→ 1.852 s). Together they recover 8 %; the sweep only shows any USBTRAFFIC
effect at full frame.

## Live mode, measured

In the SDK's live path (`BeginQHYCCDLive` / `GetQHYCCDLiveFrame` /
`StopQHYCCDLive`) readout overlaps the next integration and the frame period
is exactly `max(texp, sensor floor)`:

| geometry | sensor floor | dead time at texp ≥ floor |
|---|---|---|
| full frame | 0.764 s (1.31 fps) | **0.000 s** |
| 2000 rows | 0.242 s | 0.000 s |
| 1000 rows | 0.124 s | 0.000 s |
| 500 rows | 0.065 s | 0.000 s |
| 250 rows | 0.050 s (20 fps) | 0.000 s |

The floor is ≈ 0.12 ms per unbinned row. Period jitter 1.4–7.5 ms sd; 19/19
measurement runs with no dropped, torn or zeroed frames. Full frame at
texp = 1 s goes from a 3.016 s cycle to 1.000 s — 3× throughput.

### The pipeline law (why `auto` never streams a lone frame)

`scripts/longexp_stream_tests.py`, texp 2–60 s:
**`first_frame = 3.00 × texp + 0.04 s` at every point.** The SDK discards
exactly two integrations and delivers the third, so a fresh stream triples a
one-shot exposure (a single 600 s frame would take 30 minutes). A hot stream
pays this once — a block of N equal frames costs `2·texp` extra in total.
A mid-stream exposure change costs ~2 new periods (measured 10→2 s and
2→10 s), slightly cheaper than a stop/restart at 3.

Switching between single-frame and live mode (stream mode + re-`InitQHYCCD`,
no close/reopen needed): 1.58 s in, 2.18 s back — ~3.8 s round trip.

### Frames are the same data, minus a constant

`scripts/mode_quality_tests.py`, single/live interleaved so thermal drift
cancels (pairs matched to ≤ 0.25 °C):

- live sits **−28 to −33 ADU** below single-frame, independent of exposure
  time (1 ms → 15 s) — a digital bias shift, not dark signal. At gain 60 it
  is −37 vs −28 at gain 10: not proportional to gain, so it is downstream of
  the amplifier — **not a gain-mode change**.
- read noise **live 4.32–4.38 vs single 4.35–4.42 ADU** (ratio 0.99);
  at 15 s both modes rise to the same dark-signal noise together.
- the difference is spatially flat (< 1 ADU structure), no extra amp glow at
  ≤ 15 s, no black-level clipping at the default offset.
- heating: sustained full-frame streaming costs **+3/255 cooler PWM** at a
  held setpoint; with the TEC railed it shows as ~0.2 °C/min sensor warming
  instead. The per-request stream lifecycle keeps this bounded.

**Consequence: a live-mode bias library is required and sufficient** —
single-frame calibrations must not be applied to stream frames, which is why
every frame now carries `ACQMODE`. Absolute e-/ADU still deserves a photon
transfer cross-check in both modes.

## Design

The mode knob lives entirely in the driver — no chimera-core, scheduler or
`ImageRequest` changes. The camera already sees `frames`, `exptime` and
`window` in every request, which is everything the decision needs:

```yaml
camera:
  type: QHY600
  acquisition_mode: single   # single | stream | auto
  stream_queue_length: 8
```

- `single` — the original path, default, behaviour unchanged.
- `stream` — multi-frame requests run through live mode; `frames = 1` still
  uses single-frame (the pipeline law makes a lone streamed frame 3× slower).
- `auto` — per request, stream iff it pays:

  ```
  2·texp + 3.8 s  <  frames × (0.95 s + 0.20 s × rows/1000)
  ```

  Occultation bursts, focus sweeps and N-frame bias requests stream; long
  exposure science and lone frames stay single. The rule is deterministic
  from the request, so the mode of a scheduled block is predictable at
  planning time.

Mechanics (`QHY600MDriver.begin_stream` / `next_stream_frame` /
`end_stream`):

- live mode is entered by *switching* (stream mode + re-`InitQHYCCD`) — a
  direct live-mode open never delivers a frame; and the reader polls with a
  0.5 ms sleep — a zero-sleep loop starves the SDK's data thread and the
  stream also never delivers.
- a reader thread copies each frame out of the SDK immediately (the SDK
  holds at most the latest frame: stalling the consumer for 1 s was measured
  to *drop* frames, not queue them) into a bounded queue; anything pushed
  out of that queue is counted and logged, never silently lost.
- the stream lives exactly as long as its expose request: started on the
  first frame, stopped after the last, on abort and on `__stop__`.

### Stream-frame headers

| key | meaning |
|---|---|
| `ACQMODE` | `STREAM` or `SINGLE` — calibration must be keyed on this |
| `FRAMEIDX` | frame index within the stream |
| `DATEARR` | raw frame arrival time (UTC) |
| `FRMPER` | frame period fitted from the reader's own arrival timestamps |
| `NDROP` | frames dropped by the stream so far |

`DATE-OBS` is estimated as arrival − exptime. The sensor crystal runs
150–260 ppm off the host clock and every SDK-reported period figure is wrong
at the ≥ 100 ppm level (`actual_exposure_time` by up to 790 ppm), so `FRMPER`
comes from a linear fit of arrival timestamps — residuals about that fit are
2 ms white noise, so cadence is trustworthy at the ms level over any
realistic stream.

## Timing caveats for sub-100 ms work

Known, measured, and not yet corrected in code:

- **Rolling shutter**: `offset(row) = 2096.5 µs + 45.965 µs × row` (from
  `GetQHYCCDRollingShutterEndOffset`; the slope is the line period exactly).
  295 ms of skew across the full frame, 46 ms across a 1000-row window.
- **Absolute latency**: the constant between integration start and frame
  arrival is uncalibrated. It *is* a stable constant — arrival residuals are
  white, with no queue dependence — so a one-off optical calibration (a
  GPS/PPS-driven LED in the light path; the row where the edge lands converts
  to time at 45.965 µs/row) pins it down end to end. The same rig would also
  validate single-frame `DATE-OBS`, which is a commanded host timestamp that
  has never been verified against the true start of integration.

`DATEARR` and `FRAMEIDX` are written precisely so a series can be re-derived
once that constant is known.

## Measurement tools

All in [`scripts/`](../scripts/), all standalone (they need the camera to
themselves — stop any chimera instance first) and all restore single-frame
mode on exit:

| script | what it measures |
|---|---|
| `benchmark_acquisition_modes.py` | single vs live: dead time, jitter, geometry sweep, mode-switch cost, USBTRAFFIC sweep |
| `stream_timing_tests.py` | sensor clock rate vs host, stall (buffer-vs-drop), first-frame decomposition |
| `longexp_stream_tests.py` | the 3×texp pipeline law, mid-stream exposure-change cost |
| `mode_quality_tests.py` | bias offset, read noise, pattern, gain scaling, cooler load — interleaved |

## Follow-ups

1. Optical PPS/LED calibration of the absolute latency (above).
2. Photon-transfer gain/read-noise in both modes, with light.
3. Free 8 %: sticky single-frame parameters + `CONTROL_USBTRAFFIC 0`.
4. A buffered writer path for sub-second cadence: the per-frame chimera
   pipeline (metadata collection + FITS write) costs ~1.7 s/frame, which the
   stream queue absorbs only briefly; sustained sub-second work needs static
   headers frozen per stream and writes off the acquisition path.
