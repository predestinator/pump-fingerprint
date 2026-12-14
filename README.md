# Pump fingerprint

At my family's house in Kopargaon the municipal water comes once a week, at about 4:40 in the morning, and a borewell is the backup. The pumps that move that water usually die the same few ways: they run dry, they air-lock, the inlet chokes, or the start capacitor weakens. You find out when the motor burns.

The water controller I built for the house already cuts a pump off when its current drops, which is what most dry-run protectors do. That rule can't tell a dry run from an air lock or a choked inlet, because all three pull less current, and it never notices a weak capacitor, which pulls more. Each of them needs a different fix.

This repo is the groundwork for a CircuitDigest IoT & AI Inference Design Challenge entry. It checks the idea on simulated pumps before the hardware arrives: does the shape of the current trace in the first minute tell these faults apart, and is the model small enough for a microcontroller?

## What's here

- `fingerprint/simulate.py` makes current traces (one value every 100 ms for a minute) for a healthy pump and four faults. The assumptions for each fault are written at the top of the file. They come from how motor texts and repair people describe these faults, not from measurements.
- `fingerprint/features.py` turns a trace into seven numbers: how long the start takes, the inrush, the running level, ripple, slow surges, whether the current fell off partway, and the ratio of late to early current. Every number is scaled by the pump's own normal current, which it learns from that pump's first week of runs, so the same model works on a half-horsepower sump pump and a 1.5 HP borewell pump.
- `fingerprint/model.py` is a softmax regression on those seven numbers, 47 parameters in all. It writes itself out as a C header (`firmware/pump_model.h`).
- `train.py` trains on five simulated pumps, tests on three it hasn't seen, compares the result with a plain 80% cut-off, and draws `demo/fault_traces.png`.

## Results on simulated pumps

```
python train.py
python -m pytest -q     # 10 tests
```

- On pumps the model never saw, it labels 598 of 600 runs correctly (two weak-capacitor runs were called healthy).
- The plain cut-off catches all 120 dry runs, but it also calls 108 of 120 air locks and 14 of 120 choked runs dry runs, and it misses all 120 weak capacitors.
- The C header gives the same answers as the Python model on 40 test runs (`firmware/check_header.c`, built with gcc in the tests).

Simulated faults are cleaner than real ones, so the 99.7% will drop on real pumps. The cut-off comparison is the useful part: it shows the faults overlap on a simple threshold and separate once you look at the shape of the trace.

## Plan for the hardware phase

1. Clamp an SCT-013 current transformer (or an ACS712 in line) on each of the house's pumps, plus a bench pump where I can make each fault on purpose: close the delivery valve, starve the suction, half-block the inlet, swap in a weaker capacitor.
2. Sample at 2 kHz on the board, compute RMS every 100 ms, and record every run for a few weeks.
3. Retrain on the real traces. If seven numbers aren't enough, try a small 1D convolutional network on the raw envelope and compare size and accuracy.
4. Port the feature code to C, run it on the board, and send the verdict to the existing house controller over Wi-Fi or ESP-NOW, which decides whether to stop the pump.

## Limits

- No real pump data yet. Everything above is simulated.
- Feature extraction is still Python. Only the model has been ported to C.
- A pump with two faults at once, or one the simulator doesn't model (worn bearings, low voltage), will get forced into one of the five labels.
