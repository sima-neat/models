# SlowFast on Modalix

## Model

SlowFast R50 4×16, trained on Kinetics-400. One clip is 32 frames of 224×224 RGB, taken from a 64-frame window at the center of the video. The fast pathway uses all 32 frames. The slow pathway reads frames 0, 10, 20, and 31 inside the graph, so the host does not pass a second set of frames.

The compiled model is w8a16 (int8 weights, bfloat16 activations): one MLA segment, 33 EV74 segments, and no A65 segments. The inputs are `frame_00` through `frame_31`, each `(1, 224, 224, 3)` NHWC. The output is 400 Kinetics logits.

## Compile (from Host PC)

Compile from this directory. If the Model Compiler is not installed, install it from [Install Model Compiler](https://developer.sima.ai/software/getting-started/dev-environment/install-model-compiler). Activate it, then compile:

```bash
activate-model-compiler
python3 compile.py
```

That exports the ONNX graph if needed, calibrates on clips in `data/kinetics400_val`, quantizes, and writes `compiled_slowfast/quantized_slowfast_w8a16_mpk.tar.gz`. The MLA compile itself takes about 30 minutes and prints nothing until it finishes. `--check-placement` stops after quantization and exits with an error if any segment landed on the A65.

The MLA does not run the network's 5D convolutions. ONNX import produces NCDHW `Conv3d`, and those operators fall back to the A65. The graph that `compile.py` exports is the per-frame 2D rewrite, so every convolution is a `Conv2d` the MLA can take. [MLA_PLACEMENT.md](MLA_PLACEMENT.md) explains that 5D layout failure and the rewrite.

## Copy to the DevKit

The DevKit does not compile. Copy the runtime, the labels, the MPK archive, and the clips:

```bash
ssh sima@<devkit> 'mkdir -p /media/nvme/repos/slowfast/compiled_slowfast /media/nvme/repos/slowfast/data'
rsync -a slowfast_run.py kinetics400_labels.txt sima@<devkit>:/media/nvme/repos/slowfast/
rsync -a compiled_slowfast/quantized_slowfast_w8a16_mpk.tar.gz sima@<devkit>:/media/nvme/repos/slowfast/compiled_slowfast/
rsync -a data/kinetics400_val sima@<devkit>:/media/nvme/repos/slowfast/data/
```

## Run

On the DevKit, from `/media/nvme/repos/slowfast`:

```bash
source "$HOME/pyneat/bin/activate"
python3 slowfast_run.py
python3 slowfast_run.py --video data/kinetics400_val/--GF746y6UM_000496_000506.mp4
```

Without `--video`, the script runs the first 100 files in `data/kinetics400_val` through one model pipeline. Eight `neatdecoder` pipelines decode the clips, EV74 resizes NV12 and converts it to RGB, and decoding stops once the center window is available. The summary prints wall time and the MLA element's own time.

`--model` defaults to `compiled_slowfast/quantized_slowfast_w8a16_mpk.tar.gz`. `--labels` defaults to `kinetics400_labels.txt`. `--topk` defaults to 5.

## Performance

These numbers are from the build with fast-pathway frame packing (see [MLA_PLACEMENT.md](MLA_PLACEMENT.md)). `slowfast_run.py` prints two reports: the 100-clip pipeline run, then a benchmark of the model alone.

### 100-clip run

The first 100 clips, after the one-time MLA load:

```
MLA   20.60 ms/clip    48.54 clips/s    100 clips

Stage        ms/clip   clips/s
MLA            20.60     48.54
input cast    160.01      6.25
output cast     0.41   2446.12
wall          261.52      3.82

100 clips in 26.2 s. Wall time includes decode and preprocess.
Host prepare (center crop, normalize): 300.15 ms/clip
Host post (softmax, top-5): 2.17 ms/clip
```

The first inference in a process is about 4.7 s. That is the MLA program load, and it is left out of the table.

Read the lines as separate clocks, not as pieces of one sum:

- **MLA** is the MLA element's time for one clip inside the pipeline. The headline rate, 48.54 clips/s, is how fast the MLA could go if the host kept it full.
- **Input cast** is the float32-to-bfloat16 cast on the 32 frames. On one idle clip it is about 9 to 11 ms. Across 100 clips with eight decoders it climbs to 160 ms because the sample is waiting in the pipeline, not because the cast got heavier.
- **Output cast** is the bfloat16-to-float32 cast of the 400 logits. 0.41 ms is that work.
- **Wall** is the clock from the first measured clip to the last, divided by 100. It includes decode, resize, color conversion, and the host crop. 26.2 s is 3.82 clips/s.
- **Host prepare** is CPU time spent center-cropping and normalizing, averaged per clip. Eight decode threads do this at once, so this average can be larger than the wall time per clip.
- **Host post** is the softmax and the top-5 print, about 2.2 ms.

The MLA is 21 ms of the 262 ms wall. The run is limited by decode and by the CPU crop, not by the model. Making the MLA faster does not change this wall time.

### Benchmark

After the 100 clips, `Model.benchmark()` replays one preprocessed clip 100 times with no decode in the way, then times each MLA layer:

```
Latency: 27.99 ms
FPS:     51.68 inferences/s
Power:   11.24 W avg, 11.24 W peak (SoM), MLA 1.77 W
Energy:  21.74 J for 100 inputs
Die temp: 59.12 °C
CPU usage: 6.21 %
MLA memory: 275.62 MiB
EV74 memory: 120.12 MiB
Linux memory: 2326.78 MiB
Latency: 27.99 ms  MLA: 19.21 ms
```

- **Latency** is one clip end to end: 32 input casts, the MLA, and the output cast, with nothing else queued.
- **FPS** is the separate throughput pass, with clips overlapping. 51.68 per second is 19.3 ms per clip, which matches the MLA stage time: throughput is set by the MLA.
- **MLA 19.21 ms** is the MLA stage alone, the mean of uninterrupted runs. It is slightly lower than the 20.60 ms pipeline number, which includes overhead while eight decoders share the board.
- **Energy** is about 0.22 J per clip for the whole SoM.

The grouped layer table shows where the MLA time goes. Each layer is profiled on its own, so the 22.24 ms total is higher than the 19.21 ms stage:

```
Group      layers   total ms   avg ms
conv          706      15.77    0.022
concat        195       3.74    0.019
add           244       1.68    0.007
unpack         64       0.76    0.012
max pool       12       0.11    0.009
scale          12       0.09    0.007
dequant        12       0.08    0.007
avg pool        2       0.01    0.004
```

The console prints this table, and `slowfast_benchmark.yaml` saves it. `slowfast_benchmark_layers.yaml` keeps the full per-layer report.

### Accuracy

On the same 100 clips, one center view each, scored against `data/kinetics400_val/val.csv`:

| | Top-1 | Top-5 |
|---|---:|---:|
| FP32 PyTorch source model | 73% | 89% |
| w8a16 on Modalix | 72% | 88% |

The two agree on the top-1 class for 93 of the 100 clips. The FP32 run decodes with OpenCV and the DevKit run with `neatdecoder` and EV74, so the gap includes the decode path as well as quantization. PySlowFast reports 75.6% top-1 for this checkpoint, averaged over 30 views per video.

`python3 slowfast_run.py` on x86, or with `--backend torch`, runs the FP32 source model on the same clips and prints the same results.
