# Closed-loop accuracy of robot policies

A robot policy's accuracy is the share of tasks it completes when it drives a
robot. For a benchmark such as LIBERO, the robot is simulated: the benchmark's
own evaluation loop runs the simulator, asks the policy for actions, executes
them, and decides whether each episode succeeded. The simulator needs a GPU to
render the cameras, and a DevKit has none, so the measurement uses two
machines. A GPU machine, the simulator host, runs the benchmark's loop. The
DevKit runs the compiled policy in the model's `accuracy.py`, which waits for
the host to connect and answers each of its requests. This page shows how to
reproduce a published score with one GPU machine and one DevKit.

## What runs where

| Machine | Runs | From this repository |
| --- | --- | --- |
| Simulator host: Ubuntu with Python 3.12 and an NVIDIA GPU with its driver, or a container image with the host's pinned installation | the benchmark's evaluation loop in several simulator copies, with a stand-in policy that forwards each request to the DevKit | `tools/simulator_hosts/<host>/`: `lerobot_libero` for LIBERO under LeRobot's protocol, `gr00t_libero` for LIBERO under Isaac-GR00T's |
| DevKit | the compiled policy | the model's `scripts/accuracy.py`, with `tools/model_inputs` and `tools/model_report` |

Both machines use the same commit of this repository. The host connects to the
DevKit, so the DevKit needs one TCP port that the host can reach, and the DevKit
opens no connection itself. Both machines read the DevKit's address from
`POLICY_HOST` and `POLICY_PORT`. The connection is plain TCP without a login,
and neither end encrypts it: run it on a private network or through a tunnel,
such as `ssh -L`, and set `POLICY_HOST` to the DevKit's address on that network.
The DevKit listens on that address only, never on every interface. To make sure
that both ends belong to the same run, set the same `SIMULATOR_HOST_TOKEN` on
both machines; a run with a token on one end only is refused. The token is no
password, because the DevKit sends it to the host that connects.

The dataset that `model.yaml` pins for such a model is the benchmark's episode
manifest: every episode the protocol scores, with each task's step cap, the
SHA-256 of the simulator's task files and scene assets, and the size at which
the simulator renders the cameras. `accuracy.py` lists the episodes from it
and draws them with the same seeded `--limit` sample as every model. The host
compares the manifest with its own installation and refuses a run whose
episodes it would not run identically. The same benchmark under another
evaluation loop, with other step caps, initial states or render size, is another
dataset variant, because its scores do not compare. For example, LeRobot's
documented `lerobot-eval` command for LIBERO renders the cameras at 360 x 360 by
default, while the `lerobot` variant of LIBERO here renders them at 256 x 256,
the camera size of the dataset the LeRobot checkpoints were trained on and the
size their compiled packages take.

## 1. Install the simulator host

The steps below use `lerobot_libero`; [the Isaac-GR00T LIBERO
host](#the-isaac-gr00t-libero-host) says what differs for `gr00t_libero`. On
the GPU machine, from a clone of this repository at the commit you measure:

```bash
tools/simulator_hosts/lerobot_libero/setup.sh <install-directory>
```

The script installs the pinned Python packages into a virtual environment, the
GL libraries that match the loaded NVIDIA driver, and the LIBERO scene assets at
a pinned revision. Installing the GL libraries needs `sudo`. Without it, the
script names the missing packages for an administrator and stops. Run it again
afterwards; it skips what is already in place. The host refuses to start when an
installed package differs from `constraints.txt`, so run `setup.sh` again after
you change commits.

## 2. Start the accuracy script on the DevKit

Copy the model folder, `tools/model_report`, `tools/model_inputs`, the build and
the extracted dataset to the DevKit, as [getting
started](getting-started.md#6-copy-the-build-and-the-dataset-to-the-devkit)
shows. Then pass the address the script serves on in the environment:

```bash
POLICY_HOST=<devkit-address> POLICY_PORT=<port> \
PYTHONPATH=tools ~/pyneat/bin/python models/<model-id>/scripts/accuracy.py \
  --deployment <deployment-folder> --dataset <source id>=<dataset-directory> \
  --output results/accuracy
```

`--limit <episodes>` scores the seeded sample of that many episodes, for a
first check. Without the two variables the script stops and says what is
missing. It loads the model first and then listens, so once the port answers,
the policy is ready. It waits up to 15 minutes for the host, ignores a
connection that closes without a word, such as a check that the port answers,
and answers requests until the host sends the result of every episode. A
dropped connection waits for the host to connect again, and the host sends the
unanswered requests again.

## 3. Start the host

On the GPU machine, from the same commit:

```bash
. <install-directory>/env.sh
POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=tools \
  python -m simulator_hosts.lerobot_libero.serve --output <host-output-directory>
```

It connects to the DevKit, again until the port answers, runs the episodes the
DevKit drew, and exits 0 once every episode has a result and the DevKit's report
has arrived. Inside a container image that holds the host's pinned
installation, mount the clone read-only and pass `PYTHONPATH=<clone>/tools`; the
host writes only into `--output`. `--copies` sets how many simulator copies run
episodes side by side. The default is the machine's physical cores, at most 8. A
DevKit answers a SmolVLA LIBERO request in about 131 ms. It was 83 % busy with
eight copies on a host whose simulator took 77 ms a step, and 95 % busy with four
copies on one that took 19 ms a step; there all 400 episodes, 7,616 requests,
took 18 minutes. Once the DevKit is busy, more copies only lengthen its queue.
The number of copies does not change the result: the episodes, their seeds and
initial states, and the policy's noise are the same for any number.

SmolVLA LIBERO's flow-matching noise for each request is drawn from the
episode's seed and the request's index, so the result does not depend on how
many simulator copies run, and its FP32 baseline uses the same noise.

Before the first run of a new build, check that the DevKit feeds the policy as
the FP32 baseline does. Run `fp32_baseline_accuracy.py --limit 4
--save-requests <folder>` with `POLICY_HOST=127.0.0.1` on a machine with a GPU,
start the host there with the same address, copy the
folder to the DevKit, and run `accuracy.py --deployment <deployment-folder>
--feeding-proof <folder>`. It prints, for the feed as in a run and for two wrong
feeds, the median, mean and minimum cosine between the DevKit's and the FP32
action chunks, and the share of requests at or above 0.999. Fed correctly, the
median is near 1 and most requests are at or above 0.999; the wrong feeds are
far below. A few low requests are expected: where the gripper closes or opens a
few steps apart in the two chunks, the cosine of that chunk is about 0.96. For
SmolVLA LIBERO, 84 requests of four episodes gave a median of 0.99988 as run,
with 78 of them at or above 0.999, against medians of 0.76 with the images not
turned and 0.85 with the cameras swapped, where no request reached 0.999.

## 4. Read the result

The DevKit writes `results/accuracy/model-report.json` with the success rate
over all scored episodes and per suite, and `episodes.jsonl` with each episode's
suite, task, episode, seed, success, steps, requests and attempts, and sends
both files to the host at the end. The host saves them under `devkit/` in its
output folder, beside its own `episodes.jsonl` and `summary.json`, which gives
the time of each request spent queued and on the network, on the DevKit, and in
the simulator per control step. The GPU machine then holds the whole result.

The run fails instead of reporting a smaller sample when an episode has no
result. The host runs an episode that errored once more from its start, with the
same seed and initial state, and records its attempts. A second error, a DevKit
that the host cannot reach again within a minute, a report that does not arrive,
or a host that exits fails the run. The host's exit code says why: 0 when every
episode has a result and the report arrived; 2 when its installation differs
from its pins or `POLICY_HOST` and `POLICY_PORT` are not set; 3 when the DevKit
was not reached, refused the run's token or manifest, was lost, or sent no
report; 4 when an episode failed twice or every simulator copy exited.

The episodes of a closed-loop benchmark are not repeatable one by one: physics
and rendering on another GPU can turn a narrow success into a failure. Two
identical DevKit runs of all 400 LIBERO episodes with SmolVLA LIBERO ended the
same way in 399 of them, 397 after the same number of steps, and scored 338 and
337. The success rate moved by a quarter of a point, far inside the 5% that a
model's tests allow; a suite of 100 episodes moves more.

## Test the machines without a model

`tools/simulator_hosts/stand_in_policy.py` takes the DevKit's place without a
compiled policy, PyNeat or Neat Core. It needs only Python with NumPy, and
speaks the same protocol: it serves on `POLICY_HOST:POLICY_PORT`, draws the
episodes from the same episode manifest with the same `--limit` sample, and
answers every request with zero actions of the policy's shape, SmolVLA
LIBERO's by default (`--action-shape 50 7`, `--action-steps 10`). For the
Isaac-GR00T LIBERO host, pass `--action-shape 16 7` and its `libero-gr00t`
dataset: its manifest states the chunk, 8 actions executed of each 16, and the
stand-in sends those values in its hello as a GR00T model does, and stops
before it listens when `--action-shape` or `--action-steps` contradict them.
The robot then stays still, so every episode runs to its step cap and fails: the run
tests the machines, the connection and the host, not a policy.

```bash
POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=tools \
  python3 -m simulator_hosts.stand_in_policy \
  --dataset <dataset-directory> --output <directory> --limit 8
```

The dataset directory holds the episode manifest that `model.yaml` pins. The
host writes the same file from its own installation with
`serve --write-manifest <directory>`, which also works inside its container
image. Start the host as in step 3; it exits 0 when the stand-in's
`stand-in-report.json` arrives under `devkit/` in its output folder.

## The Isaac-GR00T LIBERO host

NVIDIA scores its GR00T LIBERO checkpoints with Isaac-GR00T's own client,
`gr00t/eval/rollout_policy.py`, which asks a policy server over ZeroMQ for each
chunk of actions. Its protocol differs from LeRobot's, so its episodes are the
`gr00t` variant of LIBERO: each task runs in the environment Isaac-GR00T
registers, with the objects placed at random by the episode's seed instead of
LIBERO's fixed initial states, for at most 720 steps, executing the first 8 of
each 16 actions. The manifest lists 20 seeded episodes for each task of the four
suites, and each GR00T model scores the 200 of the suite its checkpoint was
fine-tuned on: `gr00t_n1_7_libero_spatial`, `gr00t_n1_7_libero_object`,
`gr00t_n1_7_libero_goal` and `gr00t_n1_7_libero_10`.

`gr00t_libero` runs NVIDIA's evaluation function unchanged, one episode per
call with the episode's seed, because the function seeds only the first episode
of each environment and lets later episodes start unseeded. The policy server
is NVIDIA's own server class with NVIDIA's LIBERO policy wrapper, which checks
every observation and reply; only the model behind it forwards each request to
the DevKit. Each simulator copy keeps one such server on a loopback port for the
whole run.

Install it without root, from a clone of this repository at the commit you
measure:

```bash
tools/simulator_hosts/gr00t_libero/setup.sh <install-directory> [--policy]
```

The script needs the GL libraries of the loaded NVIDIA driver, `libglu1-mesa`,
`libglib2.0-0t64`, `libgomp1`, `libegl-dev`, `cmake`, `g++`, `make`, `git` and
`python3.12-venv` on the machine, and names those missing for an administrator.
It clones Isaac-GR00T and its LIBERO submodule at the pinned commits, with their
history, and installs exactly the packages of `installed.txt` into a virtual
environment, the same list as the simulator container image: PyTorch's CPU
build, since the simulator renders with OpenGL and never computes on the GPU,
and `ffmpeg` from the `imageio-ffmpeg` package. It then compares the installed
packages with `installed.txt`, which `serve.py` checks again at every start,
with the two commits, their unchanged files, `git` and `ffmpeg`. `--policy` also
installs Isaac-GR00T's own environment from its lock file, which the FP32
baseline runs in. Without `--policy` the script took about a minute and a half
and 4.5 GB on a machine with every system package in place.

Start it as in step 3, with `. <install-directory>/env.sh` and
`python -m simulator_hosts.gr00t_libero.serve`; in a container image that holds
the same installation, mount the clone of this repository read-only as for the
other host. The host checks the git checkouts that `gr00t` and `libero` import
from, so the image keeps their `.git` folders and `git`, and LIBERO may be a
separate checkout. A checkout that belongs to another user than the one who
runs the host must be marked safe in git's system configuration. The default is one
copy per physical core, at most 8: a DevKit answers a GR00T N1.7 request in
about 193 ms, once per 8 steps of a copy, so a few copies keep it busy, and 8
copies queue at most about 1.5 s of requests, far inside the 15 s after which
NVIDIA's client gives up on one. With four copies on a host whose simulator took 54 ms a step, the
DevKit was about 90 % busy and GR00T N1.7 LIBERO Spatial's 200 episodes, 3,429
requests, took 12 minutes; LIBERO Object's and Goal's took 10 to 13 minutes.
LIBERO 10's tasks are longer: its 200 episodes, 7,565 requests, took 26
minutes, measured as two runs of 100 episodes. No copy starts an episode before
the host has accepted the DevKit's hello. When the connection drops and the host
connects again, the episodes waiting on it fail and run once more from their
start.

NVIDIA's client records a video of every episode. The host writes them into
`<host-output-directory>/videos/<suite>/`, one folder per episode and attempt;
an episode that runs to the 720-step cap takes about 1 MB, and a suite's 200
episodes of GR00T N1.7 LIBERO Spatial took 51 MB.

The FP32 baseline takes the DevKit's place on the GPU machine, in the
environment `setup.sh --policy` installed; start the host afterwards with the
same `POLICY_HOST=127.0.0.1` and `POLICY_PORT`:

```bash
POLICY_HOST=127.0.0.1 POLICY_PORT=<port> PYTHONPATH=tools \
  <install-directory>/policy-venv/bin/python models/<model-id>/scripts/fp32_baseline_accuracy.py \
  --source <fetched source folder> --dataset libero-gr00t=<dataset-directory> --output <directory>
```

It runs NVIDIA's own policy in FP32 instead of the BF16 that NVIDIA's server
uses, and gives the action head the DevKit's noise for each request, which
NVIDIA's policy otherwise draws inside the model. It checks that every weight it
loaded equals the checkpoint's, and answers one blank request before it starts
listening for the host, since the GPU's first request takes about as long as NVIDIA's client
waits. With 4 simulator copies, GR00T N1.7 LIBERO Spatial's 200 episodes took
9 minutes and 19 GB of GPU memory; Object's and Goal's took 7 to 8 minutes and
LIBERO 10's 14 minutes.
