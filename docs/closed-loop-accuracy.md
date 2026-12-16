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
| Simulator host: Ubuntu with Python 3.12 and an NVIDIA GPU with its driver, or a container image with the host's pinned installation | the benchmark's evaluation loop in several simulator copies, with a stand-in policy that forwards each request to the DevKit | `tools/simulator_hosts/<host>/`, such as `lerobot_libero` for LIBERO under LeRobot's protocol |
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

On the GPU machine, from a clone of this repository at the commit you measure:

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
LIBERO's by default (`--action-shape 50 7`, `--action-steps 10`). The robot
then stays still, so every episode runs to its step cap and fails: the run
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
