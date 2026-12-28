---
name: sima-compile-model
description: Compile an ONNX or PyTorch model into an MPK for a SiMa Modalix DevKit with the Model Compiler. Use to freeze dynamic ONNX input shapes to fixed ones, audit an ONNX graph's operators against MLA support, rewrite unsupported operators, out-of-range operator attributes, or detection outputs for BoxDecode, optimize a compatible graph when performance work is requested, quantize and compile with calibration, or lay out a reproducible model recipe the way the Models repository does. An LLM or VLM that the Models repository does not publish compiles with LLiMa through the `sima-llima-compile-run` skill.
---

# SiMa Compile Model

Choose the path before step 2:

- To rebuild a model published in the Models repository, follow
  [model recipe](references/model-recipe.md) in place of steps 2 to 5. The
  model's own scripts already hold its audited graph surgery and quantization,
  and the recipe's commands run from the root of a clone of the Models
  repository.
- To compile any other LLM or VLM, such as a Hugging Face or GGUF checkpoint,
  use the [`sima-llima-compile-run`](https://github.com/sima-neat/llima/tree/main/skills/sima-llima-compile-run)
  skill, because LLiMa compiles a language model into a deployment folder, not
  an MPK.
- For any other model, take the steps in order and stop where the request
  ends. An audit ends at step 2 and changes nothing. A graph rewrite ends at
  step 3 or 4 with its step 6 evidence. A compile runs to step 6. Run these
  commands from this skill's folder, so the `scripts/` paths resolve, and give
  model and build paths as absolute paths outside it. To lay the result out as
  a reproducible recipe, read [model recipe](references/model-recipe.md), which
  maps these steps to `convert.py`, `surgery.py`, `calibration.py`,
  `quantize.py`, and `compile.py`.

## Steps

1. **Locate the Model Compiler environment.** In the Neat SDK, run
   `activate-model-compiler`. If it is unavailable, install the package for the
   host architecture with `sima-cli neat install model-compiler/<amd64|arm64>`.
   The unqualified target installs the latest published main artifact. Append
   `@develop` only to test the current develop compiler, or a release tag to pin
   a release. Done when
   `python3 -c 'import afe; print("Model Compiler Python APIs available")'`
   prints that sentence.

2. **Audit the operators.** This step is a required gate. Compile nothing
   until it is done.
   - Fetch an ONNX file that is not local with
     `python3 scripts/download_onnx.py --url <url> --output-dir <dir>`, or with
     `--hf-repo <org/repo> --hf-file <file>` for Hugging Face.
   - Inspect the source model, its static shapes, dtypes, opset, public tensor
     contract, and any compiler logs. A tensor contract is each input and
     output's name, shape, order, dtype, layout, and score domain.
   - Freeze symbolic dimensions before screening. Pass one
     `--replace <name>=<value>` for each symbolic dimension, with the name the
     graph's inputs use, such as `batch` or `N`:

     ```bash
     python3 scripts/onnx_static_simplify.py \
       --input /abs/path/model.onnx \
       --output /abs/path/model.static.sim.onnx \
       --replace batch=1
     ```

     The script prints `Frozen dimensions: <count>` and the input and output
     shapes. If the count is 0 or an input shape still shows a name, that
     dimension is still symbolic, so run the script again with that name. If
     the script fails with `onnxsim not found in PATH`, add `--skip-simplify`,
     which freezes the dimensions without simplifying. If every dimension is
     already static, audit the source ONNX.

   - Audit with the precision the build will use. If the target is unspecified,
     assume Modalix, and screen both `int8` and `bfloat16` when that difference
     matters to the request:

     ```bash
     python3 scripts/model_surgery_guard.py audit-model \
       --model /abs/path/model.static.sim.onnx \
       --dtype int8
     python3 scripts/model_surgery_guard.py query-op --op <op_type>
     python3 scripts/model_surgery_guard.py list-supported --dtype bfloat16
     ```

   - The audit checks operator names and precision flags. It cannot establish
     that attributes, shapes, opsets, composite fusion, fallback, or placement
     satisfy every MLA constraint. Treat it as preliminary screening, and claim
     no MLA placement from it.
   - The audit prints the database's `Release`. When that release is older
     than the installed Model Compiler, read an `unsupported` or `unknown`
     result as a question for AFE import and placement to answer, not as proof
     that the operator cannot run on MLA.
   - For a PyTorch model without an exported ONNX graph, the audit does not
     apply. Claim no compatibility before AFE import and compiler placement have
     been inspected.
   - When outputs will feed SiMa BoxDecode, read
     [BoxDecode contracts](references/boxdecode.md) before you change the graph.

   [Operator database](references/operator_database.md) explains the audit's
   groups, exit codes, and entry fields. [Composite patterns](references/composite_patterns.md)
   covers multi-node patterns, such as RMSNorm, that the audit cannot see. Done
   when the audit has run on the static graph, every unsupported operator and
   every supported operator with constraints has its entry checked against the
   graph, and every unknown operator and open placement or fusion question is
   written down.

3. **Repair incompatibilities.** Run this step when the audit reports an
   unsupported or unknown operator, when an entry's constraint fails for the
   graph, when the Model Compiler's log cannot assign a node to MLA, or when
   outputs must match a BoxDecode contract.
   - Use a rewrite from [compatibility patterns](references/compatibility_patterns.md)
     only after the database or the Model Compiler's log shows that the original
     operator form cannot run on MLA. Keep a natively supported operator unless a
     separate, measured optimization justifies changing it.
   - Prefer a maintainable source-model change. Otherwise make the smallest safe
     ONNX edit.
   - Preserve public tensor names, shapes, ordering, dtype, layout, and score
     domain unless the requested contract changes them on purpose. A changed
     output is an API change, so report the new output contract.

   Done when the changed graph has been audited again, the `query-op`
   constraints of every operator the rewrite adds or changes hold for the
   graph, and step 6 holds its equivalence evidence.

4. **Optimize a compatible graph.** Run this step only when performance work is
   requested or compiler evidence identifies a relevant bottleneck. A request to
   compile does not call for it.
   - Name the requested metric or the bottleneck. Keep a baseline when the
     request needs a measured improvement.
   - Read [optimization patterns](references/optimization_patterns.md), and
     apply only patterns whose match conditions and guards are proven for the
     graph. Make the change as step 3 does, and preserve the same contracts.
   - Full MLA placement does not prove that a graph is optimally represented.
   - Rely on the current compiler layout, tessellation, and any-shape defaults
     unless a reviewed pattern requires otherwise.
   - A mathematically proven graph-only rewrite needs no compile to apply.
     Confirming placement or a hardware-dependent benefit needs one.

   Done when each applied pattern names its proven match and guards, the
   changed graph meets step 3's audit and `query-op` checks, and step 6 holds
   its equivalence evidence. A measured request also holds its baseline and
   resulting measurements.

5. **Quantize and compile.** For an ONNX model with FP32 4D image inputs, run:

   ```bash
   python3 scripts/quantize_compile.py \
     --model_path /abs/path/model.onnx \
     --model_format onnx \
     --build_dir /abs/path/build
   ```

   For an INT8 build, add
   `--real_data --dataset_images <folder> --num_calib_samples 20`, because
   without `--real_data` the script calibrates on random values, which only
   shows that the model compiles. Add `--resize letterbox` when the deployed
   model letterboxes its input, as YOLO detectors do. The default, `stretch`,
   ignores the aspect ratio, and calibrating on images the DevKit never sends
   shifts the INT8 ranges.

   [Quantize and compile](references/quantize_compile.md) covers PyTorch, dynamic
   shapes, calibration images, precision, QAT QDQ exports, memory errors, and the
   import API for other inputs. When the compile log reports
   `Cannot assign node ... to MLA` or splits the model into several segments
   for MLA and APU, return to step 3 with that log. Done when
   `<build_dir>/<model_basename>/` holds the compiled `*_mpk.tar.gz` archive and
   `quantization_manifest.json`.

6. **Verify.** Run each check that applies:
   - For a rewrite, run the ONNX checker and shape inference, then compare the
     original and changed model on representative inputs. Report the numerical
     tolerance for an equivalent rewrite, or a task-level metric for an
     intentional output or math change.
   - For a compile, `--verify` compares the quantized and floating-point model on
     one random input. That shows numerical agreement on that input, not task
     accuracy, and calibration data proves nothing about quality either.
   - For BoxDecode outputs, treat only the compiled model pack's `*_mpk.json` as
     authoritative for tensor order, layout, dtype, quantization, and resize
     metadata. Then run the compiled model through BoxDecode as
     [BoxDecode contracts](references/boxdecode.md) check 6 describes.
   - Measure accuracy and speed on a DevKit with the `sima-benchmark-model`
     skill.

   Done when the report gives each check that ran with its result, and labels as
   unconfirmed every unverified accuracy, unresolved compatibility constraint,
   fallback placement, and unmeasured performance claim. A latency, throughput,
   or memory gain that depends on compiler scheduling or hardware behavior stays
   unconfirmed until it is measured, whatever the graph structure suggests.
