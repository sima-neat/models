# Operator Support Database

Read this when you interpret an `audit-model` finding or an entry that
`query-op` prints.

- `data/supported_operators.json` is the sole operator-support source the
  guard uses. `--supported-ops-json <path>` points the guard at another copy.
- Keys match canonical ONNX `node.op_type` names. Multi-node MLA patterns, such
  as RMSNorm through opset 22, are in [composite patterns](composite_patterns.md)
  instead.
- Each entry records hardware and software constraints in
  `sima_hw_sw_constraints`, 5D support in `fived`, and precision support in
  `int8` and `bfloat16`. The BF16 entries apply to Modalix.
- The guard counts an operator as supported for a dtype when that flag is `Y`.
  `--dtype any` accepts either flag.
- A `Y` flag does not settle the attribute, shape, opset, dtype,
  constant-input, and fallback conditions. Read every field `query-op` prints
  for the operator before you rely on the entry.
- `Clip` needs both a lower and an upper bound in a BF16 component. With Model Compiler
  3.0.1.0, one-operator graphs with one bound passed quantization, and the compile then
  failed. For a whole model its only message was `Failed to generate mpk json file`.
  Graphs with both bounds compiled. Set the missing bound to a value the input cannot
  exceed, such as 0 for an exponent that is never positive. An absent bound can be a missing
  input or an empty input name, so check for both.
- An empty flag is not by itself a reason to rewrite the graph. `BatchNormalization`
  has empty flags and the `tvm_transforms_constraints` value "Folded to conv.",
  and SuperPoint Open's ten such nodes follow a `Relu`, so none can fold into the
  convolution before it. The graph still compiled into one MLA segment with no
  A65 segment at `w8a8`, `w8a16`, and `w16a16`, and each of the ten ran as its own
  MLA layer, a `conv2d_add_<n>` without `relu` in its name. Together they take
  about 5 to 8% of the MLA layer time. Compile the graph before you rewrite such
  a node, read the segment count to see that it stayed on the MLA, and read the
  layers in the performance report's `mla_layer_stats` to see whether it folded
  and what it costs. Do not take the result as support for the operator elsewhere.

## Audit results

`audit-model` sorts each operator type in the graph into one of three groups:

| Group | Meaning |
| --- | --- |
| supported | The entry's flag for the requested dtype is `Y`. |
| unsupported | The entry exists, and its flag is not `Y`. The audit prints its constraints and notes. |
| unknown | The database has no entry for the operator. |

The audit prints the database's `release`, the operator counts, and the
unsupported and unknown operators. `--json` prints the full report, including
each supported operator's constraints. It exits with 2 when any operator is
unsupported or unknown, 0 when every operator is supported, and 1 on an error
such as a missing model or the missing `onnx` package.
