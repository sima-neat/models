"""Check the compiled packages and the files the CPU reads. The tests of mpk_utils.py are in pi05_libero."""

from __future__ import annotations

from model_registry.runtime_files import read_runtime_files


def test_the_package_records_the_files_the_cpu_reads(tmp_path, load_script):
    helpers = load_script("utils.compile_helpers")
    converted, mpks = {}, {}
    for name in helpers.POLICY_FILES:
        # The registry's files have other names than the conversion gave them.
        converted[name] = tmp_path / f"stored-{name}"
        converted[name].write_text(name)
    for component in load_script("surgery").COMPONENTS:
        mpks[component] = tmp_path / f"smolvla_libero_w8a16_{component}_mpk.tar.gz"
        mpks[component].write_text(component)
    output = tmp_path / "w8a16"

    helpers.save_outputs(output, mpks, converted, "smolvla_libero", "w8a16")

    for component, mpk in mpks.items():
        assert (output / component / mpk.name).read_text() == component
    assert {path.name: path.read_text() for path in (output / "policy").iterdir()} == {name: name for name in converted}
    assert len(read_runtime_files(output)) == 3


def test_each_component_is_one_elf_with_float32_inputs_and_outputs(compiled, load_script):
    surgery, mpk_utils = load_script("surgery"), load_script("utils.mpk_utils")
    for component in surgery.COMPONENTS:
        (archive,) = (compiled / component).glob("*_mpk.tar.gz")
        # inference.py passes its tensors by position, in the order the audit checks.
        mpk_utils.audit_mpk(archive, surgery.INPUTS[component], surgery.OUTPUTS[component])
    assert len(read_runtime_files(compiled)) == 3
