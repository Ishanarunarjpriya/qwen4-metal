# Turns the weights `q4m aneexport` wrote (dir/blk.<il>.f16: rows x 2048 f16) into Core ML models for the Neural
# Engine: one per layer, y = x W^T for a fixed chunk of T tokens, f32 in and out, int8 weights (per output row).
# Writes dir/blk.<il>.mlmodelc and deletes the .f16 file. Needs coremltools (see HANDOFF.md, Neural Engine).
# usage: python ane_build.py dir T
import sys, os, glob, shutil
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

d, T, K = sys.argv[1], int(sys.argv[2]), 2048
cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
    mode="linear_symmetric", dtype="int8", granularity="per_channel"))
for f in sorted(glob.glob(os.path.join(d, "blk.*.f16"))):
    W = np.fromfile(f, dtype=np.float16).reshape(-1, K)
    @mb.program(input_specs=[mb.TensorSpec(shape=(T, K), dtype=types.fp32)], opset_version=ct.target.macOS15)
    def prog(x):
        y = mb.linear(x=mb.cast(x=x, dtype="fp16"), weight=W)
        return mb.identity(x=mb.cast(x=y, dtype="fp32"), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    m = ct.optimize.coreml.linear_quantize_weights(m, cfg)
    base = f[:-4]
    m.save(base + ".mlpackage")
    shutil.rmtree(base + ".mlmodelc", ignore_errors=True)
    shutil.move(str(ct.models.utils.compile_model(base + ".mlpackage")), base + ".mlmodelc")
    shutil.rmtree(base + ".mlpackage")
    os.remove(f)
    print("built", base + ".mlmodelc", W.shape, flush=True)
