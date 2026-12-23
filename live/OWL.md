# GUI-Owl on one consumer GPU

This experimental Linux X11 path grounds a **single click**. It uses the GUI-Owl tool-call prefix, decodes nine tokens with a static CUDA graph, checks the coordinate bounds and translates the result to FlashCUA RIL. AUV sends the click. The model receives only pixels and the instruction. The target and click events belong to the benchmark.

The model, processor and fixed image dimensions stay resident during a benchmark. Each replay runs vision, prefill and decode. Changing the instruction or dimensions requires a new Owl instance. This standalone path skips Modal, the Live vLLM patches, Blackwell verification kernels, audio, network transport and task history. It has no planner or keyboard policy.

## Run

Use a disposable X11 desktop without personal data. The benchmark sends real clicks. The direct path omits AUV recording and writes one raw frame into a private temporary directory in /dev/shm. The recorded control uses temporary MCP artifact storage. Both delete their temporary files on normal exit.

Tested with Linux x86-64, Python 3.13.9, PyTorch 2.10.0 cu130, matching torchvision 0.25.0, Transformers 4.57.6, Accelerate, Pillow, Tk, Xvfb, xauth, Rust and AUV's Linux X11 build dependencies. Run from the fork root. Place [GUI-Owl-1.5-2B-Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct/tree/528ceaec795bbfbe6103bd79e03db849feadfb24) in ./owl. The graph accesses Transformers internals, so keep its version pinned. The GPU preprocessing path assumes this checkpoint's 16px patch size, 2x2 merge, temporal duplication and 0.5 normalization.

Build with an [AUV](https://github.com/moeru-ai/auv) checkout containing e7b6af19. The script patches a temporary archive and installs ./direct. Supply ./auv with X11 MCP support for the recorded arm only.

```sh
bash tools/owl/build.sh /path/to/auv
python live/test_owl_local.py
OWL_TEST_DISPLAY=1 OMP_NUM_THREADS=2 xvfb-run -a -s '-screen 0 1920x1080x24 -nolisten tcp' \
  python live/bench_owl.py 768x448 recorded direct fast gpu
```

For a single target on an existing isolated 1920x1080 display, run `python live/owl_point.py 'Click the green circle'`. This prints a proposed click. Add `--apply` to send one click after checking that the frame stayed unchanged. A valid coordinate can still miss the intended target.

## Measurement

Each arm starts from the same seed and discards three warmups. Set OWL_SEED and OWL_TRIALS to change the default 123 and 30. Rows with i >= 0 are measured. The ms array contains capture and CPU resize if applicable, preprocessing submission, model through synchronized token readback, action through Tk event processing, and total. CUDA work can cross stage boundaries. Use total for comparison. The clock starts after drawing each target. Count a hit only for one Tk button press inside its 24px radius. Each trial advances even on a miss. This measures warm grid pointing, not browser reaction time or OSWorld completion.

| Arm | Capture and input | Image processing |
| --- | --- | --- |
| recorded | Persistent MCP with WebP artifacts | Pillow and Transformers |
| direct | Persistent driver, default delay | Pillow and Transformers |
| fast | Persistent driver, zero button delay | Pillow and Transformers |
| gpu | Same as fast | CUDA resize and patch packing, dimensions divisible by 32 |

Zero delay affects both button edges. Test app compatibility before opting in. CPU and GPU resizing can differ at pixel boundaries. Recheck hit rate when changing resolution.

## RTX 3090 probe

Single GPU on a shared Kubernetes node, GUI-Owl 1.5 2B Instruct BF16, 1920×1080 Xvfb. Run with OWL_SEED=421 OWL_TRIALS=100 and arguments `768x448 gpu recorded`. These are sequential arms with the same 100 draws, including repeated target positions. Time excludes model loading, graph capture and display rendering.

| Path | Hits | Median | P95 |
| --- | ---: | ---: | ---: |
| MCP with recording | 100/100 | 272.05 ms | 298.98 ms |
| GPU preprocessing and low-delay direct AUV | 100/100 | 202.56 ms | 212.13 ms |

The measured x86-64 helper used AUV e7b6af19 with Enigo delay set at session construction. The small helper included here uses the equivalent session method and was checked separately on Linux arm64. The recorded control used AUV 0.0.34. The direct path gives up durable run recording. No speedup over upstream FlashCUA is inferred.

On a separate 30-target sweep, GPU preprocessing at 768×448 hit 30/30. At 512×288 it hit 25/30 on each of two repetitions of the same sequence despite a lower pooled median of 167.09 ms. Small targets can be sensitive to input resolution.
