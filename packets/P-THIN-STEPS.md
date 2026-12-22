~~~text
id:         P-THIN-STEPS
track:      T-HW
module:     probes/chunk-mm
status:     built
owner:      ix-astra
depends:    none
produces:   Measure thin prompt kernels at model shapes and compare against identical CPU-checked order
ladder:     L4 [S] hardware performance under a bitwise equality check against the draft host at 3b7eaed [S].
acceptance: Use fixed instructions and ids, compare every output to the stock kernel, record isolated timing and a repeated whole-engine step.
branch:     pk/P-THIN-STEPS
~~~

## Paired draft verification steps

Use the same Swift host and model. Only the two Metal libraries vary.
The probe runs every head of each complete input chunk. It checks the
whole scratch space, KV caches, convolution history, token and generated
buffers after every pair. It excludes the first 2 chunks [S] from timing.
An incomplete tail is reported and excluded. The paired difference is
second minus first. Repeat with the library order reversed.

~~~sh
taskpolicy -b nice -n 19 swiftc -O -j 2 engine/{Weights,Profile,Engine,Draft}.swift \
  probes/chunk-mm/steps.swift -o /tmp/ix-steps
probes/harness/ixprobe "steps-$(date +%s)" --lease gpu,mem --repeat 1 -- \
  taskpolicy -b nice -n 19 /tmp/ix-steps "$MODEL" "$IDS" 8 "$BASE" "$TRIAL"
~~~

Keep an identical table beside each library or omit it from both.
Use distinct input files for chat, code and prose. Build the libraries
from the same checkout with just the kernel change under test.

The first experiment was E-THIN-EXPERTS on 3b7eaed [S], with 58 complete
chunks [M] over those prompts in each direction. No state differed.
The packet records the isolated kernel and shorter paired measurements.
