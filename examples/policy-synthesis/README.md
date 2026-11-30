# Policy synthesis on a small model

Run the whole post-training path on a small decoder using CPU or a registered
ROCm runtime. The scripted teacher and synthetic simulator cases make this a
quick check of collection, matched supervised training, checkpoint generation,
and scoring. Use a real coding teacher and a larger held-out suite for a
capability experiment. [Policy synthesis guide](../../docs/post-training.md#policy-synthesis-from-readable-simulator-source)

## Collect a fixture bundle

With the Lab environment activated, copy the recipe and the shared
instruction examples into a fresh directory outside Git. Start the fixture
teacher in its own terminal.

```sh
PILOT="$HOME/klab-policy-pilot"
mkdir -p "$PILOT"
cp -r examples/policy-synthesis examples/post-training "$PILOT/"
cd "$PILOT/policy-synthesis"
python fixture_teacher.py
```

In a second terminal with the Lab environment activated, collect and verify
the bundle. The teacher returns two matched training rows and a policy
validation row. The bundle also carries the shared instruction replay. Stop
the fixture teacher with Ctrl-C once collection finishes.

```sh
cd "$HOME/klab-policy-pilot/policy-synthesis"
export KLAB_WORK_DIR="$PWD/state"
klab data synthesize-policies collection.yaml --id smoke
klab data synthesize-policies --verify state/policy-synthesis/smoke
klab tokenizer train tokenizer.yaml
```

## Train on CPU

First train the instruction parent. Then run both supervised arms from the
same parent and on the same validation data.

```sh
klab train parent.yaml --run-id policy-parent
klab config compose parent.yaml one-shot.overlay.yaml --output one-shot.yaml
klab try revised.yaml --vs one-shot.yaml
klab report TRY_ID --json
```

Use the baseline and candidate `run_id` and the generation named in each
arm's checkpoint record. Run the same evaluation on both arms.
The fixture decoder may emit invalid policies, which the evaluator counts.

```sh
klab eval RUN_ID --runs-dir state/lab/runs --checkpoint GENERATION \
  --policy-synthesis development.yaml
```

## Train on ROCm

Use a runtime already registered on the ROCm host. The recipe uses FP32 and
the same model, data, and budgets as the CPU example. The
[runtime guide](../../docs/runtime.md#register-an-interpreter)
covers host setup and registration. For a fresh run use these commands
instead of the CPU training and evaluation commands above.

```sh
klab train parent.yaml --run-id policy-parent --backend rocm --runtime "$ROCM_RUNTIME"
klab config compose parent.yaml one-shot.overlay.yaml --output one-shot.yaml
klab try revised.yaml --vs one-shot.yaml --backend rocm --runtime "$ROCM_RUNTIME"
klab eval RUN_ID --runs-dir state/lab/runs --checkpoint GENERATION \
  --backend rocm --runtime "$ROCM_RUNTIME" --policy-synthesis development.yaml
```

## Run a teacher-backed pilot

In a fresh copy of the example, replace the teacher entry in `collection.yaml`
with your served coding model, pinned revision, and loopback endpoint. Update
the data license for your replay and teacher outputs. Keep the match and
validation checks and confirm `training_inputs_ready` in the verified receipt.
Add distinct collection tasks and a larger development suite. Use the paired
sweep below with the composed configuration. Increase
the training target budget equally in both arms if the smoke budget produces
no useful generations. Record completion rate, invalid programs, and
generation cost.

```sh
klab sweep sweep.yaml
```

On ROCm add `--backend rocm --runtime "$ROCM_RUNTIME"`.
Use the resulting evidence to decide whether to run the same comparison with
a DarkMatter instruction checkpoint.
