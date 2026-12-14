# Build and run the custom Q8 model

The shortest path uses the released adapter. It requires no training data.
Start in a fresh clone. Keep the model files outside Git.

## 1. Check the machine

The reference machine used an Apple M5 Max, 40 GPU cores, 128 GiB of unified memory,
Python 3.12 and Splash 1.7.8. The runtime file occupies about 56 GiB.
Allow at least 200 GiB of free space for the base, draft, conversion output and temporary files.
The original two-stage merge needs another 112 GiB. Allow extra space for caches.
The MLX training copy is separate. You do not need it for this build.

The examples use Bash on macOS, Git, curl, uv and Homebrew.
Check the current [Splash requirements](https://github.com/incoai/splash) before you start.
Use a dedicated local account for experiments. Do not expose the model service to the network.

```bash
git clone https://github.com/ErneG/qwen4-35b-mlx-lab.git
cd qwen4-35b-mlx-lab
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r environments/build.txt
mkdir -p "$HOME/models/rt" "$HOME/models/logs"
```

## 2. Fetch and check the adapter

The asset contains only the trained tensors. Git contains the matching configuration.
The path metadata from the training machine was removed. Use the supplied merger.
Generic PEFT loaders can apply the module suffixes to extra layers.

```bash
curl -fL --retry 3 https://github.com/ErneG/qwen4-35b-mlx-lab/releases/download/v1.0.0/adapter_model.safetensors \
  -o adapter/adapter_model.safetensors
python3 scripts/verify_model.py
```

## 3. Get the two upstream checkpoints

The base and draft have different owners. The [manifest](adapter/upstream.json)
pins their revisions and file hashes. Keep `tokenizer-compat` inside the base directory.
Use an empty destination for each download. The base download is large.

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --local-dir "$HOME/models/Qwen4-35B-A3B"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --local-dir "$HOME/models/Qwen4-35B-A3B-Dflash2"
python3 scripts/ensure-inputs.py --full
python3 scripts/verify_model.py --base "$HOME/models/Qwen4-35B-A3B"
```

The first command after the downloads reads all 33 base shards and the draft.
The second checks both adapter files and all 170 target names, dimensions and data types.

## 4. Convert to GGUF

GGUF is the model file format that Splash reads. Q8_0 is the 8-bit weight format.
The build script checks the converter revision and refuses to replace an existing output.
It pins the [GGUF metadata](adapter/gguf-metadata.json) to the original build.
The first command after checkout is a short test. It writes a temporary header and checks
the adapter matrices. The last command builds the full model.
It adds each adapter update in FP32, rounds to the original BF16 data type, then quantizes.
Keep the laptop on AC power. Leave the converter running until the final digest prints.

```bash
git clone https://github.com/ggml-org/llama.cpp.git "$HOME/models/rt/llama-src"
git -C "$HOME/models/rt/llama-src" checkout --detach 9b2d8001a3c9a1451e5de7cc480833801b8f4b82
./scripts/build-q8.sh --check-adapter
./scripts/build-q8.sh
```

Check the converter log for `applied 170 / 170`. Stop if it reports missing merges.
The [inline converter](heretic/r6/convert_inline.py) saves space.
The original build used the following two-stage route. Choose one route.
Use the original directory name to keep the model metadata consistent.
This example keeps the merged weights so that you can inspect them.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
m="$HOME/models"
name=Qwen4-35B-A3B-r4-expo40-ls30
mkdir "$m/$name-GGUF"
./bin/gpu-lock --try python3 -I heretic/merge_lora.py adapter "$m/Qwen4-35B-A3B" "$m/$name"
./bin/gpu-lock --try python3 "$m/rt/llama-src/convert_hf_to_gguf.py" \
  "$m/$name" --outtype q8_0 --outfile "$m/$name-GGUF/$name-Q8_0.gguf"
shasum -a 256 "$m/$name-GGUF/$name-Q8_0.gguf"
```

The original runtime file has 912 tensors. Its SHA-256 is
`3d93b0fd7feba27c543064a0a880e0409b8aff480983646a83d0496408563a16`.
The [short test](scripts/check-conversion.py) reproduced the header and the directory for all
912 tensors. The converter applied each of the 170 updates once. It combined some projections
into a single matrix. All 140 affected matrices matched the [reference hashes](adapter/gguf-check.json)
byte for byte. The short test skips the unchanged weights and removes its temporary output.
The release check did not repeat the full conversion. Check the final digest after a full build.
If it differs, check the source revision, tokenizer, metadata and conversion environment.

## 5. Start and test Splash

```bash
brew install incoai/tap/splash
./scripts/serve-custom.sh
```

Homebrew can supply a later version. Record the version when comparing results.
The custom launcher sets port 8301. The underlying server script defaults to stock on 8300.
Both use the upstream model ID on the wire. Check which file you loaded.
Run this in another terminal. Stop the foreground server with Control-C before benchmarking.

```bash
curl -fsS http://127.0.0.1:8301/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"reasoning_effort":"low","max_tokens":512}'
```

For an OpenAI-compatible client use `http://127.0.0.1:8301/v1`.
For an existing T3 Code installation, the optional [local wrapper](t3/claude-qwen-heretic-local)
uses the Claude Code CLI, jq and the local Messages endpoint.
It expects an already running server. The published wrapper leaves other servers alone.
Check the URL and fixed port in [the settings](t3/qwen-heretic-settings.json) before use.
The dummy local authentication value grants no access to a cloud provider.
Review client permissions independently. Start with a read-only project.

## 6. Reproduce the controls

The [benchmark guide](BENCHMARKS.md) separates offline checks and live inference.
The [training notes](TRAINING.md) describe the separate MLX path and missing inputs.
