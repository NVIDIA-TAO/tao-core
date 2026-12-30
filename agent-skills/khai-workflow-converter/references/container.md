# What a program sees and may do

For steps of type `docker`. Contents: [From docker run to a card](#from-docker-run-to-a-card) · [Files](#files) ·
[User and home](#user-and-home) · [The image](#the-image) · [An image that you cannot open](#an-image-that-you-cannot-open) · [GPUs and workers](#gpus-and-workers) · [Network](#network) ·
[Servers and keys](#servers-and-keys) · [Logs and progress](#logs-and-progress) · [Adapt a script](#adapt-a-script) ·
[An image that you cannot change](#an-image-that-you-cannot-change)

## From docker run to a card

KHAI builds the container itself. You say what you need in the card, and there is no place for other `docker run` options.

| In `docker run` | In KHAI |
|---|---|
| `my-image:tag` | `task.image` has a short name. The address is under `images:` in the master skill |
| The command after the image | `task.command`, a list |
| The image's `ENTRYPOINT` and `CMD` | **Not used.** Write the whole command into the card. Look it up with `docker inspect`, and keep what it did: `nice -n 5`, a `source setup.sh`, a variable that it sets |
| `-v /data/images:/images` | An input with `format: folder`, and `${inputs.images}` in the command |
| `-v $PWD/out:/out` | `${step.outputs}` |
| `-v ~/.cache:/root/.cache` | Not there. Put the files into the image, or make them an input |
| `-e NAME=value` | `task.env` |
| `-e API_KEY=…` | A [server](#servers-and-keys). Never a key in a card |
| `--gpus all`, `--gpus '"device=0"'` | `requirements.gpu`: how many. KHAI chooses which |
| `--shm-size`, `--memory`, `--cpus` | `requirements.shm`, `memory`, `cpus` |
| `--network host`, `-p 8000:8000` | Not possible |
| `--user root`, `--privileged`, `--cap-add` | Not possible |
| `-w /workspace` | Not there. Use full paths. The program starts in the working folder of the image |
| `docker compose` with several services | Several steps, or servers outside KHAI |
| `docker exec` into a container that keeps running | Each step has its own container. Put the state into an output |

This is roughly what a worker runs. `scripts/try_step.py` does the same on your machine:

```sh
docker run -d --name step --init --network none --user 1000:1000 --cap-drop ALL --security-opt no-new-privileges:true \
  --shm-size 8g --gpus '"device=0"' -v <the step's folder>:/khai/jobs/<step> --entrypoint sh <image> -c "<wait>"
docker exec step python3 /khai/jobs/<step>/inputs/skill/scripts/score.py --rows=… --out=/khai/jobs/<step>/outputs
```

## Files

| In the command | What the program sees |
|---|---|
| `${inputs.model}`, a file | A full path. The file keeps the name that it was written with, so a program can look at its ending |
| `${inputs.images}`, `format: folder` | The path of the folder, read-only |
| `${inputs.metrics}`, a JSON value | The path of a JSON file |
| `${inputs.accuracy}`, a number | The number: `0.91` |
| `${with.config}`, `type: object` or `array` | The path of a JSON file |
| `${skill.dir}` | A folder with this skill's files |
| `${step.outputs}` | An empty folder. The only place to write to. Its files that the card lists as outputs are kept, the rest is deleted |

- Take the paths from the command line. Do not guess them: they differ from step to step.
- Files that a list names, such as `images/001.jpg` in a `rows.jsonl`, do not come along by themselves. Make the folder with them an input,
  too, and join the two in the program.
- Temporary files: use a folder below `${step.outputs}` with a name that is no output, or `/tmp` when the image lets everybody write there.
- A checkpoint to go on from after a crash is lost when the step ends. A new try starts from the beginning.
- **Files of the user** must be in the data store or the model store of the site: the folders `data/` and `models/` in the gateway's working
  folder (`KHAI_WORK_DIR`), unless the site has others. KHAI tells the user when a path is outside.
- **Between two steps** KHAI moves the files itself, also between two machines. Never use `scp`, `rsync`, `ssh` or a shared disk in a step.
  Large outputs take time on the way, so do not give out what nobody reads.

## User and home

The program runs as an ordinary user of the site, given by number. The image does not know this number, so:

- `HOME` is often `/`, and cannot be written. Libraries that keep a cache there fail (Hugging Face, PyTorch, Matplotlib, Ultralytics). Set
  `env: {HOME: "${step.outputs}"}`, or the library's own variable (`HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`, `YOLO_CONFIG_DIR`, `XDG_CACHE_HOME`).
- `getpass.getuser()`, `whoami` and `~name` fail. `env: {USER: khai}` helps for the first one.
- Files in the image that only root may read (`/root/…`) cannot be read. Weights in the image belong into a folder such as `/opt/weights`, with
  `chmod -R a+rX`. Do not take `COPY --chmod=644` for a folder: the folders get 644 as well, and then nobody can open them.
- A program that writes beside its own code (`/workspace/runs`, `./outputs`) fails with "Permission denied". Give it another folder by its
  options. When it has none, let a wrapper script [copy the code](#an-image-that-you-cannot-change) to `${step.outputs}/work` and start it there.

## The image

It needs everything that the program uses, and also `sh` and `sleep`, because KHAI opens the container first and starts the program afterwards. So
`scratch` and distroless images do not work.

- **Weights and packages are in the image.** For Hugging Face, download at build time and set `HF_HUB_OFFLINE=1`:

  ```dockerfile
  FROM my-lab/vision:proven
  ENV HF_HOME=/opt/hf
  RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('org/model')" && chmod -R a+rX /opt/hf
  ENV HF_HUB_OFFLINE=1
  ```

  A model that the user should be able to change is an input, and not part of the image.
- **The address** has a tag or a digest: `registry.example.com/my-lab/vision:v1.2`, or `…@sha256:<64 digits>`. Without
  either, KHAI refuses the address. Do not take `latest`, because nobody can repeat such a run. A digest is always the same image. For a tag, KHAI
  looks up the digest at the start of the workflow, and all steps use that one.
- **It must be in a registry** that every worker can reach. An image that is only on the user's machine works with `try_step.py --image`, and not in
  KHAI. Workers need no list of images: they pull everything that the workflow names before the first step runs. When one image cannot be pulled, the plan stops there, also when only a skipped step would have used it.
- **A private registry** needs `docker login` once on each worker, by the account that runs the worker service.
- **ARM machines** (Jetson, DGX Spark) need an image for `linux/arm64`. When the same step should run on both kinds, push one address for both
  (`docker buildx build --platform linux/amd64,linux/arm64 …`).

## An image that you cannot open

The image is private, or it is only on another machine. Write the card from what the old command and the Dockerfile say, and put this list into the report, for the person who has it:

- `docker inspect <image>`: does its `Entrypoint` set something up (a conda environment, `PATH`, a license)? KHAI does not run it. Then a wrapper script has to do the same.
- `docker run --rm --entrypoint sh <image> -c "command -v sleep; command -v python3"`: are `sh`, `sleep` and the program there? One `command -v` for each name, because some shells look only at the first.
- `docker run --rm --user 1000:1000 --network none --entrypoint sh <image> -c "<a short call of the program>"`: does it work without root and without a network? When it wants a cache, set `HOME` in the card.
- Is it an x86 or an ARM image, and which tag was the one that worked?

In a wrapper for such an image, take `sh` and not `bash`, because KHAI needs only `sh`, and the image may have nothing else. You can still try the rest with a public image that has the same language: `--image python:3.12-slim --gpus none`
for `try_step.py`, and `--image vision=python:3.12-slim` for `try_workflow.py`, because a workflow can have several images.

## GPUs and workers

A **worker** is a machine with GPUs that has registered at the gateway. `khai worker list` shows them all. KHAI chooses a worker that is free and fits,
books the GPUs for the time of the step, and nobody else in KHAI uses them.

- The program sees only its own GPUs, always numbered from 0. Do not set `CUDA_VISIBLE_DEVICES`, and do not take a GPU number as a setting.
- A step without `gpu` sees no GPU at all.
- Several GPUs: `gpu: 2` gives them. The program must start its own processes, such as `torchrun --standalone --nproc-per-node=2 …`. Without a
  network, use `--standalone`, because a search for other machines hangs.
- GPU time counts for the budget of the plan: hours times GPUs. So a step that only counts or sorts should not ask for a GPU.
- **A certain machine**: `gpu_type: H200` or `gpu_type: Jetson Orin` in the card, when the step makes sense only there. When it depends on the plan, ask
  the user: `gpu_type: ${plan.deploy_on}`. See [Steps on different machines](workflow-file.md#steps-on-different-machines).
- **A measurement of speed** needs the machine for itself. Book the GPU (`gpu: 1`) also when the program hardly uses it, so that no other step runs there. A time from another machine proves nothing: do not compare it with the
  old one. When the result is too slow, let the step end well and say so (`{"ms": 27.1, "fast_enough": false}`), because a failed step stops the plan and hides the number.
- A step runs on one worker. Training over several machines is not possible.

## Network

`network: none` is the normal case, and means none: no internet, no DNS, no other container. Remove or switch off what calls out: experiment trackers
(`WANDB_MODE=offline`, or remove it), update checks, telemetry, downloads. The program then writes its numbers into an output, and KHAI keeps them.

## Servers and keys

A step can call a server, such as a language model, a labelling service or a database. The card names it, and the **site** says where it is.

```yaml
# skill.yaml
requirements: {network: [label_model], secrets: [label_model]}
```

```json
// site.json in the gateway's working folder. The admin writes it
{"servers": {"label_model": {"base_url": "https://models.example.com/v1", "model": "label-7b", "api_key_env": "LABEL_MODEL_KEY"}}}
```

The program reads:

| Variable | What |
|---|---|
| `LABEL_MODEL_URL` | The address |
| `LABEL_MODEL_MODEL` | The name of the model, when the site has one |
| `LABEL_MODEL_KEY_ENV` | The **name** of the variable that holds the key |

```python
key = os.environ[os.environ["LABEL_MODEL_KEY_ENV"]]
```

- The name has small letters, digits and `_`, and becomes capital letters in the variables. `vision_model`, `image_generator` and `image_checker` are
  taken by KHAI.
- `api_key_env` is a variable of the gateway, and its name must not begin with `KHAI_`. The key is in no file of a skill and no request, and KHAI masks it in the log.
- When the site has no key for the server, `LABEL_MODEL_KEY_ENV` is not set. Let the program say so in one clear line, when it needs one.
- A step with a listed server has a normal network, so it could reach more than this server. Say in the report what is sent where: the user approves it.
- `localhost` in `base_url` means the **gateway's** own machine. Only a worker on the same machine reaches it, and the server must listen on `0.0.0.0`. On any other worker the step does not start (`worker_not_ready`). So write
  an address that every worker reaches, when there is more than one machine.

Try it: `--server label_model=http://localhost:8000/v1,model=label-7b,key=LABEL_MODEL_KEY`. The key comes from the environment of your shell.

## Logs and progress

Everything that the program prints is in `log.txt` of the step, and the plan supervisor reads the end of it when the step fails. So let the program

- print what it does, in short lines, and without a progress bar that writes thousands of lines (`TQDM_DISABLE=1`),
- end with an exit code other than 0 when it did not do its work. An exit code of 0 with bad results is the worst case,
- print the reason as its last line: `ERROR: 3 of 200 images are missing in the folder, for example 0012.jpg`.

## Adapt a script

Before, a script that works on one machine:

```python
MODEL = "/home/ana/models/det.pt"
rows = json.load(open("../out/rows.json"))                      # left behind by the script before
model = AutoModel.from_pretrained("org/backbone")               # downloads
...
print("mAP", score)                                             # somebody reads this and decides
torch.save(model, "../out/best.pt")
```

After:

```python
parser.add_argument("--model", required=True)
parser.add_argument("--rows", required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
rows = json.load(open(args.rows))
model = AutoModel.from_pretrained("/opt/weights/backbone")      # in the image
...
(args.out / "metrics.json").write_text(json.dumps({"map": round(float(score), 4)}))
torch.save(model, args.out / "best.pt")
```

Leave the rest as it is.

**A shell script that starts several programs** can stay a shell script. [run.sh of the smallest pipeline](../assets/smallest/clean-list/clean/scripts/run.sh) shows how. Three things hide failures or
break there:

- `program | tee file` ends well when the program has failed. Write `set -euo pipefail` at the top.
- `if [ "$(program)" = 1 ]` goes on when the program has failed, also with `set -e`. Put the result into a variable first: `share=$(program)`.
- `python3 other.py` does not find the file, because the working folder is another one. Write `python3 "$(dirname "$0")/other.py"`.

## An image that you cannot change

The program is in an image that belongs to somebody else, and it wants fixed folders. Write a wrapper in `scripts/` that makes the folders which it expects, starts it, and copies its results to
`${step.outputs}`. Links to the inputs are enough when the program writes elsewhere. When it writes beside its own code, it needs a copy of this folder:

```sh
#!/bin/sh
# run.sh <photos> <config.json> <outputs>
# Before: docker run -v photos:/opt/counter/data -v configs:/opt/counter/configs -v runs:/opt/counter/runs counter:3 best
set -eu
photos=$1 config=$2 out=$3 work=$3/work
cp -r /opt/counter "$work"                          # nobody can write to /opt/counter in KHAI
chmod -R u+w "$work"
rm -rf "$work/data" "$work/configs" "$work/runs"
mkdir "$work/configs" "$work/runs"
ln -s "$photos" "$work/data"                        # the three -v options
cp "$config" "$work/configs/best.json"
sed "s#/opt/counter#$work#g" /opt/counter/entry.sh > "$work/entry.sh"      # its "cd /opt/counter" would go back to the old folder
HOME=$work sh "$work/entry.sh" best
cp "$work/runs/best/result.json" "$out/result.json"
```

- Look into the entrypoint first: `docker run --rm --entrypoint cat <image> /opt/counter/entry.sh`. When it only starts the program, leave it out and start the program yourself.
- Files under `work/` are no outputs, so they are gone when the step ends.
- When a new version of the image has other paths, this wrapper breaks. So name the exact tag or digest, and write the paths into `CONVERSION.md`. An option for the folder in the program itself
  would be better: propose it to the owner of the image.
