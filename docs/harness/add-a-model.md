# Add a model of your own

You can add a model to KHAI without a change of KHAI's Python code. The model comes in an image. KHAI asks the image what the
model is like, and the plans of the site can use it from then on. This page shows how, with SegFormer as the example. Its code
is in [tao-pytorch](https://github.com/NVIDIA-TAO/tao-pytorch) already, and KHAI itself does not know it.

Status: implemented. In the tests, made-up models go through whole plans, with local processes in place of Docker. The real
programs of SegFormer have run one whole DEFT loop on a GPU, also as plain processes and with a small made-up data set.
KHAI's own model has run the loop in real containers on a GPU. SegFormer has not.

## What you can add

| Your model | What you write | Change of KHAI's Python code? |
| --- | --- | --- |
| It does a task that KHAI knows, and reads a data format that KHAI knows | The model in an image | No |
| It needs a new task or a new data format | Also the task and its score in KHAI, and the analysis of its failures in `tao-data-services` | Yes |

KHAI knows the tasks in [`khai/core/cv/catalog/tasks/`](../../khai/core/cv/catalog/tasks/), such as `segmentation.semantic.v1`
or `detection.boxes.v1`. How a failure of each of them is analyzed is in `tao-data-services` already.

One thing to know first:

- **Only the admin of the site can add a model**, because its programs run on the workers.

## 1. Put the model into an image

The model needs its code and a description. The guide for both is in the PyTorch package: `khai_pytorch/docs/PACKS.md`, "Add a
model". For SegFormer all this is done. These lines of its description are the most important ones:

```yaml
id: segformer
tasks: [segmentation.semantic.v1]
data_format: semantic.class-mask
operations: [predict, evaluate, train, analyze, embed, mine, infer]
```

- **The DEFT loop needs `evaluate`, `mine` and `train`.** The Model Gear needs `export` too.
- **A search for better training settings (HPO)** tries out the settings that the configuration of the model marks for it
  ([how](../core/cv-configuration.md#settings-that-a-search-can-try-out)).
- **Settings for several GPUs**: with `num_gpus` and `gpu_ids` in its configuration, a training can use several GPUs. Without
  them, each step of the model gets one GPU.

Then build the image, for example with `make image` in `khai_pytorch/`. An older image cannot tell KHAI what its models are
like, so build it again even if the model was in it before.

## 2. Check it, before KHAI knows it

Ask the image by hand, and give the answer to KHAI. You need no gateway and no GPU for that:

```sh
docker run --rm registry.example.com/my-pytorch:1.0 describe > models.json
khai workflow check --model segformer --description models.json
```

```text
ok     segformer         it reads semantic.class-mask data, and its score is miou. Each step runs on one GPU
ok     data-gear/evaluate     evaluate.segformer in the image of models.json
ok     data-gear/analyze      analyze.segformer.semantic in the image data_services
ok     data-gear/mine         mine.segformer in the image of models.json
ok     data-gear/train/train  train.segformer in the image of models.json
note   data-gear/generate     not in the workflow: neither the request nor the model segformer names a synthetic method, so every round mines the data pool
ok     hpo               a search can try out train.lr, train.weight_decay, train.decoder_lr_multiplier
note   model-gear        not for this model: the gear model needs an answer to this question (string): The device that the model will run on, such as Jetson AGX Thor
note   model-gear        not for this model: the gear model needs an answer to this question (string): The type of its GPU, as the worker on it registers it
note   a request         has to name the file of a start model: the model brings none
note   a request         has to give scoring/segmentation.semantic.v1/class_ids: The ids of the classes in the masks, in the order of the model's outputs.
note   data-gear/SKILL.md     the gateway does not take this model from the image of models.json yet. Write in the front matter of …/khai/skills/data-gear/SKILL.md: images: {<a name>: <its address>}, models: {segformer: <that name>}. Then start it again
```

- `ok`: this part works with the model, and with which program.
- `note`: something that a user or the admin has to know, or that KHAI cannot do with this model.
- `error`: nobody could plan with the model. The command then ends with exit code 1.

The command makes a small plan with one round of the DEFT loop, on a site that it makes up, and compiles the workflow of that
plan. It uses the same code as the gateway. It runs nothing, so a mistake in the programs of the model shows only when a step
runs.

## 3. Name the image and the model

1. **Push the image** to a registry that the workers can reach.
2. **Name the image and the model** in the front matter of `khai/skills/data-gear/SKILL.md`, beside KHAI's own images:

   ```yaml
   images:
     pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:…
     data_services: ghcr.io/nvidia-tao/khai-data-services@sha256:…
     deploy: ghcr.io/nvidia-tao/khai-deploy@sha256:…
     my_pytorch: registry.example.com/my-pytorch:v1.0        # new
   models:
     segformer: my_pytorch                                   # new: this image has the model
   ```

   The name of the image has small letters, digits and `_`. Name every model that you want to use; the others of the image stay
   unknown. When KHAI's own image has the model, name that one: `models: {segformer: pytorch}`. The search (`hpo`) takes
   the model from the same image, so you write this only once.
3. **Start the gateway again.** It reads the skills only at its start. A gateway in OpenShell or in Docker has the skills in its
   image, so build that again first (`khai/scripts/build_image.sh`).

The workers need no change: they pull what the gateway names. For a private registry, log in to it on each worker, as the user of
the worker's service (`docker login`).

KHAI then asks the image by itself, on the first worker that is connected. It starts a container that prints the description and
ends. That needs no GPU. The answer is saved with the address of the image, so KHAI asks each address only once. So give a new
version of the image a new tag, or use its digest.

Until the answer is there, a request for the model is refused, and the message says what KHAI waits for. The same command shows
it too, now without a file:

```sh
khai workflow check --model segformer
```

## 4. Use it

The user asks for it in the chat. For SegFormer:

> Fine-tune segformer on `<data>/` (proxy/ validation, mining_pool/ mining). Start from `<models>/segformer-b2.pth`, with 4
> classes (ids 0 to 3) and images of 512 pixels. DEFT 1 round, 1 epoch. Target proxy miou >= 0.50. Budget 2 GPU-hours. Propose
> the plan.

Two things are in this request because the check has asked for them: the start model, and the ids of the classes. The settings of
the model (`num_classes`, `img_size`, the backbone) have to fit the start model. For a public SegFormer release, the script
`khai_pytorch.ops.models.segformer.scripts.setup` writes the file of the start model and the settings that fit it.

Everything else is as for a model of KHAI: the same workflow file, the same steps, the same limits. The steps `data-gear/evaluate`,
`data-gear/mine` and `data-gear/train` run in the image of the model, and all others in KHAI's own images.

## What holds for such a model

- **A new version of the image**: write its address into the front matter of `data-gear`, and start the gateway again. KHAI asks the
  new image. A gear that is running keeps the image that it began with, and the next gear of that plan takes the new one. Finished
  steps of the old image are not used again in the new one.
- **A new plan waits for the new image.** Until it has answered, KHAI refuses requests for its models, and it does not approve
  proposals that name them. The proposal stays, so the user can approve it a little later.
- **You can take over a model of KHAI**: name `siglip2-pas` with an image of your own. KHAI then uses the description of
  your image in place of its own.
- **A model that is not in the front matter any more**: its plans can still be read, but they cannot start another gear.
- **The front matter names the image, not the description of the model.** Only the image knows what its models are like.

## When it does not work

| KHAI says | What to do |
| --- | --- |
| `KHAI has not asked its image … yet` | The gateway has just started, or no gateway has run since the change. Wait a moment, or start it |
| `KHAI asks its image …, and that waits for …` | It waits until a worker is connected, or until a worker has pulled the image |
| `KHAI could not ask its image …` | The message has the reason, such as a registry that refuses the worker, or a program that failed. After a problem with a worker or a registry KHAI asks again by itself, first after 5 minutes and in the end once an hour, for about a day. After any other problem, start the gateway again when you have repaired it |
| `its image … was built with an older KHAI` | Build the image again |
| `its image … does not have it. It has: …` | The name under `models` is wrong, or the image has other models |
| `its image … describes it in a way that KHAI cannot use: …` | The description needs a repair. `Unknown task profile` means that KHAI does not know the task of the model |
| `… does not permit every operation … needs: it has no mine` | The model cannot do this step, so this kind of work is not for it |

How KHAI does it: [`cv/site_models.py`](cv-workflow-plans.md#the-models-of-a-site).
