# From raw text to a served model: end-to-end LLMs on Ray

*A hands-on course from the Ray Summit 2024 training. You fine-tune Mistral-7B, prepare its data with Ray Data, evaluate it with vLLM and serve it with RayLLM.*

---

Most LLM tutorials stop when the training loss goes down. This one keeps going. It follows a single small model through every stage a production team cares about: shaping the data, fine-tuning on a budget, testing it against a prompt-engineered baseline, putting it behind an API, and then doing it all again as new data arrives.

The example task is small on purpose, so the whole loop fits in one sitting. Each stage still uses the same tools you would use at scale.

> **Who this is for:** engineers who know Python and have used Ray or Hugging Face before. You don't need to have fine-tuned a model.

**What you'll build, in four steps:**

1. A Ray Data pipeline that turns a public dataset into chat-format training data.
2. A LoRA fine-tune of Mistral-7B on 2 GPUs, launched from a single YAML file.
3. A batch evaluation that compares the fine-tuned model against a few-shot prompted base model.
4. An OpenAI-compatible endpoint that serves the base model and your fine-tune side by side.

---

## The map

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart LR
    subgraph build["Build it"]
        direction LR
        D["<b>Prepare data</b><br/>02_Preparing_Data<br/><i>Ray Data</i>"] --> F["<b>Fine-tune</b><br/>01_Finetuning_LLMs<br/><i>LLMForge · LoRA · DeepSpeed</i>"]
        F --> E["<b>Evaluate</b><br/>03_Evaluating_LLMs<br/><i>vLLM · Ray Data</i>"]
        E --> S["<b>Serve</b><br/>04_Deploying_LLMs<br/><i>RayLLM · Ray Serve</i>"]
    end

    S --> M["<b>Keep it fresh</b><br/>MLOps_and_LLMs<br/><i>data flywheel</i>"]
    M -. "new data, new challenger" .-> D

    classDef core fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef deep fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    class D,F,E,S core
    class M deep
    style build fill:#FAF9F5,stroke:#D1CFC5
```

The notebooks are numbered in teaching order, not pipeline order. `01` jumps straight into fine-tuning with a dataset that's already prepared, and `02` then goes back to show how that data was built.

| Notebook | What you'll learn | Key tools |
|---|---|---|
| `01_Finetuning_LLMs` | Why to fine-tune, how an LLMForge config is laid out, and how to submit and monitor a job | `anyscale.job`, LLMForge |
| `02_Preparing_Data` | The chat schema, streaming pipelines, filtering out sensitive rows, and dataset versioning | Ray Data, `datasets`, Anyscale Datasets |
| `03_Evaluating_LLMs` | Batch inference on a LoRA adapter, parsing outputs, and comparing against a few-shot baseline | vLLM, Ray Data, `transformers` |
| `04_Deploying_LLMs` | Generating a serving config, an OpenAI-compatible endpoint, and multi-LoRA serving | RayLLM, Ray Serve, `openai` |
| `MLOps_and_LLMs` | The data flywheel, champion vs. challenger, and automated retraining | Airflow + Anyscale (reading only) |

---

## The task: turn a sentence back into structure

The course uses [ViGGO](https://huggingface.co/datasets/GEM/viggo), a dataset of video-game dialogue. Normally ViGGO goes from a structured *meaning representation* to a fluent sentence. The course **inverts** it: the model reads the sentence and must recover the structure.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart LR
    IN["<b>Input: free text</b><br/><i>Dirt: Showdown from 2012 is a sport racing game<br/>for the PlayStation, Xbox, PC rated E 10+.<br/>It's not available on Steam, Linux, or Mac.</i>"]
    IN --> LLM("Fine-tuned<br/>Mistral-7B")
    LLM --> FN["<b>function</b><br/>inform"]
    LLM --> AT["<b>attributes</b><br/>name · release_year · esrb · genres<br/>platforms · available_on_steam<br/>has_linux_release · has_mac_release"]
    FN & AT --> OUT(["inform(name[Dirt: Showdown], release_year[2012], …)"])

    classDef txt fill:#FFFFFF,stroke:#9A9893,color:#1F1E1D
    classDef model fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef part fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef out fill:#1F1E1D,stroke:#1F1E1D,color:#FFFFFF
    class IN txt
    class LLM model
    class FN,AT part
    class OUT out
```

This is a good teaching task for three reasons:

- **A general model can't do it out of the box.** It has to learn the exact output grammar and a fixed vocabulary: 9 function types and a closed list of attribute names.
- **It's easy to grade.** You can parse the output and check it exactly, with no need for an LLM to act as judge.
- **It's realistic.** Turning free text into structured calls is the same job as intent detection, form filling and tool calling.

---

## Part 1: Preparing data (`02_Preparing_Data`)

### The chat schema

LLMForge expects each training example to be a conversation. The system prompt is the same in every row, and the course recommends keeping it unchanged in production. The `assistant` turn holds the answer we want the model to learn.

```python
{"messages": [
    {"role": "system",    "content": system_content},                  # same in every row
    {"role": "user",      "content": row["target"]},                   # the sentence
    {"role": "assistant", "content": row["meaning_representation"]},   # the structure
]}
```

### From a pandas loop to a streaming pipeline

The notebook first converts the data with a plain Python loop and `pandas.to_json`. That works for a few thousand rows. It then rebuilds the same step in **Ray Data**, which streams blocks through each operator across the cluster. The same code spreads across a cluster as the data grows, and a step can run on GPUs, for example a guardrail model.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart LR
    HF[("Hugging Face<br/>GEM/viggo<br/><i>streaming=True</i>")] --> R["<b>from_huggingface</b>"]
    R --> MAP["<b>.map</b>(to_schema_map)<br/><i>row → messages</i>"]
    MAP --> FIL["<b>.filter</b>(filter_opinions)<br/><i>lab: drop give_opinion rows</i>"]
    FIL --> W["<b>.write_json</b>"]
    W --> OUT[("cluster storage<br/>train/*.json")]

    PD["train.jsonl<br/><i>from the earlier pandas step</i>"] --> REG[("<b>Anyscale Datasets</b><br/>versioned · discoverable")]
    REG -. "read_json(storage_uri)" .-> RD["Ray Dataset"]

    classDef io fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef op fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef lab fill:#FBF1E6,stroke:#C96442,stroke-dasharray:4 3,color:#5E5D59
    classDef src fill:#FFFFFF,stroke:#9A9893,color:#1F1E1D
    class HF,OUT,REG io
    class R,MAP,W,RD op
    class PD src
    class FIL lab
```

```python
(
    ray.data.from_huggingface(train_streaming_ds)
    .map(to_schema_map)
    .filter(filter_opinions)       # the lab exercise
    .write_json(f"{storage_path}/train")
)
```

Two Ray Data ideas are worth remembering from this notebook:

- **Execution is lazy.** `.map` only builds a plan. Nothing runs until you call `take`, `write_*` or `materialize`, which lets Ray fuse and pipeline the operators.
- **The filter step stands in for something bigger.** The lab drops `give_opinion` rows with a string match. In production, the same slot holds a guardrail model that removes low-quality or PII rows before they reach training.

The notebook ends by uploading `train.jsonl`, the file written by the pandas step, to the **Anyscale Datasets** registry. You can then load it back as a Ray Dataset, download the raw file, or upload a new version under the same name.

---

## Part 2: Fine-tuning (`01_Finetuning_LLMs`)

### The recipe

Fine-tuning is driven by one YAML file. You submit it as an Anyscale Job that runs the `llmforge` CLI:

```python
job_config = anyscale.job.JobConfig(
    entrypoint="llmforge anyscale finetune configs/training/lora/mistral-7b.yaml",
    image_uri="localhost:5555/anyscale/llm-forge:0.5.4",
    max_retries=1,
)
job_id = anyscale.job.submit(config=job_config)
```

The config has five parts:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart TB
    CFG(["<b>mistral-7b.yaml</b>"])

    CFG --> MOD["<b>Model</b><br/>model_id: Mistral-7B-Instruct-v0.1"]
    CFG --> DAT["<b>Data</b><br/>train_path: subset-500.jsonl<br/>valid_path · context_length: 512"]
    CFG --> TRN["<b>Training</b><br/>2 GPUs · 3 epochs<br/>batch 16 / device · lr 1e-4<br/>padding: longest"]
    CFG --> OUT["<b>Output</b><br/>num_checkpoints_to_keep: 1"]
    CFG --> ADV["<b>Advanced</b>"]

    ADV --> LORA["<b>LoRA</b><br/>r = 8 · α = 16 · dropout 0.05<br/>all attention + MLP projections,<br/>embed_tokens, lm_head"]
    ADV --> DS["<b>DeepSpeed ZeRO-3</b><br/>shard params, grads, optimizer<br/>offload optimizer + params to CPU<br/>bf16"]

    classDef root fill:#1F1E1D,stroke:#1F1E1D,color:#FFFFFF
    classDef sec fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef adv fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    class CFG root
    class MOD,DAT,TRN,OUT,ADV sec
    class LORA,DS adv
```

### Why it fits on two GPUs

Mistral-7B has about 7.2 billion parameters, so its weights alone take about 14.5 GB in bf16. Full fine-tuning with Adam needs several times that for gradients and optimizer state. The recipe uses two techniques together so the job fits on a pair of mid-range GPUs:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart LR
    subgraph lora["LoRA: train far fewer weights"]
        direction TB
        X(["input x"]) --> Wf["<b>W</b> · frozen<br/>d × d"]
        X --> A["<b>A</b> · trainable<br/>d × 8"] --> B["<b>B</b> · trainable<br/>8 × d"]
        Wf --> SUM(("+"))
        B --> SUM
        SUM --> Y["output = Wx + (α/r)·BAx"]
    end

    subgraph zero["ZeRO-3 + offload: store what's left more cheaply"]
        direction TB
        CPU[("<b>CPU RAM</b> · pinned<br/>param shards · grad shards<br/>Adam state · optimizer step")]
        G0["<b>GPU 0</b><br/>activations +<br/>the current layer only"]
        G1["<b>GPU 1</b><br/>activations +<br/>the current layer only"]
        CPU -. "fetch shard" .-> G0
        CPU -. "fetch shard" .-> G1
        G0 <== "all-gather layer,<br/>then free it" ==> G1
    end

    lora ~~~ zero

    classDef frozen fill:#FFFFFF,stroke:#9A9893,color:#5E5D59
    classDef train fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef gpu fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef out fill:#1F1E1D,stroke:#1F1E1D,color:#FFFFFF
    class Wf frozen
    class A,B train
    class G0,G1,CPU gpu
    class Y,X out
    style lora fill:#FAF9F5,stroke:#C96442,stroke-width:2px
    style zero fill:#FAF9F5,stroke:#3B5B8C,stroke-width:2px
```

- **LoRA** freezes the base weights and learns a small rank-8 update for each targeted layer. With this config that's about 21.5 million trainable parameters, roughly 0.3% of the model. The result is an *adapter* of about 43 MB in bf16, not a new 14.5 GB model. That matters again in Part 4.
- **ZeRO-3 with CPU offload** splits the parameters, gradients and optimizer state across the two GPUs, then moves those shards into pinned CPU memory. The optimizer step runs on the CPU too. Each layer's weights are copied to the GPUs and gathered just before that layer runs, then freed. GPU memory ends up holding mostly activations. You trade some speed for a lot of headroom.

### Watching it train and tuning it

Once the job is submitted, the Anyscale console shows its logs, GPU utilization and memory, and the per-epoch training metrics. The notebook ends with three rules for adapting the recipe to your own data:

1. **Start from a default config** for your model.
2. **Point `train_path` and `valid_path` at your data**, and set `context_length` to your real sequence lengths.
3. **Profile, then tune.** Prefer a single large node over several small ones to cut communication. Then tune batch size, context length and padding to fill GPU memory. Use `padding: max_length` while profiling, so you measure the worst case.

---

## Part 3: Evaluating (`03_Evaluating_LLMs`)

A fine-tuned model is only worth deploying if it beats something cheaper. The notebook evaluates two configurations on the same 100 held-out test examples:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart TB
    TEST[("ViGGO test split · limit(100)")]

    TEST --> SPLIT
    TEST --> FS

    subgraph ft["Fine-tuned model"]
        direction TB
        SPLIT["split_inputs_outputs<br/><i>prompt vs. expected answer</i>"] --> TOK["<b>MistralTokenizer</b><br/><i>chat template · 2 actors</i>"]
        TOK --> FT["<b>LLMPredictor</b> · vLLM<br/>base + <b>LoRA adapter</b><br/><i>1 GPU · batch 40 · fp8 KV cache</i>"]
        FT --> PP["post_process<br/><i>regex out fn + attrs</i>"]
    end

    subgraph bl["Few-shot baseline"]
        direction TB
        FS["apply_few_shot<br/><i>20 training examples in the prompt</i>"] --> SPLIT2["split_inputs_outputs"] --> TOK2["<b>MistralTokenizer</b>"]
        TOK2 --> BL["<b>LLMPredictor</b> · vLLM<br/>base model only<br/><i>1 GPU · batch 10</i>"]
        BL --> PP2["post_process"]
    end

    PP --> CMP(["Compare accuracy"])
    PP2 --> CMP

    classDef io fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef op fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef gpu fill:#E8EEF5,stroke:#3B5B8C,stroke-width:3px,color:#1F1E1D
    classDef base fill:#FBF1E6,stroke:#C96442,stroke-dasharray:4 3,color:#1F1E1D
    classDef out fill:#1F1E1D,stroke:#1F1E1D,color:#FFFFFF
    class TEST io
    class SPLIT,TOK,PP op
    class FS,SPLIT2,TOK2,PP2 base
    class FT,BL gpu
    class CMP out
    style ft fill:#FAF9F5,stroke:#3B5B8C,stroke-width:2px
    style bl fill:#FAF9F5,stroke:#C96442,stroke-dasharray:4 3
```

The whole pipeline is ordinary Ray Data. The tokenizer and the vLLM engine are **stateful callable classes** passed to `map` and `map_batches`. Ray runs them as actors, so each one loads its model once and reuses it for every batch. This is the "expensive setup, pay once" rule from the Ray Core course, applied to LLMs.

```python
test_ds_responses = test_ds_inputs_tokenized.map_batches(
    LLMPredictor,
    fn_constructor_kwargs={"hf_model": base_model,
                           "sampling_params": sampling_params,
                           "lora_path": local_artifacts_path},
    concurrency=1,   # number of vLLM engines
    num_gpus=1,      # GPUs per engine
    batch_size=40,   # lab: raise this until GPU memory is full
)
```

### Two metrics, from easy to hard

The output follows a strict grammar, so it can be scored as a classification problem. Each response is parsed with a regex into a function type and a list of attribute names, and each is checked against the ground truth:

| Metric | Correct when… | Example |
|---|---|---|
| **Function type** | the name before `(` matches | `inform` |
| **Attribute types** | the *set* of names before each `[` matches | `{name, release_year, esrb, …}` |
| *Lab: strict attributes* | the same names appear in the same *order* | `[name, release_year, esrb, …]` |

Getting the function type right is easy, since there are only 9 choices. Getting every attribute right is much harder, so it's the more telling metric when you compare the two models. The notebooks are shipped with no saved outputs, so run them to get your own numbers.

> **For open-ended tasks,** such as summaries or chat, there is no grammar to parse. The notebook points to LLM-as-judge scoring as the usual replacement.

---

## Part 4: Serving (`04_Deploying_LLMs`)

**RayLLM** sits on top of Ray Serve and vLLM. `rayllm gen-config` asks a few questions (model, GPU type, tensor parallelism, LoRA on or off, auth) and writes a Serve YAML. `serve run` starts it locally, and `anyscale service deploy` runs the same file in production.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart LR
    C1["<b>model =</b> Mistral-7B-Instruct-v0.1"] --> API
    C2["<b>model =</b> Mistral-7B-Instruct-v0.1:aitra:qzoyg"] --> API

    subgraph svc["RayLLM on Ray Serve · OpenAI-compatible /v1"]
        direction LR
        API{{"router"}}
        subgraph rep["One replica · one GPU"]
            direction TB
            BASE[("Base weights<br/><i>loaded once</i>")]
            BASE --- L1["LoRA · viggo"]
            BASE --- L2["LoRA · another task"]
            BASE --- L3["LoRA · …"]
        end
        API --> BASE
    end

    S3[("Artifact storage<br/>lora_fine_tuning/")] -. "adapters fetched on demand<br/>(Serve multiplexing)" .-> L1

    classDef cli fill:#FFFFFF,stroke:#9A9893,color:#1F1E1D
    classDef ctrl fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef data fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    class C1,C2 cli
    class API,BASE ctrl
    class L1,L2,L3,S3 data
    style svc fill:#FAF9F5,stroke:#3B5B8C,stroke-width:2px
    style rep fill:#FFFFFF,stroke:#D1CFC5
```

This is where the small LoRA adapter pays off. One replica holds the base weights and can **serve many fine-tunes from the same batch**. You choose a fine-tune just by changing the `model` string in an ordinary OpenAI client call. Ray Serve multiplexing keeps adapter swaps rare. The notebook puts the cost at about a 10–20% latency overhead compared with the bare base model.

```python
client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="NOT A REAL KEY")
client.chat.completions.create(
    model="mistralai/Mistral-7B-Instruct-v0.1:aitra:qzoyg",   # ← the adapter
    messages=[system_message, user_message],
    temperature=0,
)
```

The lab asks the same question against the base model twice: once as is, and once with two examples added to the prompt. That way you can see for yourself how much few-shot prompting helps, and how much it doesn't.

---

## Part 5: Keeping it fresh (`MLOps_and_LLMs`)

A deployed model starts going stale on day one. The last notebook is a short reading on the **data flywheel**: production traffic becomes new training data, which becomes a better model, which attracts more traffic.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF"}}}%%
flowchart TB
    subgraph data["1 · Iterate on the data"]
        direction LR
        D1["collect new data<br/>+ user feedback"] --> D2["check quality,<br/>clean, augment"] --> D3["curate a<br/>new version"]
    end

    subgraph model["2 · Iterate on the model"]
        direction LR
        M1["fine-tune a<br/><b>challenger</b>"] --> M2["evaluate vs.<br/>the <b>champion</b>"] --> M3{"better?"}
        M3 -- "yes" --> M4["promote the challenger"]
        M3 -- "no" --> M5["keep the champion"]
    end

    PROD(["<b>Production traffic</b>"])
    data --> model
    model -- "deploy the winner" --> PROD
    data <-.-|"new traffic becomes new data"| PROD

    classDef d fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef m fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef out fill:#1F1E1D,stroke:#1F1E1D,color:#FFFFFF
    class D1,D2,D3 d
    class M1,M2,M3,M4,M5 m
    class PROD out
    style data fill:#FAF9F5,stroke:#C96442,stroke-width:2px
    style model fill:#FAF9F5,stroke:#3B5B8C,stroke-width:2px
```

Every box on the model side is a notebook you have already run: `01` trains the challenger, `03` scores both models on the same test set, and `04` serves the winner. The notebook also links to an Airflow + Anyscale example that runs the whole loop on a schedule. That repository is no longer public, so the link in the notebook is dead.

---

## Running the notebooks

Unlike the Ray Core notebooks in this repo, **this course can't run on a laptop.** It was written for an Anyscale workspace with GPUs, and it depends on that platform:

| Needs | Used for |
|---|---|
| An Anyscale workspace with the `anyscale` SDK | Jobs, the model registry, Datasets, Services |
| The LLMForge image (`anyscale/llm-forge:0.5.4`) | Fine-tuning in `01` |
| 2 GPUs for training (`num_devices: 2`) and 1 for inference. The course's serving example uses an A10 | `01`, `03`, `04` |
| `ray[data,serve]`, `vllm`, `transformers`, `datasets`, `openai`, `rich` | `02`–`04` |
| The `rayllm` CLI | `04` |
| AWS CLI access to the public `anyscale-public-materials` bucket | Base weights, test data, backup adapters |

Two config files come with the notebooks:

| File | What it is |
|---|---|
| `mistral-7b.yaml` | The LLMForge fine-tuning recipe: model, data paths, hyperparameters and LoRA settings |
| `zero_3_offload_optim+param.json` | The DeepSpeed ZeRO stage 3 config, which offloads optimizer state and parameters to CPU |

A few practical notes:

- **Config paths.** `01` refers to `configs/training/lora/mistral-7b.yaml`, and that file refers to `configs/deepspeed/zero_3_offload_optim+param.json`. In this folder, both files sit at the top level. Either move them into those folders or edit the two paths.
- **No fine-tuning job of your own?** `03` and `04` each include a *Backup* cell that downloads an adapter trained earlier (`…:aitra:qzoyg`) from S3, so you can skip straight to evaluation and serving.
- **Replace the job ID.** Both `03` and `04` contain `job_id="prodjob_123"`, with a 🔄 REPLACE marker. Put your own job ID there.
- **Time-boxing.** Training uses a 500-example subset, and evaluation uses 100 test rows. Raise both limits once the pipeline works.
- **Versions move.** The course used LLMForge 0.5.4 and the vLLM and RayLLM releases of September 2024. Newer open-source Ray releases include `ray.llm` for LLM batch inference and serving, which covers much of what RayLLM did. Expect API differences if you use newer versions of these tools.

---

## Where to go next

- **Back to the primitives:** the Ray Core course in the [parent folder](../) explains the tasks, actors and object store that everything above runs on.
- **Anyscale docs:** [fine-tuning with LLMForge](https://docs.anyscale.com/llms/finetuning/intro/) and the [deploy-LLMs template](https://docs.anyscale.com/examples/deploy-llms/).
- **Multi-LoRA serving in depth:** [Multi-LoRA deployment](https://docs.ray.io/en/latest/serve/llm/user-guides/multi-lora.html) in the Ray Serve LLM docs.
- **The original material:** the [Ray Summit 2024 end-to-end LLMs course](https://github.com/anyscale/templates/tree/main/archive/events/2024-ray-summit/ray-summit-end-to-end-llms), archived in `anyscale/templates`.
