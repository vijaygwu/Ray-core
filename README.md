# Three primitives, one cluster: a field guide to Ray Core

*Notes and notebooks from the Ray Summit 2024 Ray Core Masterclass, covering its architecture, best practices and internals.*

---

Most distributed systems ask you to learn a new way of writing programs. Ray takes a different route. It gives you three primitives and lets you keep writing ordinary Python:

- **Tasks:** functions that run somewhere else.
- **Actors:** classes whose state lives somewhere else.
- **Objects:** values that can be shared across the cluster without copying them over and over.

This repository is a guided path through those three ideas. It starts with a single decorator and ends inside the raylet's scheduler. Each notebook pairs a small, runnable example with the mental model behind it, so you learn both *what to type* and *why it is fast*, or why it isn't.

> **Who this is for:** engineers with intermediate Python and some exposure to Ray or distributed systems. The notebooks were recorded on Ray 2.36 and Python 3.11.

---

## The map

The course is written to be read in order. Each notebook adds exactly one new idea to the previous one.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart TB
    subgraph p1["Part I · The primitives"]
        direction LR
        A["<b>Quick tour</b><br/>1_core_examples"] --> B["<b>Tasks</b><br/>Ray_Core_1<br/><i>+ ex_01</i>"]
        B --> C["<b>Objects</b><br/>Ray_Core_2<br/><i>+ ex_02</i>"]
        C --> D["<b>Actors I</b><br/>Ray_Core_3<br/><i>+ ex_03</i>"]
        D --> E["<b>Actors II</b><br/>Ray_Core_4<br/><i>+ ex_04</i>"]
    end

    subgraph p2["Parts II–IV · Going deeper"]
        direction LR
        F["<b>Patterns</b><br/>Ray_Core_5"] --> G["<b>Internals</b><br/>2_task_lifecycle"]
        G --> H["<b>Compiled DAGs</b><br/>Ray_Core_6"]
    end

    p1 --> p2

    classDef core fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef deep fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    class A,B,C,D,E,F core
    class G,H deep
```

| Notebook | What you'll learn | The example |
|---|---|---|
| `1_core_examples` | `@ray.remote`, `ray.get`, task graphs, actors, `ray.put`, `ray.wait` | Squares, sums and a small accounting ledger |
| `Ray_Core_1_Remote_Functions` | Tasks, and when parallelism actually pays off | Fibonacci, a Monte Carlo estimate of π, image augmentation |
| `Ray_Core_2_Remote_Objects` | The object store, and passing by value vs. by reference | Torch tensors, batch inference on NYC taxi data |
| `Ray_Core_3_Remote_Classes_part_1` | Stateful actors and actor handles passed to tasks | A method-call counter, a progress bar for π |
| `Ray_Core_4_Remote_Classes_part_2` | The tree-of-actors pattern and `ActorPool` | A supervisor training three regressors, pooled inference |
| `Ray_Core_5_Best_Practices` | Anti-patterns that quietly destroy speedup | Side-by-side timings for the bad and good versions |
| `2_task_lifecycle_deep_dive` | Raylets, leases, ownership, scheduling strategies | `SPREAD`, placement groups, node affinity |
| `Ray_Core_6_ADAG_experimental` | Compiling actor graphs to skip per-call overhead | An echo pipeline, GPU-to-GPU tensors over NCCL |

A second, self-contained course, **end-to-end LLMs**, lives in [`end-to-end-llms-enough-limited-dog/`](end-to-end-llms-enough-limited-dog/). It covers fine-tuning Mistral-7B, preparing data with Ray Data, evaluating with vLLM and serving with RayLLM.

---

## Part I: The three primitives

### Tasks: a function call that returns a promise

Put a decorator on a function and call it with `.remote()`. Instead of a value, you get back an `ObjectRef` right away. That's a future pointing at a result that doesn't exist yet. The work runs in the background on whatever worker the scheduler picks.

```python
@ray.remote
def square(x):
    return x * x

ref = square.remote(3)   # returns immediately
ray.get(ref)             # 9, and blocks until it's ready
```

Because refs can be passed as arguments to other tasks, you can build a *task graph* without ever saying "run this, then that." Ray works out the dependencies from the data itself:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart LR
    drv(["your code"]) --> s2["square.remote(2)"] & s4["square.remote(4)"] & s5["square.remote(5)"]
    s2 --> m["mult.remote(·,·)"]
    s4 --> a["add.remote(·,·)"]
    s5 --> a
    s2 ~~~ a
    a --> m
    m --> r(["ray.get → 164"])

    classDef task fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef out fill:#1F1E1D,stroke:#1F1E1D,color:#FFFFFF
    class s2,s4,s5,a,m task
    class r,drv out
```

The three `square` calls run in parallel. `add` starts as soon as its two inputs exist, and `mult` waits only for what it needs.

### Objects: share once, reference everywhere

Each node runs a shared-memory **object store**. `ray.put(x)` places a value there once, and any task on any node can then read it through its ref. Exactly *how* you pass a ref decides what the task receives:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart TB
    subgraph driver["Your driver"]
        put["ref = ray.put(big_list)"]
    end

    put --> t1["echo.remote(ref)"]
    put --> t2["echo.remote([ref])"]

    t1 --> v1["Task receives <b>big_list</b><br/>Top-level refs are resolved for you"]
    t2 --> v2["Task receives <b>[ObjectRef]</b><br/>Nested refs stay refs: call ray.get yourself"]

    classDef ok fill:#EAF3EA,stroke:#4A7C59,color:#1F1E1D
    classDef warn fill:#FBF1E6,stroke:#C96442,color:#1F1E1D
    class v1 ok
    class v2 warn
    style driver fill:#FAF9F5,stroke:#D1CFC5
```

This sounds like a detail until you pass a 200 MB model to a thousand tasks. That's why `Ray_Core_2` and `Ray_Core_5` keep coming back to it.

### Actors: state that lives on the cluster

A task forgets everything when it returns. An **actor** is a class turned into its own long-lived process. Its methods run one at a time, in order, against its private state. Actor handles can be passed around like any other value, which opens up a useful set of patterns:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart TB
    progress ~~~ tree ~~~ pool

    subgraph progress["Pattern 1 · Shared progress tracker (Ray_Core_3)"]
        direction LR
        T1["sampling_task 1"] -- report_progress --> P("ProgressPIActor")
        T2["sampling_task 2"] -- report_progress --> P
        T3["sampling_task N"] -- report_progress --> P
        D1["driver"] -- get_progress --> P
    end

    subgraph tree["Pattern 2 · Tree of actors (Ray_Core_4)"]
        direction TB
        S("Supervisor") --> W1("RFRActor<br/>random forest")
        S --> W2("DTActor<br/>decision tree")
        S --> W3("XGBoostActor")
    end

    subgraph pool["Pattern 3 · ActorPool of 6 actors, 3 shown (Ray_Core_4)"]
        direction LR
        Q["12 parquet shards"] --> AP{{"ActorPool"}}
        AP --> B1("NYCBatchPredictor")
        AP --> B2("NYCBatchPredictor")
        AP --> B3("NYCBatchPredictor")
    end

    classDef actor fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef task fill:#F5F0E8,stroke:#C96442,color:#1F1E1D
    class P,S,W1,W2,W3,B1,B2,B3 actor
    class T1,T2,T3,D1,Q task
    style progress fill:#FAF9F5,stroke:#D1CFC5
    style tree fill:#FAF9F5,stroke:#D1CFC5
    style pool fill:#FAF9F5,stroke:#D1CFC5
```

**A rule of thumb from the course:** use a task when the work is a pure function of its inputs. Use an actor when the work is expensive to *set up*, such as loading a model, opening a connection or building a dataset split, and you want to pay that cost once.

---

## Part II: Patterns that keep the speedup

Ray makes parallelism easy to write and just as easy to undo by accident. `Ray_Core_5` times each of these mistakes against its fix.

### 1. Don't `ray.get` inside a loop

`ray.get` blocks. Call it inside a list comprehension and each task waits for the previous one to finish, so you've rebuilt a serial program with extra network hops.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
gantt
    title 4 tasks of 0.5 s each
    dateFormat  ss.SSS
    axisFormat  %-S.%L s
    tickInterval 500millisecond

    section ray.get in a loop
    task 0 :crit, a0, 00.000, 0.5s
    task 1 :crit, a1, after a0, 0.5s
    task 2 :crit, a2, after a1, 0.5s
    task 3 :crit, a3, after a2, 0.5s

    section one ray.get
    task 0 :b0, 00.000, 0.5s
    task 1 :b1, 00.000, 0.5s
    task 2 :b2, 00.000, 0.5s
    task 3 :b3, 00.000, 0.5s
```

```python
# Slow: serialized
results = [ray.get(work.remote(x)) for x in xs]

# Fast: submit everything, then wait once
results = ray.get([work.remote(x) for x in xs])
```

### 2. Don't make tasks too small

Every task pays a fixed cost to be scheduled, serialized and sent back. When the work takes microseconds, that overhead is most of the runtime. The fix is to batch: 100,000 tiny calls become 100 tasks of 1,000 calls each.

### 3. Pipeline with `ray.wait`

`ray.wait(refs, num_returns=1)` hands back whatever has finished so far. You can process results as they arrive, instead of waiting for the slowest straggler before you start the next step.

### 4. `ray.put` large arguments once

Passing a large NumPy array to ten tasks *by value* serializes it ten times. Passing `ray.put(array)` serializes it once, and every task reads the same shared-memory copy.

### 5. Return multiple values cleanly

`@ray.remote(num_returns=3)` or `@ray.method(num_returns=3)` gives you three separate refs. Each consumer can then wait on only the piece it needs.

---

## Part III: What happens when you call `.remote()`

`2_task_lifecycle_deep_dive` opens the hood. First, the cast of characters:

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart TB
    subgraph head["Head node"]
        direction LR
        DRV["Driver<br/>(your notebook)"]
        GCS[("<b>GCS</b><br/>Global Control Service<br/><i>metadata · resource view</i>")]
        AS["Autoscaler"]
        DB["Dashboard"]
        DRV -- "jobs, actors" --> GCS
        GCS <--> AS
        GCS --- DB
    end

    subgraph w1["Worker node A"]
        direction TB
        R1["<b>Raylet</b><br/><i>scheduler + worker pool</i>"]
        WA["worker processes"]
        OS1[("<b>Object store</b><br/>shared memory")]
        R1 --> WA --> OS1
    end

    subgraph w2["Worker node B"]
        direction TB
        R2["<b>Raylet</b><br/><i>scheduler + worker pool</i>"]
        WB["worker processes"]
        OS2[("<b>Object store</b><br/>shared memory")]
        R2 --> WB --> OS2
    end

    GCS <== "resource usage" ==> R1
    GCS <== "resource usage" ==> R2
    OS1 <-.-> XFER(["objects move between nodes on demand"])
    OS2 <-.-> XFER

    classDef ctrl fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef data fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef proc fill:#FFFFFF,stroke:#9A9893,color:#1F1E1D
    classDef note fill:#FFFFFF,stroke:#C96442,stroke-dasharray:4 3,color:#5E5D59
    class GCS,AS,DB,R1,R2 ctrl
    class OS1,OS2 data
    class DRV,WA,WB proc
    class XFER note
    style head fill:#FAF9F5,stroke:#3B5B8C,stroke-width:2px
    style w1 fill:#FAF9F5,stroke:#D1CFC5
    style w2 fill:#FAF9F5,stroke:#D1CFC5
```

Every node runs a **raylet**, which handles local scheduling and manages a pool of worker processes, and an **object store**. One node is also the **head**, hosting the GCS and the autoscaler. (The head node runs its own raylet and object store too. They're left out above to keep the picture readable.)

### The life of a task

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
sequenceDiagram
    autonumber
    participant O as Owner worker<br/>(caller)
    participant L as Raylet on the<br/>data-local node
    participant B as Raylet on the<br/>best node
    participant W as Executor worker
    participant S as Object store

    O->>O: Create ObjectRef for the result<br/>and record it in the ownership table
    O->>O: Resolve dependencies<br/>(wait for input refs to exist)
    O->>L: Request a worker lease
    alt A better node has the resources
        L-->>O: Spillback: "try node B"
        O->>B: Request a worker lease
        B->>W: PopWorker() from the pool
        B-->>O: Lease granted: worker W
    else The local node fits
        L->>W: PopWorker() from the pool
        L-->>O: Lease granted: worker W
    end
    O->>W: Push the task directly
    W->>W: Execute the function
    W->>S: Store the return value
    W-->>O: Done, result is at node X
    O->>O: Update the ownership table
    Note over O,W: Hot path: the next task with the same shape<br/>reuses the leased worker and skips steps 3 to 9
```

Two design choices explain most of Ray's performance:

- **Leases.** Once a caller holds a worker, later tasks with the same resource shape and dependencies go straight to that worker. They never touch the scheduler again.
- **Distributed ownership.** The worker that *creates* a ref is responsible for tracking it, not a central head. That removes a bottleneck and keeps latency low. The tradeoff, stated plainly in the notebook, is **fate-sharing**: if the owner dies, the objects it owns die with it.

### Choosing where work runs

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart TD
    Q{"What do you need?"}
    Q -->|"Nothing special"| DEF["<b>DEFAULT</b><br/>Pack nodes until they're<br/>busy, then spread the load"]
    Q -->|"Spread load<br/>across nodes"| SPR["<b>SPREAD</b><br/>scheduling_strategy='SPREAD'"]
    Q -->|"Reserve a set of resources<br/>together, all or nothing"| PG["<b>Placement group</b><br/>bundles + PACK / SPREAD"]
    Q -->|"Run on this<br/>exact node"| NA["<b>NodeAffinity</b><br/>soft or hard pinning"]

    DEF -. "no node fits?" .-> AUTO["Task waits as pending<br/>→ GCS sees the demand<br/>→ Autoscaler adds a node"]

    classDef pick fill:#F5F0E8,stroke:#C96442,stroke-width:2px,color:#1F1E1D
    classDef note fill:#E8EEF5,stroke:#3B5B8C,color:#1F1E1D
    class DEF,SPR,PG,NA pick
    class AUTO note
```

---

## Part IV: Compiling the graph away

The classic Ray path is general-purpose: each call goes through scheduling, serialization and the object store. That's the right default, but it adds up when the same short actor pipeline runs thousands of times a second, as in LLM inference.

`Ray_Core_6` introduces **accelerated DAGs**. You describe the pipeline once with `.bind()`, compile it, and Ray sets up fixed channels between the actors. GPU tensors can even go device to device over NCCL.

```mermaid
%%{init: {"theme": "base", "fontFamily": "Helvetica, Arial, sans-serif", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "primaryColor": "#F5F0E8", "primaryBorderColor": "#C96442", "primaryTextColor": "#1F1E1D", "secondaryColor": "#E8EEF5", "tertiaryColor": "#FAF9F5", "lineColor": "#8A8880", "clusterBkg": "#FAF9F5", "clusterBorder": "#D1CFC5", "edgeLabelBackground": "#FFFFFF", "actorBkg": "#E8EEF5", "actorBorder": "#3B5B8C", "actorTextColor": "#1F1E1D", "actorLineColor": "#8A8880", "signalColor": "#5E5D59", "signalTextColor": "#1F1E1D", "labelBoxBkgColor": "#F5F0E8", "labelBoxBorderColor": "#C96442", "labelTextColor": "#1F1E1D", "loopTextColor": "#1F1E1D", "noteBkgColor": "#FBF1E6", "noteBorderColor": "#C96442", "noteTextColor": "#1F1E1D", "sequenceNumberColor": "#FFFFFF", "taskBkgColor": "#E8EEF5", "taskBorderColor": "#3B5B8C", "taskTextColor": "#1F1E1D", "taskTextDarkColor": "#1F1E1D", "taskTextOutsideColor": "#1F1E1D", "critBkgColor": "#F5F0E8", "critBorderColor": "#C96442", "sectionBkgColor": "#FAF9F5", "altSectionBkgColor": "#FFFFFF", "sectionBkgColor2": "#FAF9F5", "gridColor": "#D1CFC5", "titleColor": "#1F1E1D", "todayLineColor": "transparent"}}}%%
flowchart TB
    subgraph classic["Classic: dag.execute()"]
        direction LR
        i1(["input"]) --> s1["schedule"] --> a1("Actor A") --> o1[("object store")] --> s2["schedule"] --> b1("Actor B") --> r1(["result"])
    end

    subgraph compiled["Compiled: dag.experimental_compile()"]
        direction LR
        i2(["input"]) == "pre-allocated channel" ==> a2("Actor A") == "channel / NCCL" ==> b2("Actor B") ==> r2(["result"])
    end

    classic ~~~ compiled

    classDef actor fill:#E8EEF5,stroke:#3B5B8C,stroke-width:2px,color:#1F1E1D
    classDef overhead fill:#FBF1E6,stroke:#C96442,stroke-dasharray:4 3,color:#5E5D59
    class a1,b1,a2,b2 actor
    class s1,s2,o1 overhead
    style classic fill:#FAF9F5,stroke:#D1CFC5
    style compiled fill:#FAF9F5,stroke:#3B5B8C,stroke-width:2px
```

```python
with ray.dag.InputNode() as inp:
    dag = b.echo.bind(a.echo.bind(inp))

adag = dag.experimental_compile()
ray.get(adag.execute("hello"))
adag.teardown()
```

On the test laptop, each `execute()` of the two-actor echo pipeline took **about 0.5–0.7 ms** through the classic path and **about 0.1 ms** once compiled. That's roughly a 5× cut in per-call overhead, even for a trivial pipeline on one machine.

> **A note on versions:** "aDAG" and `experimental_compile` were experimental in Ray 2.36. Newer releases develop the same idea as *Ray Compiled Graphs*, so expect API differences.

---

## Running the notebooks

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "ray[default]==2.36.0" torch torchvision numpy pandas pyarrow \
            scikit-learn xgboost pillow matplotlib requests tqdm jupyterlab
jupyter lab
```

**Tested setup (December 2026):** Python 3.12 on an 18-core Apple silicon Mac, with Ray 2.36.0 (the version the course was recorded on), torch 2.16, NumPy 2.5, pandas 3.1, scikit-learn 1.10 and XGBoost 3.4. Every Ray Core notebook and all four exercise solutions ran from top to bottom with no errors. The one exception is the GPU section of `Ray_Core_6`, described below.

| Notebook | Runtime on the test machine |
|---|---|
| `Ray_Core_1_Remote_Functions` | ~4.5 min (mostly the serial baselines) |
| `Ray_Core_5_Best_Practices` | ~40 s |
| Everything else | under 30 s each |

A few practical notes:

- Everything runs on a laptop. `ray.init()` starts a single-node local cluster, and the dashboard link it prints is worth opening.
- `Ray_Core_1` downloads its images into `task_images/`, which is git-ignored. Sample images also ship in `data/`.
- The batch-inference examples read public NYC taxi parquet files from S3 (`s3://anonymous@air-example-data/...`), so they need network access.
- **`Ray_Core_6`'s GPU section (Bonus #2) needs two CUDA GPUs.** On a machine without them it doesn't error: the `num_gpus=1` actors can never be scheduled, so the cell **hangs forever**. Stop there, or interrupt the kernel. Everything before it runs fine on a CPU.
- If you're tempted to upgrade Ray: `experimental_compile` and the aDAG API changed after 2.36, so `Ray_Core_6` is the notebook most likely to break on a newer version.
- The LLM course assumes an Anyscale workspace and wasn't tested.
- Notebook outputs are stripped in this repo. Clear them again before committing (for example with `nbstripout`).

## Repository layout

```
.
├── 1_core_examples.ipynb               quick tour
├── Ray_Core_1…6_*.ipynb                the main course
├── 2_task_lifecycle_deep_dive.ipynb    internals
├── ex_01…04_solution.ipynb             exercise solutions
├── model_helper_utils.py               sklearn/XGBoost actors for Ray_Core_4
├── tasks_helper_utils.py               image download, transform and plot helpers
├── data/                               sample images
└── end-to-end-llms-enough-limited-dog/ LLM fine-tune → eval → serve course
```

## Further reading

- [Ray Core documentation](https://docs.ray.io/en/latest/ray-core/walkthrough.html)
- [Ray design patterns and anti-patterns](https://docs.ray.io/en/latest/ray-core/patterns/index.html)
- [Ray v2 architecture whitepaper](https://docs.google.com/document/d/1tBw9A4j62ruI5omIJbMxly-la5w4q_TjyJgJL_jN2fI/preview)
- [Ray Compiled Graphs](https://docs.ray.io/en/latest/ray-core/compiled-graph/ray-compiled-graph.html)

---

<sub>Course material from the Ray Summit 2024 Ray Core Masterclass. The diagrams are Mermaid and render natively on GitHub.</sub>
