# Deep Network Designer

A visual editor for neural network architectures. Drag layers onto a canvas,
wire them together, watch activation shapes resolve as you go, export PyTorch or
Keras, and train the result — all locally, in the browser, against a Python
backend on your own machine.

It is an open answer to MATLAB's Deep Network Designer, with a plug-in system and
code generation for two frameworks instead of one.

<!-- A screenshot of the canvas belongs here. Drop one in docs/ and link it. -->

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8770
```

Or, in the background (and after every update): `./serve.sh`. `./serve.sh log` follows its log.

Then open http://127.0.0.1:8770 and press **Open → MiniGPT** for the worked
example.

## Start here

**Projects** holds 101 guided builds. Pick one to read its plan, then bring it in
three ways: *Build step by step* puts the plan in a panel beside the canvas and
places one layer per press, explaining why that layer and what you would use
instead; *Add all layers* brings the whole thing in at once; or tick individual
steps and *Add selected* to lift just the part you want. Any of them can append
to what is already on the canvas instead of replacing it.

Not in the list? Describe what you want in the box and the catalogue is searched
for the closest starting points. That search is a keyword matcher over project
tags, not a language model, and it says so when nothing fits.

## What it does

**Shapes resolve live.** Every wire is annotated with the tensor it carries, and
its thickness scales with the log of the activation volume, so a thick wire early
on shows where the memory is going. A layer that cannot accept what it is handed
turns red and says why — `SelfAttention: 256 channels is not divisible by 7
heads`, rather than a stack trace at runtime.

**The code is the point.** Select any layer and the inspector shows the exact
constructor and forward line it produces. Those lines are recorded as codegen
emits them, not reconstructed for display, so the panel and the exported file
cannot drift apart. There is a test asserting it.

**It trains.** MNIST, Fashion-MNIST, CIFAR-10, a folder of your own images, a CSV
table, or a text corpus. Checkpoints save automatically with the design embedded,
so you can reopen the network that produced a set of weights.

**It is extensible in three directions.** Layers past the core set are files in
`blocks/`. Training loops are files in `recipes/`. Guided projects are files in
`projects/`. All three hot reload, and a broken one is the only thing that
breaks.

## What it is not

This designs and trains models. It is not an LLM application framework — no
retrieval, prompt management, tool calling, or API orchestration. If you want to
build an app on top of GPT-4 or Claude, use LangChain and leave this alone. The
two compose fine: train something here, serve the checkpoint, call it from there.

## What's in the box

- **47 layers.** Convolution, pooling, normalization, recurrent, embedding,
  attention, transformer, shape surgery, and merges with PyTorch broadcasting.
- **13 plug-in blocks.** ResidualBlock, SqueezeExcite, InceptionBlock, Backbone
  (nine pretrained torchvision networks), GraphConv, RidgeSolve, ODEBlock,
  FixedPoint, GPTStack, PolicyHead, ValueHead, plus two runtime blocks:
  MCTSSearch and TextGenerator.
- **PyTorch and Keras generation** from one graph, with the Keras file honestly
  flagging anything it cannot translate.
- **Model import** from torchvision by name, ONNX, or a saved `.pt`.
- **A chat panel** for talking to a language model you trained.

## The worked example

A design ships with the app. Open **MiniGPT**, go to Training, set the dataset to
*Text file*, pick `demo_corpus.txt`, and start.

Eight nodes — token Input, Embedding, PositionalEncoding, Dropout, GPTStack, a
Linear head, an Output set to `language_modeling`, and a TextGenerator attached
past the Output. 805,632 parameters, roughly a ten-thousandth of GPT-2 small. It
trains on CPU in about three minutes:

```
epoch  1  loss 1.860  perplexity 6.42  next-char acc 42.8%
epoch  3  loss 0.310  perplexity 1.36  next-char acc 90.0%
epoch 10  loss 0.120  perplexity 1.13  next-char acc 95.5%
```

After epoch 1 it produces shaped noise. By epoch 10, in the Chat tab:

```
> the loss is not going down
  Lower the learning rate and train for longer.

> what is the difference between Embedding and Dropout?
  A GPTStack and a GPTStack are used at different points in the network.
```

That second answer is the honest picture: at this scale it learns the shape of an
answer long before it learns which layer goes with which fact. Watching where it
breaks is most of what makes the demo worth running.

The corpus is 471 KB of synthetic support dialogue about this app, generated from
templates — deliberately repetitive, so a character model has structure to grab.

In the **Chat** tab, dialogue mode wraps what you type as `user: ... \nmodel:` and
stops the reply at the end of its turn; raw mode just continues your text, which
is more revealing of what the model actually learned. Temperature and top-k
matter far more at this scale than they would on a large model. To generate
outside the app, run the exported file — `build_runtime()` returns the sampler,
already pointed at the vocabulary.

## Releasing

```
./release.sh "what changed in one line"
```

Runs the tests, commits, tags from `version.py`, and pushes. It will not push if
the tests fail, because a tagged commit that does not pass is worse than no tag.

## Tests

```
python tests/test_designer.py
```

Two hundred and four checks, with the torch-dependent ones skipping themselves when it is
absent. They cover what would make the tool untrustworthy rather than merely
broken: that generated code runs, that predicted shapes match what PyTorch
produces, that the inspector text is byte-identical to the export, that the
causal mask in GPTStack actually masks, and that resnet18 reimports to the exact
parameter count.

Writing them found a real bug — `padding="same"` was accepted alongside a stride
above 1, which Keras allows and PyTorch refuses, so the canvas was approving a
network the generated code could not build.

## Using the canvas

Drag a layer from the palette. If a layer is selected when you drop the new one,
they connect automatically, which covers most of the work when building a stack
top to bottom. To wire by hand, drag from the dot at the bottom of one layer to
the dot at the top of another.

Shape tells you what a node is before you read it, following the flowchart
conventions the roles actually match: circles are terminators (Input, Output),
diamonds are decisions (merges, where paths join), parallelograms are the data
symbol (Flatten, Reshape, Permute — the same values read differently),
rectangles with side bars are predefined processes (any plug-in block), pills
are simple steps (activations), dashed hexagons are preparation (runtime
components outside `forward()`), and plain rectangles are ordinary layers.

To move the whole graph, use the hand tool, hold space, or drag with the middle
mouse button. It is a mode rather than the default because layers here can be
dragged individually.

Click the `+` on a node's outgoing port to add the next layer, or drag from it to
wire by hand. To put a layer *between* two that are already connected, hover the
wire and click the `+` at its midpoint. Either opens a picker beside the button
with tiles for the common layers, a search box, and the full set behind *All
layers*. It only offers layers that can go where you are putting them.

The toolbar switches the flow between top-to-bottom and left-to-right, and cycles
the grid between full, half, quarter and off.

Both panels can be docked left, bottom or right from the controls in their
headers, and every seam between them can be dragged to resize. The arrangement
is saved on the server, so it comes back with the project rather than with the
browser. It rewires both sides and pushes what follows out
of the way, which is the usual way a stack actually grows.

Each node shows the constructor it contributes to the generated file, so the
canvas and the Code panel say the same thing without switching between them.

**Test layer**, in the Layer tab, builds the selected layer alone and runs a
tensor through it, reporting the real output shape against the predicted one. The
canvas does shape arithmetic; this checks that arithmetic against PyTorch.
**Freeze this layer** parks its weights: the generated code stops their
gradients and the header count drops to what is actually being trained.

The **Maths** tab explains the selected layer: its equation, what each symbol is
in terms of this node, the shape and parameter arithmetic worked through with
the numbers substituted, and what can be varied along with what varying it does.
Each operation family has an animated diagram — a convolution window walking its
input, a distribution recentring, the actual curve of the activation you chose.
A layer whose mathematics is not written up says so rather than inventing
something.

The **Assistant** tab edits the graph and checks it over. It is rule-based, not
a language model: `add dropout after the activation`, `remove the flatten`, `set
units to 64 on linear_1`, `freeze conv2d_2`. Edits arrive as a graph, so they
appear on the canvas and undo normally. `review` reports what is actually wrong
— two Linear layers with nothing between them, a Flatten handing the next layer
eight million weights, a convolution with no normalization before its
activation. It says when it does not understand rather than guessing. Setting
`ASSISTANT_API_KEY` forwards unrecognised questions to a real model along with a
summary of the graph.

The right panel has seven tabs. **Layer** edits the selection. **Network**
summarises the design and its Inputs and Outputs. **Code** shows the generated
file. **Train** runs it. **Needs** answers what this
design requires before it will run: which plug-in blocks it pulls in and from
which file, whether it will download pretrained weights, which Python packages
it needs and why, which dataset kinds its Inputs can accept, and what will go
wrong — multi-input ordering, first-run downloads, layers with no Keras form.
All of it is derived from the graph, so it cannot disagree with what you built.

Shift-click extends the selection, `Cmd/Ctrl+A` takes everything, and shift-drag
on empty canvas sweeps a marquee. A group drags together, and copy-paste
preserves connections between the copied layers. `Cmd/Ctrl+Z` undoes.

The rail on the far left switches pages: Design is the canvas, and Build, Runs,
Chat and Extend take the full window. A status strip along the bottom of the
canvas is green when the graph resolves and red with the first problem when it
does not.

Large graphs get a minimap, `Cmd/Ctrl+K` to find a layer by name and centre on
it, a toggle between curved and right-angled wires, and snap-to-grid. Anything
past about seventy layers wraps into columns rather than running down in one
strip.

Keyboard: `Delete` removes the selection, `Cmd/Ctrl+D` duplicates it, `Escape`
deselects, scroll zooms, dragging empty canvas pans.

## Training on your own data

**Synthetic** generates random tensors matched to every Input. It learns nothing,
but it is the fastest way to confirm a graph runs.

**Built-in image sets** are resized to match your Input layer, converting between
grayscale and RGB as needed.

**A folder of images** wants one subfolder per class. Scan reports what it found
and flags a mismatch against your last Linear layer. Six augmentations, applied
to the training split only.

**A CSV table** hands its columns to your Input layers in order — six columns to
a `[6]` Input, twelve to a `[3, 4]` Input, reshaped to fit. Override per Input by
naming columns. Text columns become integer codes, missing values become the
column mean, and standardization uses training-split statistics only.

**A text corpus** becomes character-level next-token pairs, with the vocabulary
written alongside for the generator.

## Several inputs, several outputs

A graph with more than one Input trains normally. `forward()` takes its arguments
in topological order and the loader feeds them in that same order, so with a CSV
each Input draws from its own columns, and with an image set every Input receives
the same batch — which is what siamese graphs want.

More than one Output also works: the first carries full weight and the rest are
scaled by the extra-head weight in the form, defaulting to 0.3. Every head sees
the same target, so this covers auxiliary classifiers rather than genuinely
independent labels.

## Transfer learning

Drop a `Backbone` on the canvas, follow it with `GlobalAvgPool` and a `Linear`
sized to your classes. The block loads a pretrained torchvision network with its
classifier removed, so what comes out is a feature map rather than ImageNet
logits.

Freezing is a count of trailing stages left trainable. Zero trains only your
head; raise it once the head has settled. A non-RGB Input is handled by averaging
the pretrained stem's kernels across the colour axis.

## Agent lab

The same idea applied to language-model agents. **Agent lab** on the rail
gives a second canvas whose blocks are an agent's organs: the model, its
system prompt, memory, tools, the router and loop that keep it running, and
the guardrails around it. Select a block to read what it is made of, how it
behaves and how it fails.

**New** starts from a blank canvas or one of six starting designs, **Open**
brings back an agent saved in your workspace, and every edit can be undone
(⌘Z / Ctrl+Z). What's on the canvas is kept in your browser as a draft until
you **Save**, which writes `agentlab/<name>.json` in your workspace; runs,
studies, datasets, prompts and monitoring records live beside it. The **?**
button in the toolbar walks through the workflow and shows the folder.

**Math search** is a starting design for problems whose answers a program can
check: the agent proposes candidates, runs code that verifies each one, and a
critic refuses any answer no check has proved. Its **Train network** block lets
the agent train a network saved on the network canvas (such as the shipped
ScoreMLP) on a table it generates, to learn a heuristic that guides the search.

**Model builder** puts the two halves together: its **Network designer** block
gives the agent the canvas as tools (list, catalog, design, check, review,
edit), and with **Train network** and **Experiment** it trains what it designed
and improves it with sweeps and searches. Ask it for a model in plain words.

**Talk to agents**, on the rail under Agent lab, is where you use them: pick a
saved agent or a starting design and chat. Each message is a run you can watch,
tools that change things ask you first in the conversation, and the agent
remembers what was said.

**Settings** (the gear at the top right) is where models come from: API keys
for Anthropic, OpenAI, xAI, Gemini, Mistral, DeepSeek, Groq, OpenRouter and
Together, local models through Ollama or LM Studio, and the default model every
agent uses unless one says otherwise.

**Package** (on the canvas header) turns a trained network into a zip anyone can
install: the PyTorch code, the weights, `install.sh`, a predict script, a small
server and a README with the real numbers.

As with layers, each block has a **Code** tab with the exact lines of the
generated file it contributes, and a **Maths** tab with its equation and this
design's numbers worked through.

Wires are control flow: each block becomes a function that returns the next
block to run, and dotted setting wires say which prompt, history and budget an
LLM core uses. The Python tab generates for plain Python or LangGraph; the
LangGraph file turns human approval into a resumable interrupt
(`pip install langgraph` to run it).

The **Safety** tab checks the wiring before anything runs: that every loop is
bounded, that tools which change things wait for a person, that no search
result or retrieved text can reach a model that can act unapproved, and that
guardrails cannot be routed around. After a run, Physiology sets the predicted
token growth against what the run measured.

A **Summarizer** wired into a core keeps its history under a token limit, and
the cost chart checks that every call stayed under the ceiling it predicts.

The **Timeline** tab keeps a checkpoint for every block a run passed. Edit the
state at any of them — the task, a message, what a tool returned — and fork the
run from there, with the original design or the one now on the canvas.

A **Saved agent** block runs another agent you designed, whole, as one tool;
select it to open that design on the canvas, and Back to return.

Cases can carry `judge:` criteria graded by a model, studies can A/B system
prompts and judge versions pairwise, and any run can be saved into a named
dataset as a good reference or a bad example.

LLM cores can use a local model through any OpenAI-compatible server, such as
Ollama, so live runs need no key. Tools can be limited to a number of calls per
run, and the Final answer block can require a JSON schema.

An **MCP server** block connects real tools — files, databases, browsers — over
the Model Context Protocol. A finished study can become a saved agent's
**release gate**: saving a version that does worse is refused, and
`python3 agentlab.py gate` checks every gate from a terminal.

Runs can **continue a conversation** turn by turn, long-term memory can be kept
per conversation, and a **Parallel** block runs branches side by side until they
meet at a **Join**.

Runs are **durable**: saved after every block, followed live, paused at a
Human approval until you answer, and resumable after a crash or restart from
their last checkpoint.

The **code executor** runs model-written code in a sandbox: a guarded process
with no secrets, no network and its own throwaway folder, inside macOS's
`sandbox-exec` or a Linux namespace where available.

The **Monitor** tab charts every finished run by day — runs, errors, p50 and p99
latency, tokens and cost — with alerts when a threshold is crossed.

Runs can be **sent to LangSmith** as traces, from the Monitor tab, so its
tracing and evaluators work on lab runs.

Cases can use a library of **evaluators** — PII, injection, hallucination,
conciseness, correctness, toxicity, bias — which can also score every run online.
System prompts keep **numbered versions** with diffs.

Live runs **stream**: each core's words appear as it writes them, and the
downloaded file has a `STREAM` hook for your own scripts.

The **Study** tab removes one block at a time, runs your cases on every version,
and reports which blocks earn their tokens, which ones only cost them, and which
guarantees a removal would lose.

Run executes the Python the Python tab shows and replays what each block
reported across the canvas. Rehearsal runs need no key; live runs need
`ANTHROPIC_API_KEY` in the server's environment, and `AGENTLAB_MODEL` picks
the model. The downloaded file uses only the standard library.

## Saved designs

Save writes a new version each time rather than overwriting. The selector beside
the design name lists every version with its timestamp, and switching loads that
one onto the canvas. Deleting takes either one version or the whole history.

## Accounts

Accounts are optional. With none registered the app runs exactly as it always
has. *Set up an account*, in the header, turns authentication on; the first
account inherits the work already there, and every account after it gets its own
designs, runs, studies and panel layout. Passwords are hashed with scrypt and a
per-account salt, and changing one signs out every other session.

Every account starts with the example designs — they ship in `examples/` and are
copied in per example, so a design added in a later version reaches workspaces
that already exist. Deleting one sticks; opening a design in an
empty workspace offers to put them back.

Signing out locks the page rather than emptying it — the work stays exactly
where it was, under `saved/`, `runs/` and `studies/`. If you cannot get back in,
`accounts.py` handles it from a terminal:

    python accounts.py list
    python accounts.py passwd <name>     forgotten password
    python accounts.py remove <name>     keeps their workspace
    python accounts.py off               removes every account, keeps every workspace

Accounts separate people from each other, **not from the machine**. Importing
code, importing a folder, and the blocks and recipes folders all execute Python
by design, so anyone who can sign in can run code as this process. Run it on a
network you trust.

## Playing Go

`microgo.py` is Go on a small board with the rules done properly — captures,
suicide, ko, area scoring — plus AlphaZero-style PUCT search. The **MicroGo**
design is a residual trunk with a policy head and a value head, and
`python play.py` trains it by self-play.

Be warned about the result: at any budget you can run in a few minutes, self-play
does not produce a strong player, and `play.py` reports that rather than hiding
it. The measured reason is that the search is too weak to teach — at 40
simulations its visit counts are nearly uniform, so the policy target is close to
noise. The parts are right; the compute is three orders of magnitude short of
what the method needs.

## Proving things

`microlean.py` is a small proof kernel — equational logic, twelve axioms,
rewriting at a position — and `check` is the only thing here that decides
whether a proof holds. The **MicroLean** example design is a three-block
transformer that proposes the next tactic; the kernel decides whether it was
right. `python prove.py` trains it and reports how many held-out theorems it
proves, with the kernel verifying every one.

This is the shape of neural theorem proving generally: the network is a policy,
not an oracle. A confident wrong suggestion costs a search node and nothing
else.

## Implicit layers

**ImplicitEquilibrium** solves a system to equilibrium rather than computing
forward. Each *domain* is a published theorem guaranteeing that equilibrium
exists, is unique and is stable — reaction-graph topology, a monotonicity
constraint on the weights, or the convexity of a potential — and each ships
*controls* with one condition broken at the same parameter count. The Maths tab
names the theorem and says whether the arm you picked satisfies it; the Needs
panel warns you when it does not.

Selecting one and pressing **Check the mathematics** runs the bench's own
validation: the analytic Jacobian against autograd, the implicit gradients
against finite differences, the equilibrium from several starting points. A
Jacobian with a sign error still converges, so without this the only symptom is
silently wrong gradients.

## An older, narrower one

**EquilibriumCRN** solves a chemical reaction network to equilibrium rather than
computing forward. Its fixed point is guaranteed by the topology of the graph —
weakly reversible, deficiency zero — so the rates train unconstrained, with no
projection or spectral norm anywhere. The mathematics is in `crn_deq.py`, and
the Maths tab shows the theorem with the graph's own integers.

It is built in float64, because the equilibrium solver runs to a tolerance
single precision cannot reach; the Needs panel says so.

## End to end

The **End to end** tab walks through the network one layer at a time: what
arrives, the mathematics applied, what leaves, and what the values look like
afterwards — all measured from a real example rather than described. The canvas
follows whichever layer is being read about.

The closing step reads the output the way the task means it: classes for a
classifier, the next token for a model that scores every position in a sequence,
plain numbers for a regression head. That comes from the Output layer, so it
suits whatever design is open.

## What it costs at lower precision

The **Precision** view reads the weights at float16, bfloat16, 8-bit and 4-bit
and measures how far the output moves — the transformation behind a quantized
release, with nothing retrained. It also quantizes each layer on its own to find
the one that cannot take it, which is rarely the biggest.

## Watching a run

The **Run** tab sends one batch through the network and reports what every layer
did — time, output shape, activation memory — with the canvas following along:
each layer goes green with a tick as the pass reaches it. A **Timeline** view
shows the same run as a Gantt, which makes a dominant layer obvious.

Timings come from hooks on the generated model after a warm-up pass, so they are
steady-state costs rather than one-off kernel setup. Layers with no module of
their own are listed as untimed rather than as taking zero.

## Paper to layer

It starts with a question. Ask for the property or the system you want and it
searches Europe PMC and arXiv, follows the reference lists of the reviews it
finds, and returns a reading list — the result worth modelling is usually cited
by the reviews rather than being the top hit. Pick one and its full text is
pulled and its passages ranked.

This is the only part of the app that reaches the internet.

**Paper → spec** in the sidebar takes a PDF or pasted theorem, ranks the
passages that carry a structural result, and helps you turn one into a spec: you
write the residual, the Jacobian is differentiated from it. Check it and save
it, and the ImplicitEquilibrium layer offers it as a domain at once. A spec that
fails its checks is not registered.

## Does the guarantee help?

A study that trains your network once per arm of an implicit layer's domain: the
arm the theorem covers, and the controls that break one of its conditions at the
same parameter count. It reports a verdict that distinguishes beating every
control from beating some of them, because beating one control is not beating
the condition.

## Studies

**Studies** run experiments so you do not have to. A hyperparameter sweep trains
the same network across learning rates, batch sizes and optimizers. An
architecture search proposes wider, narrower and more regularized versions and
ranks them — leaving the final head alone, since the number of classes is not a
hyperparameter. *Try the review's fixes* takes what the assistant's `review`
found, applies each fix on its own, and trains them beside the unchanged network
so you learn which actually helped.

Variants that would not build are discarded during planning. Every trial is an
ordinary run — it appears in the run history and writes checkpoints — and any
variant can be opened on the canvas from the leaderboard.

This is deliberately not "call a language model from inside your network". Those
tasks belong in a workflow orchestrator; they are not differentiable and have no
tensor shape. Running the experiments is the automation a network designer
actually needs.

## Runs

Every training run is recorded to `runs/` as it happens, pinned to the design
name and version that produced it. The Runs tab lists them newest first with
status, epochs, training loop, dataset, best objective and duration; opening one
shows its curve, its full configuration and its checkpoints.

**Open this design** on any run restores the exact graph that run used. A result
from last week can be reproduced rather than reconstructed from memory, which is
the whole reason the record keeps a copy of the design rather than a reference
to it — the design can change, the record should not.

Failed runs are recorded too, with the reason.

## Saved weights

Each run writes its best and final epoch to `checkpoints/`, carrying the weights,
the metrics, and the design that produced them.

**Start from checkpoint** copies every tensor whose name and shape match. What
does not match is reported and left freshly initialized — exactly what you want
when keeping a trunk and resizing the head for a different class count.

**What to tune** appears once a checkpoint is chosen. *Planned* reads the gradient of a few training
batches, puts small low-rank adapters on the loaded matrices it pushes hardest (within a budget, 1% of
the loaded weights by default), and freezes every loaded weight; a resized head still trains in full.
Saved weights are merged, so they load like any other checkpoint. (Isomorph's fine-tune planner found
this gradient choice beat tuning every matrix, the last blocks or random ones at the same budget.)

**read** sends a checkpoint's weights to [Isomorph](https://github.com/merolaagi/isomorph)
(0.12.0 or later, running on the same Mac) and opens its Weight space tab, where
Claude reads what each part of the network does from the weights alone. Settings:
`ISOMORPH_URL` (default `http://127.0.0.1:47821`), `ISOMORPH_PUBLIC_URL` (the
address the browser opens, if Isomorph has its own hostname) and
`ISOMORPH_PASSWORD`.

## Importing an existing model

The Import button takes pasted PyTorch source, a torchvision architecture by
name, an `.onnx` export, or a `.pt` holding the module itself.

The scan results are browsable: filter by name, hover a class to read its
signature, docstring and source, and press Try to find out whether it imports —
with layer count and parameters on success, or the reason on failure — before
committing to it. Constructor arguments are evaluated where the class lives, so
`LlamaConfig(hidden_size=256)` works without naming the import.

After a scan the folder stays browsable under **Files** in the left panel:
directories, files, and a chip for every model found in each. Clicking a
filename reads its source into the code panel — reading never runs anything —
and clicking a model chip imports that class onto a new sheet.

**Or a GitHub repository**: paste an address and press Fetch. The repository is
downloaded, unpacked and scanned, and its classes appear in the same browser. A
branch or subfolder can be named with `/tree/<branch>/<folder>`. Nothing in it
runs until a class is picked. A **setup** box takes the few lines a real
configuration needs — `cfg = GPT.get_default_config()` and so on — which a
single argument expression cannot express.

For a whole project, *Scan a folder of Python files* lists every `nn.Module` it
finds — without running any of it — and each class you pick becomes its own
sheet. Sheets are tabbed at the bottom of the canvas like a spreadsheet: click
to switch, double-click to rename, right-click to choose which sheet is the
model. A `Subgraph` node lets one sheet stand on another — it reads *↪ continues
on "stem"*, double-click follows it — and the referenced sheet is generated as
its own class that the parent instantiates, exactly as the code would be written
by hand. Shapes flow through the reference; circular references are refused with
the circle named.

`GPT2` is one of the example designs: the transformer block on one sheet and the
model on another, 163,037,184 parameters, generating code that runs.

Transformer code imports well: a GPT-2 block written in the usual style arrives
as 21 layers with nothing opaque, shapes resolved and the parameter count exact.
Shape bookkeeping (`B, T, C = x.size()`) is elided rather than drawn, and
reshape targets are measured by running one example through rather than
reconstructed from the traced arithmetic.

Recent language-model components import well too: multi-head latent attention,
SwiGLU, and hand-written RMSNorm all come through with nothing opaque. A mixture
of experts does not, and says so — tracing unrolls the loop over experts, so all
of them appear as though all of them run, and the parameter count comes out far
above the real one. Every import also checks its own parameter total against the
model's and reports any gap.

What cannot be imported is a `forward` that slices by a traced value — older
GPT-2 attention masks do this — because `torch.fx` cannot trace it into a single
graph. The import says so and names the reason; the same model written with
`F.scaled_dot_product_attention` imports without trouble.

Pasting code is the quickest route for a single model: a class subclassing `nn.Module`, or a
variable holding one such as `model = nn.Sequential(...)`. It is traced by
running it, which is the only way to learn what `forward` does, so it has to be
code you trust — the same assumption the blocks and recipes folders already
make.

PyTorch import traces with `torch.fx`, which keeps layers whole — a traced
`Conv2d` arrives with its real arguments. Eleven of sixteen torchvision
architectures tested rebuild with parameter counts identical to the original,
including every ResNet, both VGGs, both MobileNets, DenseNet121, SqueezeNet,
AlexNet and RegNet.

Tracing has a hard limit: a model whose `forward` branches on tensor values has
no single graph to read, and the import says so. ConvNeXt, ShuffleNet and
Inception import structurally but land with shape problems flagged.

An operation with no equivalent in the registry becomes a stub node that keeps
the original call in its values and appears in the import summary. Emitting a
multi-line module repr inline would produce a file that does not parse, and
substituting something plausible would produce a file that parses and is wrong.

## Laws: layers whose structure is a law

The **Laws** page (rail, after Studies) and the `Laws · …` palette categories hold layers
that enforce a law from physics, mathematics, neuroscience or psychology for every value
of the weights, so it never has to be learned from data:

| Layer | Law | Holds for any weights |
|---|---|---|
| `LagrangianField` | Euler–Lagrange | energy q̇·∂L/∂q̇ − L is conserved; the mechanical form keeps the mass matrix positive definite |
| `ConvexPotential` | convexity | f is convex in its input: one minimum |
| `LipschitzLinear` | Lipschitz bound | ‖W_eff‖₂ ≤ L, from the exact largest singular value |
| `InvariantPool` | permutation invariance | reordering a set's rows changes nothing (Deep Sets) |
| `DaleLinear` | Dale's law | each input neuron is excitatory or inhibitory |
| `HebbianFastWeights` | Hebbian locality | fast synapses change only by a local rule, never by the optimizer |
| `WorkingMemory` | capacity limit | exactly K vectors leave, however long the input |
| `SetHamiltonian` | energy + permutation (composed) | one energy over a set of particles: conserved, and relabelling particles relabels the motion |

Plus the `SelfPaced` training recipe (a curriculum without a teacher). Each guarantee is
tested numerically on untrained, scrambled layers in `tests/test_laws.py`.

The Laws page opens with **Every law, both apps**: each law, this app's and [Isomorph](https://github.com/merolaagi/isomorph)'s (0.13.0 or later, `ISOMORPH_URL`), sorted by two answers: does training make a plain network obey it by itself (each arm measures this at its largest size, against the same network untrained), and does building it in help. Head start, redundant, keep, drop or rethink, and the weight laws nothing builds in yet.

On the canvas, each law layer's chip shows the same verdict, and its Layer panel the two answers behind it.

Below it, the page has four sections:

- **Composed:** SetHamiltonian, two confirmed laws in one layer, judged by its own run (compose
  arm). On three coupled particles neither it nor the plain network beat doing nothing yet.
- **Data savers, confirmed:** Hamiltonian, Deep Sets, working memory and Dale's law. Each has a
  guided project.
- **Still being measured:** Lagrangian. With Tanh it is stable and ahead at n=8 and n=512,
  but level at 32 and 128.
- **Guarantees, measured:** convex and Lipschitz. They are not data savers, so the
  property they promise is measured instead.

A confirmed law appears under "Data savers, confirmed" only once it has a run on this machine; until then it
waits under "Still being measured" with Run beside it.

The motion arms (physics, Lagrangian, compose) are judged on the one-step field error on 2000 held-out states.
A short rollout (10 time units) and the drift of the true energy along it are shown beside it. A long rollout
is not the verdict: a model that keeps its energy but drifts in phase scores about √2 times worse there than one
that loses its energy and comes to rest, so it rewards dissipation. Older long-rollout runs count as not run.

Hebbian fast weights are shelved: the block stays in the palette, but it is off the page. A law
appears on the page only beside a measurement, so the SelfPaced recipe, which has no arm yet, is
not listed there.

`laws.py` asks each law the one question that matters: does a law-built network need less
data than a plain one on a task the law describes? It trains both at several data sizes and
says, in one sentence, where the law starts to win and how much more data the plain model
needs to match it. A difference inside the seed-to-seed spread is a tie. The Laws page draws
those curves only from runs made on this machine (press **Run** on an arm), or run them here:

```
python laws.py                      every arm
python laws.py physics --sizes 8 32 128 512 --seeds 3 --save
python laws.py lagrangian --steps 4000 --lr 1e-3 --set eps=1e-4 activation=tanh
python laws.py convex lipschitz --n 512        the guarantee tests
```


## Super agent: from a goal to a measured model

**Executions → Super agent.** One agent that runs the whole line by itself.
Type a goal ("a small, fast model of how two bound bodies move") or let it
pick one from Radar, choose how much work it may do, and press Start.

1. **Brief.** The goal is matched to a kind of problem (dynamics, sets,
   sequences, tables) and to the closest mock tasks.
2. **Research swarm.** Assistants go out in parallel, one per angle, search
   arXiv, read, and bring back rule cards: a rule, the words that state it,
   and where it was read. Rules it has no construction for are listed as read
   and not built.
3. **Rules → structure.** Each rule is built into the network
   (`rulesource.RuleNet`), then run with random weights: a rule that does not
   hold exactly is dropped.
4. **Mock data and training.** Data come from the task's own equations. Every
   candidate and a conventional network no smaller than it are trained at
   several sizes and seeds.
5. **Slim and hand over.** The winner is shrunk while it stays ahead, saved
   with its weights, opened on the canvas as a `RuleNet` block, and offered as
   a standalone Python file.

6. **Explain.** Every finding is given what it means and how far it reaches:
   the conditions it was measured under and what it does not show
   (`superexplain.py`). Nothing was trained on the goal's own data, and the
   report says so.

7. **Improve itself.** Rules it read and could not build, it writes: a
   frozen spec and mock task, then a network, run only in a separate checked
   process and kept only through eleven gates (`selfimprove.py`). Each run
   also screens cheaply before confirming, opens a sealed split once at the
   end, and files what happened so the next run on the same task does better.

A candidate wins a size only beyond the spread across seeds, passes three
gates (valid measurements, its code ran, a paired test), and the report says
so when nothing wins or when a win does not carry over to the sealed split. `python tests/test_superagent.py` checks the rules,
the comparison and a whole run.

## Blocks: the plug-in system

Everything past the core layers is a file in `blocks/`. Drop one in, press Reload
in the Blocks tab, and it appears — no restart, no edits to the core. A block
that fails to import shows its traceback and is the only thing that breaks.

Each block carries a `prelude`, which is real class source copied verbatim into
the generated file. A block is code you can read and change, not a node with
hidden behaviour.

### Two kinds

**`kind="layer"`** is differentiable. It lives in the graph, declares how it
reshapes an activation, and its code lands inside `forward()`.

**`kind="runtime"`** is everything that is not a tensor transform — tree search,
self-play, sampling. It attaches to the graph so the design shows it exists, but
generates a separate `build_runtime(model)` function and has no output shape.

That distinction is why MCTS is not a layer. AlphaGo is a network *plus* a search
*plus* a self-play loop, and only the first is a tensor graph.

### Writing one

```python
from blocks_sdk import Block, Param, ShapeError, install, need_rank

PRELUDE = """
class GatedMix(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, dim)

    def forward(self, x):
        return x * torch.sigmoid(self.gate(x))
"""

install(Block(
    name="GatedMix",
    category="Custom blocks",
    doc="Sigmoid gate over the last dimension.",
    params=[Param("scale", "float", 1.0, help="Shown in the inspector")],
    infer=lambda p, shapes: list(shapes[0]),
    learnables=lambda p, ins, out: ins[0][-1] ** 2 + ins[0][-1],
    prelude=PRELUDE,
    torch_init=lambda p, ins: f"GatedMix({ins[0][-1]})",
))
```

`infer` raises `ShapeError` with a plain sentence when the input will not do, and
that sentence is what appears on the red node. The New button in the Blocks tab
writes this skeleton for you.

## Adding a core layer type

For something that belongs alongside `Conv2d` rather than in `blocks/`, one
`LayerSpec` in `layers.py` defines everything — the parameters shown in the
inspector, the shape rule, and the code emitted for each framework. The palette
and inspector build themselves from that registry, so nothing in the frontend
needs touching:

```python
register(LayerSpec(
    name="MyLayer",
    category="Dense",
    params=[P("units", "int", 64, min=1)],
    infer=lambda p, ins: ins[0][:-1] + [int(p["units"])],
    torch_init=lambda p, ins: f"MyLayer({ins[0][-1]}, {int(p['units'])})",
    torch_call=lambda p, ins, mod, s: f"{mod}({ins[0]})",
    keras_call=lambda p, ins, s: f"MyLayer({int(p['units'])})({ins[0]})",
))
```

For one-off layers there is also the `Custom` node in the palette, which takes a
shape rule and a code snippet per framework without a server restart. Anything in
braces is evaluated with `shape`, `shapes` and `p` in scope, so
`MyLayer(dim={p['dim']})` picks up whatever you put in its values field.

## Recipes: pluggable training loops

`blocks/` makes the layer set extensible. `recipes/` does the same for the
training loop, which is what was actually blocking the harder workflows. GANs,
diffusion, contrastive pretraining and reinforcement learning all build fine on
the canvas — what stopped them was a loop that assumed one model, one optimizer,
and a loss computed from predictions and labels.

A recipe owns its own backward pass and optimizer steps, so it can run two
optimizers, rewrite the forward pass, construct its own batches, or roll out an
environment. It reports a dictionary of numbers and the trainer charts them.

Three ship:

| Recipe | What it proves |
| --- | --- |
| `Autoencoder` | A target that is not a label — reconstruction, with optional denoising |
| `Contrastive` | A recipe constructing its own batch: two augmented views, NT-Xent loss, no labels at all |
| `Diffusion` | A recipe rewriting the forward pass: noise schedule, timestep conditioning, DDIM sampling |
| `GAN` | Two networks and two optimizers, alternating. The discriminator is a second saved design |
| `Reinforce` | A loop with no dataset at all: the policy acts, CartPole answers, the episode is the batch |
| `Detection` | Variable-length targets assigned to grid cells before any loss can be computed |

Pick one from the top of the Training tab and its settings appear below. Recipes
can refuse a graph they cannot train — the autoencoder names the shapes that
disagree, diffusion tells you exactly what to set the Input to.

### Writing one

```python
from recipes_sdk import Param, Recipe, install


def setup(ctx):
    import torch
    ctx.optimizers["main"] = torch.optim.AdamW(ctx.parameters(), lr=ctx.cfg["lr"])


def step(ctx, xs, y):
    import torch.nn.functional as F
    loss = F.mse_loss(ctx.model(*xs), xs[0])
    opt = ctx.optimizers["main"]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return {"loss": float(loss.item())}


install(Recipe(name="MyLoop", doc="...", params=[Param("lr", "float", 1e-3)],
               setup=setup, step=step))
```

`ctx` holds the models, the device, your settings and a scratch `state` dict.
Return any numbers you want charted. Add a `check(ctx)` returning a complaint
string to reject graphs that will not work.

Three further hooks cover the harder cases. `extra_models=["discriminator"]`
asks for another network, built from a saved design the user picks.
`data_shape(ctx)` tells the loader what the data looks like when it differs from
the model's Input, which a GAN needs because it takes noise but reads images.
`self_supplied=True` skips the DataLoader entirely and calls `step` a fixed
number of times per epoch, which is the only way to express a reinforcement
learning rollout.

Set `objective` to the metric that matters — `Reinforce` uses `return` with
`lower_is_better=False`, so checkpoints keep the best policy rather than the
lowest loss.

## Shape convention

The graph is channels-first with the batch dimension left out: `[C, H, W]` for
images, `[L, C]` for sequences, `[F]` for vectors, `[L]` for token ids. The Keras
generator converts to channels-last at the Input and lets Keras infer the rest.
`Reshape` and `Permute` are where that difference is visible, and the generated
Keras file flags them.

## Layout

The server finds `index.html` whether `main.py` sits in a `backend/` folder
beside `frontend/`, or flat in the project root next to it.

```
main.py          FastAPI routes
layers.py        core layer registry: parameters, shape rules, code templates
graph.py         topological order, shape propagation, validation
codegen.py       IR to PyTorch and Keras source
train.py         background training jobs, datasets, checkpoints, sampling
importer.py      torch.fx and ONNX import onto the canvas
blocks_sdk.py    the Block/Param surface plug-ins write against
blockloader.py   scans blocks/, hot-reloads, isolates failures
version.py       release number, read by the header and /health
blocks/          plug-in blocks, one file each
recipes/         plug-in training loops, one file each
projects/        the guided project catalogue
projects_sdk.py  the Project/Step surface the catalogue is written against
projectloader.py loads projects and matches free-text requests against them
recipes_sdk.py   the Recipe/Context surface training loops write against
recipeloader.py  scans recipes/, hot-reloads, isolates failures
checkpoints/     saved weights, each carrying the design that made it
runs/            one record per training run, with its design and metrics
studies/         one record per experiment study, with its leaderboard
saved/           designs saved from the Open/Save buttons
uploads/         tables and corpora
tests/           the test suite
frontend/
  index.html     the whole designer
```

## Known limits

Multiple Outputs train against the same target, which suits auxiliary heads but
not independent multi-task labels. Table columns are read as flat numeric
features, so there is no windowing for time series yet. Parameter totals
including a pretrained backbone are marked with a tilde, since that figure is a
published lookup rather than derived from the graph. Custom shape rules and code
templates are evaluated with a restricted `eval`, which is fine for a tool you
run on your own machine and not something to expose publicly.

## Licence

MIT. See `LICENSE`. Version 1.97.0 — see `CHANGELOG.md`.
